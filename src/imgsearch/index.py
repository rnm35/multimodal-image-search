"""Vector index with stable integer IDs stored inside FAISS.

IDs are assigned by the metadata store and passed to the index explicitly
(`IndexIDMap2`), so the index never depends on file names or insertion order (the MSc
version mapped positions to `.npy` file names, which collided and drifted out of sync).
"""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import numpy.typing as npt

from .encoders.base import Vectors

IdArray = npt.NDArray[np.int64]
INDEX_FILE = "index.faiss"
INFO_FILE = "index.json"


@dataclass(frozen=True)
class IndexInfo:
    encoder: str
    dim: int
    kind: str
    count: int


class FlatIndex:
    """Exact inner-product search (cosine, since vectors are L2-normalised)."""

    kind = "flat-ip"

    def __init__(self, encoder: str, dim: int, _index: Any = None) -> None:
        self.encoder = encoder
        self.dim = dim
        self._index: Any = (
            _index if _index is not None else faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        )

    def __len__(self) -> int:
        return int(self._index.ntotal)

    def add(self, ids: IdArray, vectors: Vectors) -> None:
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape (n, {self.dim}), got {vectors.shape}")
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors differ in length")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("duplicate ids in one add call")
        if len(ids) and self.contains(ids).any():
            raise ValueError("some ids are already in the index")
        self._index.add_with_ids(vectors, ids)

    def contains(self, ids: IdArray) -> npt.NDArray[np.bool_]:
        id_map = faiss.vector_to_array(self._index.id_map)
        return np.isin(np.asarray(ids, dtype=np.int64), id_map)

    def remove(self, ids: IdArray) -> int:
        selector = faiss.IDSelectorBatch(np.ascontiguousarray(ids, dtype=np.int64))
        return int(self._index.remove_ids(selector))

    def search(
        self, queries: Vectors, k: int, allowed_ids: IdArray | None = None
    ) -> tuple[npt.NDArray[np.float32], IdArray]:
        """Return (scores, ids), each shaped (n_queries, k'), where k' = min(k, candidates).
        Scores are cosine similarities in [-1, 1], highest first. With `allowed_ids`, only
        those ids are considered (an exact filtered search, not post-filtering)."""
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries[None, :]
        n = queries.shape[0]
        params = None
        candidates = len(self)
        if allowed_ids is not None:
            allowed = np.unique(np.asarray(allowed_ids, dtype=np.int64))
            candidates = int(self.contains(allowed).sum())
            # The SWIG stubs omit SearchParameters' keyword arguments.
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(allowed))  # pyright: ignore[reportCallIssue]
        k = min(k, candidates)
        if k <= 0:
            return np.empty((n, 0), dtype=np.float32), np.empty((n, 0), dtype=np.int64)
        scores, ids = self._index.search(queries, k, params=params)
        return scores.astype(np.float32), ids.astype(np.int64)

    def reconstruct(self, id_: int) -> Vectors:
        return np.asarray(self._index.reconstruct(int(id_)), dtype=np.float32)[None, :]

    def info(self) -> IndexInfo:
        return IndexInfo(encoder=self.encoder, dim=self.dim, kind=self.kind, count=len(self))

    def save(self, directory: Path) -> None:
        """Write the index atomically: readers see either the old or the new version."""
        directory.mkdir(parents=True, exist_ok=True)
        tmp_index = directory / (INDEX_FILE + ".tmp")
        tmp_info = directory / (INFO_FILE + ".tmp")
        faiss.write_index(self._index, str(tmp_index))
        tmp_info.write_text(json.dumps(asdict(self.info()), indent=2), encoding="utf-8")
        tmp_index.replace(directory / INDEX_FILE)
        tmp_info.replace(directory / INFO_FILE)

    @classmethod
    def load(cls, directory: Path) -> FlatIndex:
        info = json.loads((directory / INFO_FILE).read_text(encoding="utf-8"))
        if info.get("kind") != cls.kind:
            raise ValueError(f"unsupported index kind {info.get('kind')!r}")
        index = faiss.read_index(str(directory / INDEX_FILE))
        loaded = cls(encoder=info["encoder"], dim=int(info["dim"]), _index=index)
        if len(loaded) != int(info["count"]):
            raise ValueError(f"index has {len(loaded)} vectors but index.json says {info['count']}")
        return loaded
