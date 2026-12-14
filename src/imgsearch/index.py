"""Vector indexes with stable integer IDs stored inside FAISS.

IDs are assigned by the metadata store and passed to the index explicitly
(`IndexIDMap2`), so the index never depends on file names or insertion order (the MSc
version mapped positions to `.npy` file names, which collided and drifted out of sync).

Two kinds share one interface:

- `FlatIndex`: exact search. Removal deletes vectors.
- `HnswIndex`: approximate search on an HNSW graph, optionally over 8-bit vectors. New
  vectors join the graph without a rebuild; FAISS cannot delete from a graph, so removed
  ids are kept as tombstones and skipped at search time until the index is rebuilt.
"""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar, Literal

import faiss
import numpy as np
import numpy.typing as npt

from .encoders.base import Vectors

IdArray = npt.NDArray[np.int64]
Scores = npt.NDArray[np.float32]
INDEX_FILE = "index.faiss"
INFO_FILE = "index.json"
REMOVED_FILE = "removed.npy"


@dataclass(frozen=True)
class IndexSpec:
    """What to build. `ef_search` is the default search depth of an HNSW index."""

    kind: Literal["flat", "hnsw"] = "flat"
    m: int = 32
    ef_construction: int = 200
    ef_search: int = 128
    sq8: bool = False

    def params(self) -> dict[str, Any]:
        if self.kind == "flat":
            return {}
        return {k: v for k, v in asdict(self).items() if k != "kind"}


@dataclass(frozen=True)
class IndexInfo:
    encoder: str
    dim: int
    kind: str
    count: int  # vectors that can be found (tombstones excluded)
    params: dict[str, Any] = field(default_factory=dict[str, Any])


@dataclass(frozen=True)
class IdFilter:
    """A set of ids as a bitmap (bit `id % 8` of byte `id // 8`): testing an id costs the
    same however many are allowed."""

    bitmap: npt.NDArray[np.uint8]
    # What the filter means ({"colour": "red", "category": "dog"}), so a sharded index can
    # ask each shard to apply its own copy instead of sending ids. None for an ad hoc set.
    terms: Mapping[str, str] | None = None

    def __and__(self, other: IdFilter) -> IdFilter:
        """Ids in both. Named only if both are."""
        size = min(len(self.bitmap), len(other.bitmap))
        terms = (
            {**self.terms, **other.terms}
            if self.terms is not None and other.terms is not None
            else None
        )
        return IdFilter(self.bitmap[:size] & other.bitmap[:size], terms)

    @classmethod
    def from_ids(cls, ids: IdArray) -> IdFilter:
        ids = np.asarray(ids, dtype=np.int64)
        present = np.zeros(int(ids.max()) + 1 if len(ids) else 0, dtype=np.bool_)
        present[ids] = True
        return cls(np.packbits(present, bitorder="little"))

    @cached_property
    def count(self) -> int:
        return int(np.unpackbits(self.bitmap).sum())

    def contains(self, ids: IdArray) -> npt.NDArray[np.bool_]:
        """Which of `ids` are allowed (ids beyond the bitmap are not)."""
        ids = np.asarray(ids, dtype=np.int64)
        inside = (ids >= 0) & (ids < len(self.bitmap) * 8)
        out = np.zeros(len(ids), dtype=np.bool_)
        safe = ids[inside]
        out[inside] = (self.bitmap[safe >> 3] >> (safe & 7)) & 1 == 1
        return out

    def ids(self) -> IdArray:
        return np.flatnonzero(np.unpackbits(self.bitmap, bitorder="little")).astype(np.int64)


def _bitmap_selector(bitmap: npt.NDArray[np.uint8]) -> Any:
    # The SWIG stubs omit this constructor's arguments.
    return faiss.IDSelectorBitmap(bitmap)  # pyright: ignore[reportCallIssue]


class VectorIndex:
    """Inner-product search (cosine, since vectors are L2-normalised) keyed by image id."""

    kind: ClassVar[str]

    def __init__(self, encoder: str, dim: int, index: Any) -> None:
        self.encoder = encoder
        self.dim = dim
        self._index: Any = index

    # Subclasses override these four.
    def __len__(self) -> int:
        return int(self._index.ntotal)

    def contains(self, ids: IdArray) -> npt.NDArray[np.bool_]:
        id_map = faiss.vector_to_array(self._index.id_map)
        return np.isin(np.asarray(ids, dtype=np.int64), id_map)

    def remove(self, ids: IdArray) -> int:
        raise NotImplementedError

    def _search(self, queries: Vectors, k: int, allowed: IdFilter | None) -> tuple[Scores, IdArray]:
        raise NotImplementedError

    @property
    def params(self) -> dict[str, Any]:
        return {}

    def ids(self) -> IdArray:
        """Ids of the vectors that can be found."""
        ids = faiss.vector_to_array(self._index.id_map).astype(np.int64)
        return ids[self.contains(ids)]

    def add(self, ids: IdArray, vectors: Vectors) -> None:
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape (n, {self.dim}), got {vectors.shape}")
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors differ in length")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("duplicate ids in one add call")
        if len(ids) and self._stored(ids).any():
            raise ValueError("some ids are already in the index")
        if not self._index.is_trained:
            # 8-bit vectors learn each dimension's range from the first vectors added; later
            # values outside it are clipped. Build from the whole corpus, then add to it.
            self._index.train(vectors)
        self._index.add_with_ids(vectors, ids)
        self._added(ids)

    def _stored(self, ids: IdArray) -> npt.NDArray[np.bool_]:
        return self.contains(ids)

    def _added(self, ids: IdArray) -> None:
        pass

    def search(
        self, queries: Vectors, k: int, allowed: IdFilter | None = None
    ) -> tuple[Scores, IdArray]:
        """Return (scores, ids), each shaped (n_queries, k'), where k' = min(k, candidates).
        Scores are cosine similarities in [-1, 1], highest first. With `allowed`, only
        those ids are considered (filtered inside the search, not afterwards). A row with
        fewer matches than k' is padded with id -1."""
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries[None, :]
        n = queries.shape[0]
        k = min(k, len(self))
        if k <= 0:
            return np.empty((n, 0), dtype=np.float32), np.empty((n, 0), dtype=np.int64)
        scores, ids = self._search(queries, k, allowed)
        # Drop the columns that no query filled.
        found = int((ids >= 0).sum(axis=1).max()) if len(ids) else 0
        return scores[:, :found].astype(np.float32), ids[:, :found].astype(np.int64)

    def reconstruct(self, id_: int) -> Vectors:
        return np.asarray(self._index.reconstruct(int(id_)), dtype=np.float32)[None, :]

    def info(self) -> IndexInfo:
        return IndexInfo(self.encoder, self.dim, self.kind, len(self), self.params)

    def save(self, directory: Path) -> None:
        """Write the index atomically: readers see either the old or the new version."""
        directory.mkdir(parents=True, exist_ok=True)
        tmp_index = directory / (INDEX_FILE + ".tmp")
        tmp_info = directory / (INFO_FILE + ".tmp")
        faiss.write_index(self._index, str(tmp_index))
        tmp_info.write_text(json.dumps(asdict(self.info()), indent=2), encoding="utf-8")
        self._save_extra(directory)
        tmp_index.replace(directory / INDEX_FILE)
        tmp_info.replace(directory / INFO_FILE)

    def _save_extra(self, directory: Path) -> None:
        pass

    @classmethod
    def load(cls, directory: Path) -> VectorIndex:
        """Load an index of any kind (or only of `cls`'s kind, if called on a subclass)."""
        info = json.loads((directory / INFO_FILE).read_text(encoding="utf-8"))
        kinds = {c.kind: c for c in (FlatIndex, HnswIndex)}
        kind = info.get("kind")
        if kind not in kinds or (cls is not VectorIndex and kind != cls.kind):
            raise ValueError(f"unsupported index kind {kind!r}")
        loaded = kinds[kind].from_faiss(
            info["encoder"],
            int(info["dim"]),
            faiss.read_index(str(directory / INDEX_FILE)),
            info.get("params", {}),
            directory,
        )
        if len(loaded) != int(info["count"]):
            raise ValueError(f"index has {len(loaded)} vectors but index.json says {info['count']}")
        return loaded

    @classmethod
    def from_faiss(
        cls, encoder: str, dim: int, index: Any, params: dict[str, Any], directory: Path
    ) -> VectorIndex:
        raise NotImplementedError


class FlatIndex(VectorIndex):
    """Exact search."""

    kind = "flat-ip"

    def __init__(self, encoder: str, dim: int, _index: Any = None) -> None:
        super().__init__(
            encoder,
            dim,
            _index if _index is not None else faiss.IndexIDMap2(faiss.IndexFlatIP(dim)),
        )

    def remove(self, ids: IdArray) -> int:
        selector = faiss.IDSelectorBatch(np.ascontiguousarray(ids, dtype=np.int64))
        return int(self._index.remove_ids(selector))

    def _search(self, queries: Vectors, k: int, allowed: IdFilter | None) -> tuple[Scores, IdArray]:
        params = None
        if allowed is not None:
            params = faiss.SearchParameters(sel=_bitmap_selector(allowed.bitmap))  # pyright: ignore[reportCallIssue]
        return self._index.search(queries, k, params=params)

    @classmethod
    def from_faiss(
        cls, encoder: str, dim: int, index: Any, params: dict[str, Any], directory: Path
    ) -> FlatIndex:
        return cls(encoder, dim, index)


# Under a filter, a graph search at the usual depth misses many matches (purple, 1% of the
# 200k corpus: recall@10 0.53). The search is widened in proportion to the share of the
# index the filter leaves (efSearch / share, up to MAX_EF), unless scanning the allowed
# vectors exactly would cost less. Measured at 768-d (scripts/update_bench.py): one unit of
# efSearch costs about as much as scanning SCAN_PER_EF vectors.
MAX_EF = 2048
SCAN_PER_EF = 8


def widened_ef(allowed: int, stored: int, ef_search: int, k: int) -> int:
    """efSearch for a graph search that may visit only `allowed` of `stored` vectors."""
    ef = max(k, ef_search)
    if allowed < stored:
        ef = min(MAX_EF, max(ef, math.ceil(ef * stored / max(allowed, 1))))
    return ef


def filtered_plan(allowed: int, stored: int, ef_search: int, k: int) -> tuple[str, int]:
    """("scan", 0) or ("graph", efSearch) for a filter that leaves `allowed` of `stored`."""
    ef = widened_ef(allowed, stored, ef_search, k)
    if allowed <= SCAN_PER_EF * ef:
        return "scan", 0
    return "graph", ef


class HnswIndex(VectorIndex):
    """Approximate search on an HNSW graph, with tombstones for removed ids."""

    kind = "hnsw-ip"

    def __init__(self, encoder: str, dim: int, spec: IndexSpec | None = None) -> None:
        spec = spec or IndexSpec(kind="hnsw")
        if spec.sq8:
            graph = faiss.IndexHNSWSQ(
                dim,
                faiss.ScalarQuantizer.QT_8bit,  # pyright: ignore[reportArgumentType]
                spec.m,
                faiss.METRIC_INNER_PRODUCT,
            )
        else:
            graph = faiss.IndexHNSWFlat(dim, spec.m, faiss.METRIC_INNER_PRODUCT)
        graph.hnsw.efConstruction = spec.ef_construction
        super().__init__(encoder, dim, faiss.IndexIDMap2(graph))
        self.spec = spec
        self._reset_positions()

    def _reset_positions(self) -> None:
        self._pos_ids = faiss.vector_to_array(self._index.id_map).astype(np.int64)
        self._live = np.ones(len(self._pos_ids), dtype=np.bool_)
        self._pos_of = np.full(
            int(self._pos_ids.max()) + 1 if len(self._pos_ids) else 0, -1, np.int64
        )
        self._pos_of[self._pos_ids] = np.arange(len(self._pos_ids))
        self._removed_bitmap: npt.NDArray[np.uint8] | None = None

    @property
    def params(self) -> dict[str, Any]:
        return self.spec.params()

    @property
    def tombstones(self) -> int:
        return int((~self._live).sum())

    def __len__(self) -> int:
        return int(self._live.sum())

    def _positions(self, ids: IdArray) -> IdArray:
        """Position of each id in the graph, or -1."""
        ids = np.asarray(ids, dtype=np.int64)
        known = (ids >= 0) & (ids < len(self._pos_of))
        out = np.full(len(ids), -1, dtype=np.int64)
        out[known] = self._pos_of[ids[known]]
        return out

    def _stored(self, ids: IdArray) -> npt.NDArray[np.bool_]:
        return self._positions(ids) >= 0

    def contains(self, ids: IdArray) -> npt.NDArray[np.bool_]:
        pos = self._positions(ids)
        found = pos >= 0
        out = np.zeros(len(pos), dtype=np.bool_)
        out[found] = self._live[pos[found]]
        return out

    def ids(self) -> IdArray:
        return self._pos_ids[self._live]

    def _added(self, ids: IdArray) -> None:
        start = len(self._pos_ids)
        self._pos_ids = np.concatenate([self._pos_ids, ids])
        self._live = np.concatenate([self._live, np.ones(len(ids), dtype=np.bool_)])
        top = int(ids.max()) + 1
        if top > len(self._pos_of):
            grown = np.full(top, -1, dtype=np.int64)
            grown[: len(self._pos_of)] = self._pos_of
            self._pos_of = grown
        self._pos_of[ids] = np.arange(start, start + len(ids))

    def remove(self, ids: IdArray) -> int:
        """Tombstone `ids`: they stop being found, but stay in the graph until a rebuild.
        A removed id cannot be added again before then."""
        pos = self._positions(ids)
        pos = pos[pos >= 0]
        pos = pos[self._live[pos]]
        self._live[pos] = False
        self._removed_bitmap = None
        return len(pos)

    def _removed(self) -> npt.NDArray[np.uint8]:
        if self._removed_bitmap is None:
            dead = np.zeros(len(self._pos_of), dtype=np.bool_)
            dead[self._pos_ids[~self._live]] = True
            self._removed_bitmap = np.packbits(dead, bitorder="little")
        return self._removed_bitmap

    def _search(self, queries: Vectors, k: int, allowed: IdFilter | None) -> tuple[Scores, IdArray]:
        stored = len(self._pos_ids)
        selectors: list[Any] = []  # kept referenced until the search returns
        if allowed is not None:
            path, ef = filtered_plan(allowed.count, stored, self.spec.ef_search, k)
            if path == "scan":
                return self._exact_subset(queries, k, allowed)
            selectors.append(_bitmap_selector(allowed.bitmap))
        else:
            ef = widened_ef(len(self), stored, self.spec.ef_search, k)  # tombstones only
        if self.tombstones:
            selectors.append(faiss.IDSelectorNot(_bitmap_selector(self._removed())))
        if len(selectors) == 2:
            selectors.append(faiss.IDSelectorAnd(selectors[0], selectors[1]))
        params = faiss.SearchParametersHNSW(efSearch=ef)  # pyright: ignore[reportCallIssue]
        if selectors:
            params.sel = selectors[-1]
        return self._index.search(queries, k, params=params)

    def _exact_subset(self, queries: Vectors, k: int, allowed: IdFilter) -> tuple[Scores, IdArray]:
        """Scan only the allowed vectors, in the graph's own vector storage."""
        pos = self._positions(allowed.ids())
        pos = pos[pos >= 0]
        pos = pos[self._live[pos]]
        n = queries.shape[0]
        if not len(pos):
            return np.full((n, k), -np.inf, np.float32), np.full((n, k), -1, np.int64)
        mask = np.zeros(len(self._pos_ids), dtype=np.bool_)
        mask[pos] = True
        storage = faiss.downcast_index(faiss.downcast_index(self._index.index).storage)
        selector = _bitmap_selector(np.packbits(mask, bitorder="little"))
        params = faiss.SearchParameters(sel=selector)  # pyright: ignore[reportCallIssue]
        scores, found = storage.search(queries, k, params=params)
        ids = np.where(found >= 0, self._pos_ids[np.maximum(found, 0)], -1)
        return scores, ids

    def _save_extra(self, directory: Path) -> None:
        removed = directory / REMOVED_FILE
        if self.tombstones:
            with removed.with_suffix(".tmp").open("wb") as f:
                np.save(f, self._pos_ids[~self._live])
            removed.with_suffix(".tmp").replace(removed)
        else:
            removed.unlink(missing_ok=True)

    @classmethod
    def from_faiss(
        cls, encoder: str, dim: int, index: Any, params: dict[str, Any], directory: Path
    ) -> HnswIndex:
        loaded = cls.__new__(cls)
        VectorIndex.__init__(loaded, encoder, dim, index)
        loaded.spec = IndexSpec(kind="hnsw", **params)
        loaded._reset_positions()
        removed = directory / REMOVED_FILE
        if removed.is_file():
            loaded.remove(np.load(removed, allow_pickle=False))
        return loaded


def build_index(
    spec: IndexSpec, encoder: str, dim: int, ids: IdArray, vectors: Vectors
) -> VectorIndex:
    index: VectorIndex = (
        FlatIndex(encoder, dim) if spec.kind == "flat" else HnswIndex(encoder, dim, spec)
    )
    if len(ids):
        index.add(ids, vectors)
    return index


def spec_of(index: VectorIndex) -> IndexSpec:
    return index.spec if isinstance(index, HnswIndex) else IndexSpec()


def live_vectors(index: VectorIndex) -> tuple[IdArray, Vectors]:
    """Every findable id with its vector (decoded, so approximate for 8-bit indexes)."""
    ids = index.ids()
    inner = faiss.downcast_index(index._index.index)  # pyright: ignore[reportPrivateUsage]
    stored = faiss.vector_to_array(index._index.id_map).astype(np.int64)  # pyright: ignore[reportPrivateUsage]
    vectors = np.asarray(inner.reconstruct_n(0, inner.ntotal), dtype=np.float32)
    keep = np.isin(stored, ids)
    return stored[keep], vectors[keep]
