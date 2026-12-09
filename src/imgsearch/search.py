"""Search service: loads every index once, then answers image, text and colour queries
from memory. No files are read or written per query."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .colours import COLOUR_NAMES
from .corpus import CorpusPaths
from .encoders.base import ImageEncoder, TextEncoder
from .index import FlatIndex
from .metadata import ImageRecord, MetadataStore

COLOUR_MIN_FRACTION = 0.15
MAX_K = 100


class CorpusInconsistentError(RuntimeError):
    """The indexes and the metadata store do not hold the same image ids."""


class UnknownColourError(ValueError):
    pass


@dataclass(frozen=True)
class SearchHit:
    id: int
    score: float
    record: ImageRecord


@dataclass(frozen=True)
class SearchResult:
    hits: list[SearchHit]
    timings_ms: dict[str, float] = field(default_factory=dict[str, float])


class _Timer:
    def __init__(self) -> None:
        self.timings: dict[str, float] = {}
        self._last = time.perf_counter()

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.timings[name] = round((now - self._last) * 1000, 3)
        self._last = now


class SearchService:
    def __init__(
        self,
        paths: CorpusPaths,
        image_encoder: ImageEncoder,
        text_encoder: TextEncoder,
    ) -> None:
        self.paths = paths
        self.store = MetadataStore(paths.metadata, read_only=True)
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.image_index = FlatIndex.load(paths.index_dir(image_encoder.name))
        self.text_index = FlatIndex.load(paths.index_dir(text_encoder.name))
        self._check_consistency()

    def _check_consistency(self) -> None:
        ids = np.array(self.store.all_ids(), dtype=np.int64)
        for index in (self.image_index, self.text_index):
            if len(index) != len(ids) or not index.contains(ids).all():
                raise CorpusInconsistentError(
                    f"index {index.encoder!r} has {len(index)} vectors but the metadata store "
                    f"has {len(ids)} images; re-run ingest to repair"
                )

    def __len__(self) -> int:
        return len(self.image_index)

    def _allowed(self, colour: str | None) -> np.ndarray | None:
        if colour is None:
            return None
        if colour not in COLOUR_NAMES:
            raise UnknownColourError(f"unknown colour {colour!r}")
        ids = self.store.ids_with_colour(colour, COLOUR_MIN_FRACTION, limit=len(self) or 1)
        return np.array(ids, dtype=np.int64)

    def _hits(self, scores: np.ndarray, ids: np.ndarray, timer: _Timer) -> SearchResult:
        id_list = [int(i) for i in ids[0] if i >= 0]
        records = self.store.get_many(id_list)
        hits = [
            SearchHit(id=i, score=float(s), record=r)
            for i, s, r in zip(id_list, scores[0], records, strict=False)
            if r is not None
        ]
        timer.lap("metadata")
        return SearchResult(hits=hits, timings_ms=timer.timings)

    def search_by_image(
        self, image: Image.Image, k: int = 10, colour: str | None = None
    ) -> SearchResult:
        timer = _Timer()
        allowed = self._allowed(colour)
        query = self.image_encoder.encode_images([image])
        timer.lap("encode")
        scores, ids = self.image_index.search(query, min(k, MAX_K), allowed_ids=allowed)
        timer.lap("search")
        return self._hits(scores, ids, timer)

    def search_by_text(self, text: str, k: int = 10, colour: str | None = None) -> SearchResult:
        timer = _Timer()
        allowed = self._allowed(colour)
        query = self.text_encoder.encode_texts([text])
        timer.lap("encode")
        scores, ids = self.text_index.search(query, min(k, MAX_K), allowed_ids=allowed)
        timer.lap("search")
        return self._hits(scores, ids, timer)

    def browse_colour(self, colour: str, k: int = 10) -> SearchResult:
        """Images where `colour` is most dominant; score = fraction of the image."""
        timer = _Timer()
        if colour not in COLOUR_NAMES:
            raise UnknownColourError(f"unknown colour {colour!r}")
        ids = self.store.ids_with_colour(colour, COLOUR_MIN_FRACTION, limit=min(k, MAX_K))
        records = self.store.get_many(ids)
        hits = [
            SearchHit(id=r.id, score=r.colours.get(colour, 0.0), record=r)
            for r in records
            if r is not None
        ]
        timer.lap("metadata")
        return SearchResult(hits=hits, timings_ms=timer.timings)
