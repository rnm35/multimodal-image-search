"""Search service: loads every index once, then answers image, text and colour queries
from memory. No files are read or written per query.

`reload()` switches to newly published index versions without stopping: it loads them
beside the current ones, checks them against the metadata, and replaces everything a
query uses in one assignment. A query that already started finishes on the old version.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .colour_index import TOP_IMAGES, ColourIndex
from .colours import COLOUR_NAMES
from .corpus import CorpusPaths
from .encoders.base import ImageEncoder, TextEncoder, Vectors, l2_normalise
from .index import IdFilter, VectorIndex
from .metadata import ImageRecord, MetadataStore

log = logging.getLogger(__name__)

MAX_K = TOP_IMAGES

# Weight of the text in a combined query, chosen with `imgsearch eval composed`. Image
# similarities vary more between photos than text similarities do, so with equal weights
# the photo drowns out the text.
DEFAULT_TEXT_WEIGHT = 0.75


def combine(image: Vectors, text: Vectors, text_weight: float = DEFAULT_TEXT_WEIGHT) -> Vectors:
    """One query vector from an image vector and a text vector of the same model:
    `text_weight` 0 is the image alone, 1 the text alone."""
    if not 0.0 <= text_weight <= 1.0:
        raise ValueError(f"text_weight must be between 0 and 1, not {text_weight}")
    return l2_normalise((1.0 - text_weight) * image + text_weight * text)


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


@dataclass(frozen=True)
class _State:
    """Everything a query reads, swapped as one unit."""

    image_index: VectorIndex
    text_index: VectorIndex
    colours: ColourIndex
    versions: dict[str, str]


class SearchService:
    def __init__(
        self,
        paths: CorpusPaths,
        image_encoder: ImageEncoder,
        text_encoder: TextEncoder,
        *,
        live: bool = False,
    ) -> None:
        """`live`: other processes may publish index versions and change the metadata
        while this service runs (see `reload`)."""
        self.paths = paths
        self.store = MetadataStore(paths.metadata, read_only=True, live=live)
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self._state = self._load(self._current_versions())

    def _names(self) -> list[str]:
        # One model serving both roles has one index: load it once.
        return list(dict.fromkeys([self.image_encoder.name, self.text_encoder.name]))

    def _current_versions(self) -> dict[str, str]:
        versions: dict[str, str] = {}
        for name in self._names():
            version = self.paths.index_store(name).current()
            if version is None:
                raise CorpusInconsistentError(f"no index for {name!r}; run ingest first")
            versions[name] = version
        return versions

    def _load(self, versions: dict[str, str]) -> _State:
        indexes = {n: self.paths.index_store(n).load(v) for n, v in versions.items()}
        self._check_consistency(indexes.values())
        return _State(
            image_index=indexes[self.image_encoder.name],
            text_index=indexes[self.text_encoder.name],
            colours=ColourIndex.load_or_build(self.paths.colours, self.store),
            versions=versions,
        )

    def _check_consistency(self, indexes: Iterable[VectorIndex]) -> None:
        ids = np.array(self.store.all_ids(), dtype=np.int64)
        for index in indexes:
            if len(index) != len(ids) or not index.contains(ids).all():
                raise CorpusInconsistentError(
                    f"index {index.encoder!r} has {len(index)} vectors but the metadata store "
                    f"has {len(ids)} images; re-run ingest to repair"
                )

    def reload(self) -> bool:
        """Switch to the current index versions if they changed. Returns True if it
        switched. If the new versions do not match the metadata (an update is half
        done), keeps serving the old ones and raises CorpusInconsistentError."""
        versions = self._current_versions()
        if versions == self._state.versions:
            return False
        self._state = self._load(versions)
        log.info("switched to index versions %s", versions)
        return True

    @property
    def versions(self) -> dict[str, str]:
        return dict(self._state.versions)

    @property
    def image_index(self) -> VectorIndex:
        return self._state.image_index

    @property
    def text_index(self) -> VectorIndex:
        return self._state.text_index

    def __len__(self) -> int:
        return len(self._state.image_index)

    @staticmethod
    def _allowed(state: _State, colour: str | None) -> IdFilter | None:
        if colour is None:
            return None
        if colour not in COLOUR_NAMES:
            raise UnknownColourError(f"unknown colour {colour!r}")
        return state.colours.allowed(colour)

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
        state = self._state
        allowed = self._allowed(state, colour)
        query = self.image_encoder.encode_images([image])
        timer.lap("encode")
        scores, ids = state.image_index.search(query, min(k, MAX_K), allowed=allowed)
        timer.lap("search")
        return self._hits(scores, ids, timer)

    def search_by_text(self, text: str, k: int = 10, colour: str | None = None) -> SearchResult:
        timer = _Timer()
        state = self._state
        allowed = self._allowed(state, colour)
        query = self.text_encoder.encode_texts([text])
        timer.lap("encode")
        scores, ids = state.text_index.search(query, min(k, MAX_K), allowed=allowed)
        timer.lap("search")
        return self._hits(scores, ids, timer)

    def search_combined(
        self,
        image: Image.Image,
        text: str,
        k: int = 10,
        colour: str | None = None,
        text_weight: float = DEFAULT_TEXT_WEIGHT,
    ) -> SearchResult:
        """Images like `image`, changed as `text` says. Both halves of the query come from
        the text encoder: only its image vectors share a space with text."""
        timer = _Timer()
        state = self._state
        allowed = self._allowed(state, colour)
        query = combine(
            self.text_encoder.encode_images([image]),
            self.text_encoder.encode_texts([text]),
            text_weight,
        )
        timer.lap("encode")
        scores, ids = state.text_index.search(query, min(k, MAX_K), allowed=allowed)
        timer.lap("search")
        return self._hits(scores, ids, timer)

    def browse_colour(self, colour: str, k: int = 10) -> SearchResult:
        """Images where `colour` is most dominant; score = fraction of the image."""
        timer = _Timer()
        if colour not in COLOUR_NAMES:
            raise UnknownColourError(f"unknown colour {colour!r}")
        ids = self._state.colours.best(colour, min(k, MAX_K))
        records = self.store.get_many(ids)
        hits = [
            SearchHit(id=r.id, score=r.colours.get(colour, 0.0), record=r)
            for r in records
            if r is not None
        ]
        timer.lap("metadata")
        return SearchResult(hits=hits, timings_ms=timer.timings)
