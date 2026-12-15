"""Search service: loads every index once, then answers image, text and colour queries
from memory. No files are read or written per query.

`reload()` switches to newly published index versions without stopping: it loads them
beside the current ones, checks them against the metadata, and replaces everything a
query uses in one assignment. A query that already started finishes on the old version.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from .categories import CategoryIndex, UnknownCategoryError
from .colour_index import TOP_IMAGES, ColourIndex
from .colours import COLOUR_NAMES
from .corpus import CorpusPaths
from .encoders.base import ImageEncoder, TextEncoder, Vectors, l2_normalise
from .index import IdArray, IdFilter, Scores, VectorIndex
from .labels import LabelIndex
from .metadata import ImageRecord, MetadataStore
from .shards import ShardedIndex, Transport, read_manifest
from .stats import load_or_build_stats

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


# Hybrid text search: the top HYBRID_CANDIDATES of vector search and of label search (BM25)
# merged by reciprocal rank fusion (Cormack, Clarke and Buettcher, 2009): a photo scores
# sum(weight / (RRF_K + rank)) over the lists it is in. Ranks, not scores, are fused, so
# cosines and BM25 scores need no common scale. RRF_K = 60 is the paper's value. The label
# weight was chosen on half of 10,000 Localized Narratives queries at 1M images
# (scripts/hybrid_eval.py, eval/hybrid/train1m.json): 0.75 lifts recall@10 on the other
# half from 0.174 to 0.187; at 1.0, label matches of filler words ("see", "image") push out
# good vector results (0.165), and at 1.5 they take over (0.069). On short, everyday queries
# (the 240 judged queries in eval/queries) labels do not help at any weight: nDCG@10 falls
# from 0.908 to 0.894 at 0.75 and 0.905 at 0.25, mostly on specific queries, because labels
# match the subject but not the details ("a red umbrella" finds umbrellas of any colour). So
# hybrid search is off unless asked for.
HYBRID_CANDIDATES = 100
RRF_K = 60
LABEL_WEIGHT = 0.75
# Exclusions ("a cat that is not black"): each excluded phrase is searched to this depth, and
# a candidate is dropped when it matches the phrase better than it matches the query. Text
# encoders largely ignore negation, so "not black" has to be handled outside the vector.
EXCLUDE_DEPTH = 1000
MAX_EXCLUDE = 3
# The deepest search the router asks a shard for: exclusions look EXCLUDE_DEPTH deep.
SHARD_MAX_K = max(MAX_K, EXCLUDE_DEPTH)


def fuse(
    ranked: Sequence[IdArray], weights: Sequence[float], k: int, rrf_k: int = RRF_K
) -> tuple[IdArray, Scores]:
    """Reciprocal rank fusion of ranked id lists (best first); the top `k` ids and their
    fused scores. Ties keep the order of the first list, then the next."""
    if len(ranked) != len(weights):
        raise ValueError("one weight per list")
    scores: dict[int, float] = {}
    for ids, weight in zip(ranked, weights, strict=True):
        for rank, id_ in enumerate(ids.tolist(), start=1):
            if id_ >= 0:
                scores[id_] = scores.get(id_, 0.0) + weight / (rrf_k + rank)
    top = sorted(scores.items(), key=lambda item: -item[1])[:k]  # stable: first seen wins ties
    return (
        np.array([i for i, _ in top], dtype=np.int64),
        np.array([s for _, s in top], dtype=np.float32),
    )


class LabelsUnavailableError(ValueError):
    """Hybrid search was asked for, but this corpus has no label index."""


class CorpusInconsistentError(RuntimeError):
    """The indexes and the metadata store do not hold the same image ids."""


class UnknownColourError(ValueError):
    pass


class UnknownImageError(KeyError):
    """No indexed image has this id."""


@dataclass(frozen=True)
class SearchHit:
    id: int
    score: float
    record: ImageRecord


@dataclass(frozen=True)
class GalleryPage:
    records: list[ImageRecord]
    next_cursor: int | None  # pass as `after` for the next page; None at the end
    total: int | None  # images matching the filters (None if counting would be slow)


MAX_PAGE = 100


@dataclass(frozen=True)
class SearchResult:
    hits: list[SearchHit]
    timings_ms: dict[str, float] = field(default_factory=dict[str, float])


class _Timer:
    def __init__(self) -> None:
        self.timings: dict[str, float] = {}
        self._last = time.perf_counter()

    def lap(self, name: str) -> None:
        """Time since the last lap, added to `name` (a stage can run more than once)."""
        now = time.perf_counter()
        self.timings[name] = round(self.timings.get(name, 0.0) + (now - self._last) * 1000, 3)
        self._last = now


@dataclass(frozen=True)
class _State:
    """Everything a query reads, swapped as one unit."""

    image_index: VectorIndex | ShardedIndex
    text_index: VectorIndex | ShardedIndex
    colours: ColourIndex
    categories: CategoryIndex | None
    labels: LabelIndex | None
    versions: dict[str, str]


class SearchService:
    def __init__(
        self,
        paths: CorpusPaths,
        image_encoder: ImageEncoder,
        text_encoder: TextEncoder,
        *,
        live: bool = False,
        shards: Sequence[Transport] | None = None,
    ) -> None:
        """`live`: other processes may publish index versions and change the metadata
        while this service runs (see `reload`). `shards`: search the index split across
        these shard services (see `imgsearch.shards`) instead of holding it here."""
        self.paths = paths
        self.store = MetadataStore(paths.metadata, read_only=True, live=live)
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self._shards = list(shards) if shards else None
        self._stats: dict[str, Any] | None = None
        self._stats_lock = threading.Lock()
        self._pool = (
            ThreadPoolExecutor(max_workers=4 * len(self._shards), thread_name_prefix="shard")
            if self._shards
            else None
        )
        self._state = (
            self._load_sharded(self._shards, self._pool)
            if self._shards and self._pool
            else self._load(self._current_versions())
        )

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
            categories=CategoryIndex.load_current(self.paths.categories, self.store),
            labels=self._label_index(),
            versions=versions,
        )

    def _load_sharded(self, shards: Sequence[Transport], pool: ThreadPoolExecutor) -> _State:
        manifest = read_manifest(self.paths.root)
        dims = {self.image_encoder.name: self.image_encoder.dim}
        dims.setdefault(self.text_encoder.name, self.text_encoder.dim)
        indexes = {n: ShardedIndex(n, dims[n], shards, manifest, pool) for n in self._names()}
        # Only counts can be checked here: the ids live in the shards. `check_shards` asks
        # them what they hold.
        count = self.store.extent()[0]
        for index in indexes.values():
            if len(index) != count:
                raise CorpusInconsistentError(
                    f"shards hold {len(index)} {index.encoder!r} vectors but the metadata store "
                    f"has {count} images"
                )
        return _State(
            image_index=indexes[self.image_encoder.name],
            text_index=indexes[self.text_encoder.name],
            colours=ColourIndex.load_or_build(self.paths.colours, self.store),
            categories=CategoryIndex.load_current(self.paths.categories, self.store),
            labels=self._label_index(),
            versions={n: "+".join(i.versions) for n, i in indexes.items()},
        )

    def _label_index(self) -> LabelIndex | None:
        return LabelIndex(self.paths.labels) if self.paths.labels.is_file() else None

    @property
    def labels(self) -> LabelIndex | None:
        return self._state.labels

    def labels_of(self, ids: Sequence[int]) -> dict[int, list[str]]:
        """Each id's Open Images labels; ids without labels are left out."""
        labels = self._state.labels
        return labels.labels_of(ids) if labels is not None else {}

    @property
    def sharded(self) -> bool:
        return self._shards is not None

    def check_shards(self) -> list[dict[str, Any]]:
        """Ask every shard what it holds (waking cold ones); raises ShardError on a
        mismatch with the manifest. Empty when the index is held here."""
        replies: list[dict[str, Any]] = []
        for index in dict.fromkeys([self._state.image_index, self._state.text_index]):
            if isinstance(index, ShardedIndex):
                replies = index.check()
        return replies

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
        if self._shards:
            return False  # shards change only with a new manifest and a restart
        versions = self._current_versions()
        if versions == self._state.versions:
            return False
        self._state = self._load(versions)
        with self._stats_lock:
            self._stats = None
        log.info("switched to index versions %s", versions)
        return True

    @property
    def versions(self) -> dict[str, str]:
        return dict(self._state.versions)

    @property
    def image_index(self) -> VectorIndex | ShardedIndex:
        return self._state.image_index

    @property
    def text_index(self) -> VectorIndex | ShardedIndex:
        return self._state.text_index

    def __len__(self) -> int:
        return len(self._state.image_index)

    @property
    def categories(self) -> CategoryIndex | None:
        return self._state.categories

    def categories_of(self, ids: Sequence[int]) -> dict[int, list[str]]:
        categories = self._state.categories
        return {i: categories.of(i) if categories else [] for i in ids}

    @staticmethod
    def _category_index(state: _State) -> CategoryIndex:
        if state.categories is None:
            raise UnknownCategoryError("this corpus has no categories")
        return state.categories

    @staticmethod
    def _allowed(state: _State, colour: str | None, category: str | None) -> IdFilter | None:
        allowed: IdFilter | None = None
        if colour is not None:
            if colour not in COLOUR_NAMES:
                raise UnknownColourError(f"unknown colour {colour!r}")
            allowed = state.colours.allowed(colour)
        if category is not None:
            by_category = SearchService._category_index(state).allowed(category)
            allowed = by_category if allowed is None else allowed & by_category
        return allowed

    @staticmethod
    def _search(
        index: VectorIndex | ShardedIndex,
        query: np.ndarray,
        k: int,
        allowed: IdFilter | None,
        timer: _Timer,
    ) -> tuple[Scores, IdArray]:
        if isinstance(index, ShardedIndex):
            scores, ids, timings = index.search_shards(
                query, k, allowed.terms if allowed is not None else None
            )
            timer.lap("search")
            timer.timings.update(timings)
        else:
            scores, ids = index.search(query, k, allowed=allowed)
            timer.lap("search")
        return scores, ids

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
        self,
        image: Image.Image,
        k: int = 10,
        colour: str | None = None,
        category: str | None = None,
    ) -> SearchResult:
        timer = _Timer()
        state = self._state
        allowed = self._allowed(state, colour, category)
        query = self.image_encoder.encode_images([image])
        timer.lap("encode")
        scores, ids = self._search(state.image_index, query, min(k, MAX_K), allowed, timer)
        return self._hits(scores, ids, timer)

    def search_by_text(
        self,
        text: str,
        k: int = 10,
        colour: str | None = None,
        category: str | None = None,
        hybrid: bool = False,
        exclude: Sequence[str] = (),
    ) -> SearchResult:
        """Photos matching `text`. `hybrid` also searches the photos' labels (BM25) and fuses
        the two rankings; scores are then fused scores, not cosines. `exclude` names photos
        to leave out (up to MAX_EXCLUDE phrases, e.g. "a black cat"): a candidate is dropped
        when its similarity to a phrase is higher than its similarity to `text`."""
        timer = _Timer()
        state = self._state
        if hybrid and state.labels is None:
            raise LabelsUnavailableError("this corpus has no label index")
        exclude = [e.strip() for e in exclude if e.strip()][:MAX_EXCLUDE]
        allowed = self._allowed(state, colour, category)
        query = self.text_encoder.encode_texts([text])
        timer.lap("encode")
        if not hybrid and not exclude:
            scores, ids = self._search(state.text_index, query, min(k, MAX_K), allowed, timer)
            return self._hits(scores, ids, timer)
        scores, vector_ids = self._search(
            state.text_index, query, HYBRID_CANDIDATES, allowed, timer
        )
        if exclude:
            scores, vector_ids = self._exclude(state, scores, vector_ids, exclude, allowed, timer)
        if not hybrid or state.labels is None:
            n = min(k, MAX_K)
            return self._hits(scores[:, :n], vector_ids[:, :n], timer)
        label_hits = state.labels.search(text, HYBRID_CANDIDATES, allowed)
        timer.lap("labels")
        ids, scores = fuse([vector_ids[0], label_hits.ids], [1.0, LABEL_WEIGHT], min(k, MAX_K))
        timer.lap("fusion")
        return self._hits(scores[None, :], ids[None, :], timer)

    def _exclude(
        self,
        state: _State,
        scores: Scores,
        ids: IdArray,
        exclude: Sequence[str],
        allowed: IdFilter | None,
        timer: _Timer,
    ) -> tuple[Scores, IdArray]:
        """Drop candidates that match an excluded phrase better than the query."""
        vectors = self.text_encoder.encode_texts(list(exclude))
        timer.lap("encode_exclude")
        closest: dict[int, float] = {}
        for vector in vectors:
            ex_scores, ex_ids = self._search(
                state.text_index, vector[None, :], EXCLUDE_DEPTH, allowed, timer
            )
            for i, s in zip(ex_ids[0].tolist(), ex_scores[0].tolist(), strict=True):
                if i >= 0 and s > closest.get(i, -np.inf):
                    closest[i] = s
        keep = np.array(
            [
                i >= 0 and closest.get(int(i), -np.inf) <= s
                for i, s in zip(ids[0], scores[0], strict=True)
            ],
            dtype=bool,
        )
        timer.lap("exclude")
        return scores[:, keep], ids[:, keep]

    def search_similar(
        self,
        image_id: int,
        k: int = 10,
        text: str = "",
        colour: str | None = None,
        category: str | None = None,
        text_weight: float = DEFAULT_TEXT_WEIGHT,
    ) -> SearchResult:
        """Photos like the indexed photo `image_id` (from its stored vector, so no photo file
        is needed), optionally changed as `text` says. The photo itself is left out."""
        timer = _Timer()
        state = self._state
        allowed = self._allowed(state, colour, category)
        try:
            vector = state.text_index.reconstruct(int(image_id))
        except (RuntimeError, KeyError, IndexError) as exc:
            raise UnknownImageError(f"no image {image_id}") from exc
        query = (
            combine(vector, self.text_encoder.encode_texts([text]), text_weight)
            if text.strip()
            else l2_normalise(vector)
        )
        timer.lap("encode")
        n = min(k, MAX_K)
        scores, ids = self._search(state.text_index, query, n + 1, allowed, timer)
        keep = ids[0] != int(image_id)
        return self._hits(scores[:, keep][:, :n], ids[:, keep][:, :n], timer)

    def search_combined(
        self,
        image: Image.Image,
        text: str,
        k: int = 10,
        colour: str | None = None,
        text_weight: float = DEFAULT_TEXT_WEIGHT,
        category: str | None = None,
    ) -> SearchResult:
        """Images like `image`, changed as `text` says. Both halves of the query come from
        the text encoder: only its image vectors share a space with text."""
        timer = _Timer()
        state = self._state
        allowed = self._allowed(state, colour, category)
        query = combine(
            self.text_encoder.encode_images([image]),
            self.text_encoder.encode_texts([text]),
            text_weight,
        )
        timer.lap("encode")
        scores, ids = self._search(state.text_index, query, min(k, MAX_K), allowed, timer)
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

    def browse_category(self, category: str, k: int = 10) -> SearchResult:
        """The images that match `category` best; score = cosine to its prompt."""
        timer = _Timer()
        categories = self._category_index(self._state)
        ids = categories.best(category, min(k, MAX_K))
        records = self.store.get_many(ids)
        column = categories.check(category)
        hits = [
            SearchHit(id=r.id, score=float(categories.scores[r.id, column]), record=r)
            for r in records
            if r is not None
        ]
        timer.lap("metadata")
        return SearchResult(hits=hits, timings_ms=timer.timings)

    def gallery(
        self,
        after: int = 0,
        limit: int = 24,
        colour: str | None = None,
        category: str | None = None,
        licence: str | None = None,
    ) -> GalleryPage:
        """Every image in id order, a page at a time, optionally filtered. Cursor paging:
        each page costs the same however deep it is (an offset would rescan the skipped
        rows)."""
        limit = max(1, min(limit, MAX_PAGE))
        allowed = self._allowed(self._state, colour, category)
        if allowed is None:
            records = self.store.page(after, limit + 1, licence)
            # Counting by licence scans every row (no index on it): use the stats' counts.
            total = self.stats()["licences"].get(licence, 0) if licence else len(self)
        else:
            records = self._filtered_page(allowed.ids(), after, limit + 1, licence)
            total = allowed.count if licence is None else None
        more = len(records) > limit
        records = records[:limit]
        return GalleryPage(records, records[-1].id if more else None, total)

    def _filtered_page(
        self, ids: IdArray, after: int, want: int, licence: str | None
    ) -> list[ImageRecord]:
        ids = ids[ids > after]
        found: list[ImageRecord] = []
        start, chunk = 0, want
        while start < len(ids) and len(found) < want:
            batch = [int(i) for i in ids[start : start + chunk]]
            found += [
                r
                for r in self.store.get_many(batch)
                if r is not None and (licence is None or r.licence == licence)
            ]
            start += chunk
            chunk = min(chunk * 4, 4096)  # a rare licence needs wider reads
        return found[:want]

    def stats(self) -> dict[str, Any]:
        """Collection statistics (see imgsearch.stats), worked out on first use."""
        with self._stats_lock:
            if self._stats is None:
                state = self._state
                self._stats = load_or_build_stats(
                    self.paths, self.store, state.colours, state.categories
                )
            return self._stats
