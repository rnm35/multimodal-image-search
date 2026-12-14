"""Zero-shot categories, computed from the stored image vectors (no image is read again).

Each category is a text prompt ("a photo of a dog."), scored against every image vector
by cosine. A photo is in every category whose score clears that category's threshold, so
it can be in several or in none (the MSc version took a softmax over a fixed list, which
always picked exactly one). Thresholds are per category, measured against Open Images'
human-verified labels on our photos; SigLIP's own sigmoid calibration is no use here, as
short prompts score far below the captions it was trained on (the probabilities of a
correct "a photo of a dog." are around 1e-4).

Derived from the index and the metadata store and saved next to them (`categories.npz`):
per image, its cosine to each prompt (float16); the thresholds; the best images per
category; and what it was built from, so a stale file is noticed at start-up.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .encoders.base import TextEncoder, Vectors
from .index import IdArray, IdFilter
from .metadata import MetadataStore

log = logging.getLogger(__name__)

# The MSc's "general" and "detailed" category sets, merged ("object" left out).
CATEGORIES: dict[str, str] = {
    "person": "a photo of a person.",
    "portrait": "a portrait photo of a face.",
    "animal": "a photo of an animal.",
    "dog": "a photo of a dog.",
    "cat": "a photo of a cat.",
    "bird": "a photo of a bird.",
    "vehicle": "a photo of a vehicle.",
    "car": "a photo of a car.",
    "nature": "a photo of nature.",
    "landscape": "a photo of a landscape.",
    "mountain": "a photo of a mountain.",
    "ocean": "a photo of the ocean.",
    "tree": "a photo of a tree.",
    "flower": "a photo of a flower.",
    "sunset": "a photo of a sunset.",
    "food": "a photo of food.",
    "building": "a photo of a building.",
    "city": "a photo of a city.",
    "art": "a photo of art.",
    "sports": "a photo of sports.",
    "technology": "a photo of technology.",
}

# Per encoder and category: the cosine to the prompt at which a photo counts as in the
# category, set against Open Images' human-verified labels on our photos (recall minus
# false-positive rate, maximised on half the labelled photos; the other half's figures are
# in eval/categories/train1m.json, from scripts/category_eval.py).
THRESHOLDS: dict[str, dict[str, float]] = {
    "siglip2-vit-b-16-vocab8": {
        "person": 0.06,
        "portrait": 0.085,
        "animal": 0.0664,
        "dog": 0.0761,
        "cat": 0.0848,
        "bird": 0.0794,
        "vehicle": 0.0574,
        "car": 0.0754,
        "nature": 0.0511,
        "landscape": 0.0651,
        "mountain": 0.0505,
        "ocean": 0.0599,
        "tree": 0.039,
        "flower": 0.077,
        "sunset": 0.087,
        "food": 0.0638,
        "building": 0.0833,
        "city": 0.0515,
        "art": 0.0636,
        "sports": 0.0699,
        "technology": 0.0686,
    },
}

TOP_IMAGES = 100
BATCH = 65536


class UnknownCategoryError(ValueError):
    pass


@dataclass(frozen=True)
class CategoryIndex:
    names: list[str]
    scores: npt.NDArray[np.float16]  # (max id + 1, categories): cosine to each prompt
    thresholds: npt.NDArray[np.float32]  # (categories,): cosine at which a photo is in it
    top: npt.NDArray[np.int64]  # (categories, TOP_IMAGES): ids, best first; -1 = none
    fingerprint: npt.NDArray[np.float64]
    source: str  # encoder name and digest of the prompts and thresholds
    # One filter per category, made once: building it per query cost 3-5 ms at 1M images.
    _filters: dict[str, IdFilter] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        held = self._held()
        filters = {
            n: IdFilter(np.packbits(held[:, i], bitorder="little"), terms={"category": n})
            for i, n in enumerate(self.names)
        }
        object.__setattr__(self, "_filters", filters)

    @classmethod
    def build(
        cls,
        batches: Iterable[tuple[IdArray, Vectors]],
        size: int,
        encoder: TextEncoder,
        fingerprint: npt.NDArray[np.float64],
        categories: dict[str, str] = CATEGORIES,
        thresholds: dict[str, float] | None = None,
    ) -> CategoryIndex:
        """Score every (id, vector) batch against the category prompts. `thresholds`:
        cosine per category (default: the measured ones for this encoder)."""
        names = list(categories)
        cosines = thresholds or default_thresholds(encoder.name, names)
        prompts = encoder.encode_texts([categories[n] for n in names])
        scores = np.full((size, len(names)), -1, dtype=np.float16)
        for ids, vectors in batches:
            scores[ids] = (vectors @ prompts.T).astype(np.float16)
        limits = np.array([cosines[n] for n in names], dtype=np.float32)
        return cls(
            names,
            scores,
            limits,
            _top(scores, limits),
            fingerprint,
            source_of(encoder.name, categories, cosines),
        )

    def check(self, name: str) -> int:
        if name not in self.names:
            raise UnknownCategoryError(f"unknown category {name!r}")
        return self.names.index(name)

    def _held(self) -> npt.NDArray[np.bool_]:
        return self.scores >= self.thresholds.astype(np.float16)[None, :]

    def allowed(self, name: str) -> IdFilter:
        self.check(name)
        return self._filters[name]

    def best(self, name: str, k: int) -> list[int]:
        return [int(i) for i in self.top[self.check(name)][:k] if i >= 0]

    def of(self, id_: int) -> list[str]:
        """Categories of one image, clearest first (by margin over each threshold)."""
        if not 0 <= id_ < len(self.scores):
            return []
        margin = self.scores[id_].astype(np.float32) - self.thresholds
        order = np.argsort(-margin, kind="stable")
        return [self.names[i] for i in order if margin[i] >= 0]

    def counts(self) -> dict[str, int]:
        return {n: f.count for n, f in self._filters.items()}

    def restricted_to(self, ids: IdArray) -> CategoryIndex:
        """Scores for `ids` only, for a shard holding just those images."""
        keep = np.zeros(len(self.scores), dtype=np.bool_)
        keep[ids[ids < len(keep)]] = True
        return CategoryIndex(
            self.names,
            np.where(keep[:, None], self.scores, np.float16(-1)).astype(np.float16),
            self.thresholds,
            np.full_like(self.top, -1),
            np.zeros_like(self.fingerprint),
            self.source,
        )

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                names=np.array(self.names),
                scores=self.scores,
                thresholds=self.thresholds,
                top=self.top,
                fingerprint=self.fingerprint,
                source=np.array(self.source),
            )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> CategoryIndex:
        with np.load(path, allow_pickle=False) as f:
            return cls(
                [str(n) for n in f["names"]],
                f["scores"],
                f["thresholds"],
                f["top"],
                f["fingerprint"],
                str(f["source"]),
            )

    @classmethod
    def load_current(cls, path: Path, store: MetadataStore) -> CategoryIndex | None:
        """The saved categories if they were built for these images, else None (the
        service then runs without categories and says so in the log)."""
        if not path.is_file():
            return None
        loaded = cls.load(path)
        if not np.array_equal(loaded.fingerprint, fingerprint_of(store)):
            log.warning("%s was built for other images; run `imgsearch categories build`", path)
            return None
        return loaded


def default_thresholds(encoder_name: str, names: list[str]) -> dict[str, float]:
    measured = THRESHOLDS.get(encoder_name)
    if measured is None or set(names) - set(measured):
        raise ValueError(f"no measured category thresholds for {encoder_name!r}")
    return {n: measured[n] for n in names}


def fingerprint_of(store: MetadataStore) -> npt.NDArray[np.float64]:
    count, max_id = store.extent()
    return np.array([count, max_id, TOP_IMAGES], dtype=np.float64)


def source_of(encoder_name: str, categories: dict[str, str], thresholds: dict[str, float]) -> str:
    text = repr(sorted(categories.items())) + repr(sorted(thresholds.items()))
    return f"{encoder_name}:{hashlib.sha256(text.encode()).hexdigest()[:16]}"


def _top(
    scores: npt.NDArray[np.float16], thresholds: npt.NDArray[np.float32]
) -> npt.NDArray[np.int64]:
    top = np.full((scores.shape[1], TOP_IMAGES), -1, dtype=np.int64)
    for i in range(scores.shape[1]):
        column = scores[:, i].astype(np.float32)
        held = np.flatnonzero(column >= np.float32(np.float16(thresholds[i])))
        if len(held) > TOP_IMAGES:
            held = held[np.argpartition(-column[held], TOP_IMAGES)[:TOP_IMAGES]]
        best = held[np.argsort(-column[held], kind="stable")]
        top[i, : len(best)] = best
    return top


def batched(ids: IdArray, vectors: Vectors, size: int = BATCH) -> Iterator[tuple[IdArray, Vectors]]:
    for start in range(0, len(ids), size):
        yield ids[start : start + size], vectors[start : start + size]
