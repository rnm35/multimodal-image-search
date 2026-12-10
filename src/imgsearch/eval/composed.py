"""A small benchmark for combined image + text queries, built from COCO captions.

Each query is a photo of a subject (a dog, not on a beach) plus a short text ("on a
beach"); the relevant images show that subject in that setting. Relevance comes from the
five human captions: at least two must mention a word. Captions omit things, so some
correct results count as wrong: compare scores with each other, not with other papers.

Subjects are split into two halves. The weight is chosen on `dev` and reported on `test`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from ..encoders.base import Vectors
from ..search import combine
from .datasets import CaptionSet
from .metrics import average_precision

Split = Literal["dev", "test"]
MENTIONS = 2  # captions (of five) that must mention a word
MIN_RELEVANT = 5
QUERIES_PER_PAIR = 5

# Name -> caption words (regular expressions).
SUBJECTS: dict[str, str] = {
    "airplane": "airplanes?|planes?|jets?",
    "bench": "bench(es)?",
    "bicycle": "bicycles?|bikes?",
    "bird": "birds?",
    "boat": "boats?",
    "bus": "bus|buses",
    "cake": "cakes?",
    "car": "cars?",
    "cat": "cats?|kittens?",
    "clock": "clocks?",
    "cow": "cows?|cattle",
    "dog": "dogs?|puppy|puppies",
    "elephant": "elephants?",
    "giraffe": "giraffes?",
    "horse": "horses?",
    "laptop": "laptops?",
    "motorcycle": "motorcycles?|motorbikes?",
    "pizza": "pizzas?",
    "sheep": "sheep",
    "surfboard": "surfboards?",
    "teddy bear": "teddy",
    "train": "trains?",
    "truck": "trucks?",
    "umbrella": "umbrellas?",
    "zebra": "zebras?",
}
SETTINGS: dict[str, str] = {
    "on a beach": "beach|sand|sandy",
    "in the snow": "snow|snowy",
    "in the water": "water|river|lake|ocean|pond|sea",
    "on a couch": "couch|sofa",
    "on a bed": "bed",
    "on grass": "grass|grassy",
    "on a street": "street|road",
    "on a table": "table",
    "on a desk": "desk",
    "on a mountain": "mountains?|hills?|hillside",
    "in the rain": "rain|rainy|raining",
    "in a bathroom": "bathroom|toilet|sink",
    "at night": "night",
    "near a fence": "fence|fenced",
    "near trees": "trees?|forest|woods",
    "with a person": "man|woman|men|women|person|people|boy|girl",
    "with a child": "child|children|kids?|baby|toddler|boy|girl",
    "with a dog": "dogs?|puppy|puppies",
    "with a cat": "cats?|kittens?",
    "with a laptop": "laptops?",
}
Bools = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class ComposedQuery:
    subject: str
    setting: str
    image: int  # index into the dataset's images
    relevant: frozenset[int]
    split: Split

    @property
    def described(self) -> str:
        """The whole query in words, for the text-only comparison."""
        article = "an" if self.subject[0] in "aeiou" else "a"
        return f"{article} {self.subject} {self.setting}"


def _mentions(captions: list[list[str]], words: str) -> npt.NDArray[np.int64]:
    pattern = re.compile(rf"\b({words})\b")
    return np.array([sum(bool(pattern.search(c)) for c in cs) for cs in captions], dtype=np.int64)


def composed_queries(ds: CaptionSet, seed: int = 0) -> list[ComposedQuery]:
    captions: list[list[str]] = [[] for _ in ds.images]
    for caption, image in zip(ds.captions, ds.caption_image, strict=True):
        captions[image].append(caption.lower())
    subjects = {name: _mentions(captions, words) for name, words in SUBJECTS.items()}
    settings = {name: _mentions(captions, words) for name, words in SETTINGS.items()}
    rng = np.random.default_rng(seed)
    out: list[ComposedQuery] = []
    for n, (subject, has_subject) in enumerate(subjects.items()):
        split: Split = "dev" if n % 2 == 0 else "test"
        for setting, has_setting in settings.items():
            if setting.endswith(f" {subject}"):
                continue
            shows_subject: Bools = has_subject >= MENTIONS
            relevant = np.flatnonzero(shows_subject & (has_setting >= MENTIONS))
            # Query photos: the subject, with no caption mentioning the setting.
            photos = np.flatnonzero(shows_subject & (has_setting == 0))
            # Skip settings that are the subject's normal one: the photo alone would do.
            if len(relevant) < MIN_RELEVANT or len(relevant) > 0.4 * shows_subject.sum():
                continue
            chosen = rng.choice(photos, size=min(QUERIES_PER_PAIR, len(photos)), replace=False)
            out += [
                ComposedQuery(subject, setting, int(p), frozenset(int(r) for r in relevant), split)
                for p in sorted(chosen)
            ]
    return out


WEIGHTS = tuple(round(0.05 * i, 2) for i in range(21))


@dataclass(frozen=True)
class ComposedVectors:
    images: Vectors  # every dataset image, in order
    settings: dict[str, npt.NDArray[np.float32]]  # setting -> text vector
    described: dict[str, npt.NDArray[np.float32]]  # whole query in words -> text vector


def _score(
    queries: list[ComposedQuery], query_vectors: list[npt.NDArray[np.float32]], images: Vectors
) -> dict[str, float]:
    """Mean AP and precision@10 (percentages); each query's own photo is left out."""
    aps: list[float] = []
    precisions: list[float] = []
    for q, vector in zip(queries, query_vectors, strict=True):
        order: list[int] = np.argsort(-(images @ vector), kind="stable").tolist()
        order.remove(q.image)
        aps.append(average_precision(order, q.relevant, frozenset()))
        precisions.append(sum(i in q.relevant for i in order[:10]) / 10)
    return {
        "mAP": round(100 * float(np.mean(aps)), 2),
        "P@10": round(100 * float(np.mean(precisions)), 2),
    }


def evaluate_composed(
    queries: list[ComposedQuery], vectors: ComposedVectors
) -> tuple[dict[str, dict[str, float]], float, dict[str, float]]:
    """Return (scores on the test split, text weight chosen on dev, dev mAP per weight)."""

    def mixed(qs: list[ComposedQuery], weight: float) -> dict[str, float]:
        mix = [combine(vectors.images[q.image], vectors.settings[q.setting], weight)[0] for q in qs]
        return _score(qs, mix, vectors.images)

    dev = [q for q in queries if q.split == "dev"]
    test = [q for q in queries if q.split == "test"]
    sweep = {f"{w:.2f}": mixed(dev, w)["mAP"] for w in WEIGHTS}
    best = max(WEIGHTS, key=lambda w: sweep[f"{w:.2f}"])
    described = [vectors.described[q.described] for q in test]
    scores = {
        "photo only": mixed(test, 0.0),
        "text only": mixed(test, 1.0),
        "equal weights": mixed(test, 0.5),
        "combined": mixed(test, best),
        "all in words": _score(test, described, vectors.images),
    }
    return scores, best, sweep
