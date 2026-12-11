"""Colour lookups that stay fast at millions of images: for each colour, a bitmap of the
images that contain enough of it (one bit per id) and its best images in order.

Derived from the metadata store and saved next to it, so starting up does not have to
read every row. It is rebuilt in memory if the file is missing or out of date.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .colours import COLOUR_NAMES
from .index import IdFilter
from .metadata import MetadataStore

log = logging.getLogger(__name__)

MIN_FRACTION = 0.15  # an image counts as "red" if at least this share of it is red
TOP_IMAGES = 100


@dataclass(frozen=True)
class ColourIndex:
    bitmaps: npt.NDArray[np.uint8]  # (colours, bytes): bit `id % 8` of byte `id // 8`
    top: npt.NDArray[np.int64]  # (colours, TOP_IMAGES): ids, most dominant first; -1 = none
    fingerprint: npt.NDArray[np.float64]  # what it was built from, see `_fingerprint`

    @classmethod
    def build(cls, store: MetadataStore) -> ColourIndex:
        fingerprint = _fingerprint(store)
        size = int(fingerprint[1]) + 1
        return cls(*_summarise(store.iter_colours(), size), fingerprint)

    def allowed(self, colour: str) -> IdFilter:
        return IdFilter(self.bitmaps[COLOUR_NAMES.index(colour)])

    def best(self, colour: str, k: int) -> list[int]:
        """Ids of the images where `colour` is most dominant, at most TOP_IMAGES of them."""
        return [int(i) for i in self.top[COLOUR_NAMES.index(colour)][:k] if i >= 0]

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, bitmaps=self.bitmaps, top=self.top, fingerprint=self.fingerprint)
        tmp.replace(path)

    @classmethod
    def load_or_build(cls, path: Path, store: MetadataStore) -> ColourIndex:
        if path.is_file():
            with np.load(path, allow_pickle=False) as f:
                loaded = cls(f["bitmaps"], f["top"], f["fingerprint"])
            if np.array_equal(loaded.fingerprint, _fingerprint(store)):
                return loaded
        log.warning("%s is missing or out of date; rebuilding it in memory", path)
        return cls.build(store)


def _fingerprint(store: MetadataStore) -> npt.NDArray[np.float64]:
    """Rows are only ever appended, so their count and highest id identify the contents."""
    count, max_id = store.extent()
    return np.array([count, max_id, MIN_FRACTION, TOP_IMAGES, len(COLOUR_NAMES)], dtype=np.float64)


def _summarise(
    rows: Iterable[tuple[int, dict[str, float]]], size: int
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.int64]]:
    column = {name: i for i, name in enumerate(COLOUR_NAMES)}
    fractions = np.zeros((len(COLOUR_NAMES), size), dtype=np.float32)
    for id_, colours in rows:
        for name, fraction in colours.items():
            fractions[column[name], id_] = fraction
    # Compare in float32 on both sides, so that exactly MIN_FRACTION is included.
    has_colour = fractions >= np.float32(MIN_FRACTION)
    top = np.full((len(COLOUR_NAMES), TOP_IMAGES), -1, dtype=np.int64)
    for i in range(len(COLOUR_NAMES)):
        ids = np.flatnonzero(has_colour[i])
        best = ids[np.argsort(-fractions[i, ids], kind="stable")][:TOP_IMAGES]
        top[i, : len(best)] = best
    return np.packbits(has_colour, axis=1, bitorder="little"), top
