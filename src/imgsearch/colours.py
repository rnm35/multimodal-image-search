"""Dominant-colour extraction (k-means) and colour naming, used for the colour filter.

Colours are computed once at ingest, while the pixels are available, and stored as
`{name: fraction}`; queries never touch pixels.
"""

from __future__ import annotations

import colorsys
from typing import Final

import numpy as np
import numpy.typing as npt
from PIL import Image

COLOUR_NAMES: Final = (
    "red",
    "orange",
    "yellow",
    "green",
    "cyan",
    "blue",
    "purple",
    "pink",
    "brown",
    "black",
    "grey",
    "white",
)

FloatArray = npt.NDArray[np.float64]


def name_colour(rgb: tuple[float, float, float]) -> str:
    """Name an RGB colour (components 0-255) with one of `COLOUR_NAMES`."""
    r, g, b = (c / 255.0 for c in rgb)
    hue, sat, val = colorsys.rgb_to_hsv(r, g, b)
    if val < 0.18:
        return "black"
    if sat < 0.18:
        if val > 0.85:
            return "white"
        return "grey"
    deg = hue * 360.0
    if deg < 15 or deg >= 345:
        name = "red"
    elif deg < 40:
        name = "orange"
    elif deg < 68:
        name = "yellow"
    elif deg < 160:
        name = "green"
    elif deg < 195:
        name = "cyan"
    elif deg < 255:
        name = "blue"
    elif deg < 290:
        name = "purple"
    else:
        name = "pink"
    # Dark, muted oranges/reds/yellows read as brown.
    if name in {"orange", "red", "yellow"} and val < 0.6 and sat > 0.25:
        return "brown"
    if name == "red" and sat < 0.5 and val > 0.75:
        return "pink"
    return name


def _sq_dist(pixels: FloatArray, centre: FloatArray) -> FloatArray:
    return ((pixels - centre) ** 2).sum(axis=1)


def _kmeans(
    pixels: FloatArray, k: int, iterations: int, seed: int
) -> tuple[FloatArray, npt.NDArray[np.int64]]:
    """Plain k-means with k-means++ initialisation; deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    n = pixels.shape[0]
    k = min(k, n)
    centres = np.empty((k, pixels.shape[1]), dtype=np.float64)
    centres[0] = pixels[rng.integers(n)]
    closest = _sq_dist(pixels, centres[0])
    for i in range(1, k):
        total = float(closest.sum())
        if total == 0:
            centres[i:] = centres[0]
            break
        centres[i] = pixels[rng.choice(n, p=closest / total)]
        closest = np.minimum(closest, _sq_dist(pixels, centres[i]))

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iterations):
        distances = ((pixels[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        new_labels = distances.argmin(axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for c in range(k):
            members = pixels[labels == c]
            if len(members):
                centres[c] = members.mean(axis=0)
    return centres, labels


def dominant_colours(
    image: Image.Image, k: int = 5, sample_size: int = 64, seed: int = 0
) -> dict[str, float]:
    """Return `{colour name: fraction of pixels}` for the image, largest first.

    The image is downsampled to `sample_size` px on its longer side, clustered with
    k-means, and clusters with the same name are merged.
    """
    small = image.convert("RGB").copy()
    small.thumbnail((sample_size, sample_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(small, dtype=np.float64).reshape(-1, 3)
    centres, labels = _kmeans(pixels, k=k, iterations=20, seed=seed)
    counts = np.bincount(labels, minlength=len(centres))
    shares: dict[str, float] = {}
    for centre, count in zip(centres, counts, strict=True):
        if count == 0:
            continue
        rgb = (float(centre[0]), float(centre[1]), float(centre[2]))
        name = name_colour(rgb)
        shares[name] = shares.get(name, 0.0) + float(count) / len(labels)
    return dict(sorted(((n, round(f, 4)) for n, f in shares.items()), key=lambda kv: -kv[1]))
