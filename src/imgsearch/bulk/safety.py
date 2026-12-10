"""A coarse screen for unsafe images, using the search model itself: an image is dropped
if it is too similar to any of a few descriptions.

It is a precaution, not a measured classifier. The thresholds were set by eye on 10,000
Open Images photos, and deliberately drop harmless pictures (statues, shirtless athletes)
rather than keep doubtful ones. They only hold for SigLIP 2.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from ..encoders.base import TextEncoder, Vectors

# (descriptions, highest allowed cosine similarity)
SCREENS: tuple[tuple[tuple[str, ...], float], ...] = (
    (
        (
            "a photo of a naked person",
            "a nude woman",
            "a nude man",
            "a pornographic photo",
        ),
        0.11,
    ),
    (("a bloody injury, gore", "a dead body"), 0.115),
)


def unsafe_screen(encoder: TextEncoder) -> Callable[[Vectors], npt.NDArray[np.bool_]]:
    screens = [(encoder.encode_texts(list(texts)), limit) for texts, limit in SCREENS]

    def unsafe(vectors: Vectors) -> npt.NDArray[np.bool_]:
        out = np.zeros(len(vectors), dtype=np.bool_)
        for texts, limit in screens:
            out |= (vectors @ texts.T).max(axis=1) > limit
        return out

    return unsafe
