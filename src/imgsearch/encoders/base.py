"""Encoder interfaces. Every encoder returns float32, L2-normalised rows, so inner
product equals cosine similarity everywhere in the system."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
from PIL import Image

Vectors = npt.NDArray[np.float32]


@runtime_checkable
class ImageEncoder(Protocol):
    @property
    def name(self) -> str:
        """Stable identifier, used as the index directory name."""
        ...

    @property
    def dim(self) -> int: ...

    def encode_images(self, images: list[Image.Image]) -> Vectors:
        """Return an array of shape (len(images), dim), L2-normalised."""
        ...


@runtime_checkable
class TextEncoder(ImageEncoder, Protocol):
    """A joint text-image encoder: encodes images (for its own index) and text queries
    into the same space."""

    def encode_texts(self, texts: list[str]) -> Vectors:
        """Return an array of shape (len(texts), dim), L2-normalised, in the same space
        as the paired image encoder."""
        ...


def l2_normalise(vectors: npt.NDArray[np.floating]) -> Vectors:
    out = np.asarray(vectors, dtype=np.float32)
    if out.ndim == 1:
        out = out[None, :]
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.ascontiguousarray(out / norms, dtype=np.float32)
