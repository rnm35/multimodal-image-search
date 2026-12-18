"""Shared fixtures. Tests use small deterministic fake encoders, so the suite runs in
seconds without downloading models; `tests/test_models.py` covers the real ones."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from hypothesis import settings
from PIL import Image

from imgsearch.corpus import CorpusPaths, ingest_folder
from imgsearch.encoders.base import Vectors, l2_normalise
from imgsearch.search import SearchService

# Generated-input tests (tests/test_properties.py): no per-example deadline, since
# coverage and slow CI machines make timings meaningless; failures print a replay blob.
settings.register_profile("default", deadline=None, print_blob=True)
settings.load_profile("default")

COLOURS: dict[str, tuple[int, int, int]] = {
    "red": (220, 30, 30),
    "green": (30, 170, 60),
    "blue": (30, 60, 220),
    "yellow": (240, 220, 40),
    "white": (250, 250, 250),
    "black": (10, 10, 10),
}


def _pixels_vector(image: Image.Image) -> np.ndarray:
    small = image.convert("RGB").resize((8, 8), Image.Resampling.BILINEAR)
    # Centre the values so different solid colours point in different directions.
    return np.asarray(small, dtype=np.float32).reshape(-1) / 255.0 - 0.5


class FakeImageEncoder:
    """Embeds an image as its 8x8 thumbnail: identical images get identical vectors."""

    dim = 192

    def __init__(self, name: str = "fake-image") -> None:
        self.name = name
        self.image_calls = 0
        self.images_encoded = 0
        self.fail_after: int | None = None

    def encode_images(self, images: list[Image.Image]) -> Vectors:
        self.image_calls += 1
        if self.fail_after is not None and self.images_encoded + len(images) > self.fail_after:
            raise RuntimeError("simulated crash")
        self.images_encoded += len(images)
        return l2_normalise(np.stack([_pixels_vector(img) for img in images]))


class FakeTextEncoder(FakeImageEncoder):
    """Shares the image space: a colour word maps to the vector of a solid image of that
    colour; any other text maps to a fixed pseudo-random vector."""

    def __init__(self, name: str = "fake-text") -> None:
        super().__init__(name)
        self.text_calls = 0

    def encode_texts(self, texts: list[str]) -> Vectors:
        self.text_calls += 1
        rows: list[np.ndarray] = []
        for text in texts:
            word = next((w for w in text.lower().split() if w in COLOURS), None)
            if word:
                rows.append(_pixels_vector(Image.new("RGB", (8, 8), COLOURS[word])))
            else:
                seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
                rows.append(
                    np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
                )
        return l2_normalise(np.stack(rows))


def image_bytes(image: Image.Image, fmt: str = "JPEG") -> bytes:
    out = io.BytesIO()
    image.save(out, format=fmt, quality=95) if fmt == "JPEG" else image.save(out, format=fmt)
    return out.getvalue()


def solid(colour: str, size: tuple[int, int] = (64, 48)) -> Image.Image:
    return Image.new("RGB", size, COLOURS[colour])


def split(left: str, right: str, size: tuple[int, int] = (64, 64)) -> Image.Image:
    img = Image.new("RGB", size, COLOURS[left])
    img.paste(Image.new("RGB", (size[0] // 2, size[1]), COLOURS[right]), (size[0] // 2, 0))
    return img


@dataclass
class Corpus:
    folder: Path
    paths: CorpusPaths
    image_encoder: FakeImageEncoder
    text_encoder: FakeTextEncoder

    def service(self) -> SearchService:
        return SearchService(self.paths, self.image_encoder, self.text_encoder)


def write_default_images(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in COLOURS:
        (folder / f"{name}.jpg").write_bytes(image_bytes(solid(name)))
    (folder / "red_blue.png").write_bytes(image_bytes(split("red", "blue"), "PNG"))
    (folder / "green_yellow.png").write_bytes(image_bytes(split("green", "yellow"), "PNG"))
    # The MSc collision: these two names both sorted as "139".
    (folder / "139.jpg").write_bytes(image_bytes(split("black", "white")))
    (folder / "000000000139.jpg").write_bytes(image_bytes(split("yellow", "blue")))


@pytest.fixture
def make_corpus(tmp_path: Path) -> Callable[..., Corpus]:
    def factory(captions: dict[str, str] | None = None) -> Corpus:
        folder = tmp_path / "images"
        write_default_images(folder)
        corpus = Corpus(
            folder, CorpusPaths(tmp_path / "data"), FakeImageEncoder(), FakeTextEncoder()
        )
        ingest_folder(
            folder, corpus.paths, [corpus.image_encoder, corpus.text_encoder], captions=captions
        )
        return corpus

    return factory


@pytest.fixture
def corpus(make_corpus: Callable[..., Corpus]) -> Corpus:
    return make_corpus({"red.jpg": "a red square", "139.jpg": "black and white halves"})
