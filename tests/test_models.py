"""Checks against the real models. Slow (model download on first run); excluded by
default. Run with: uv run pytest -m models"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from .conftest import solid, split

if TYPE_CHECKING:
    from imgsearch.encoders.clip import ClipEncoder
    from imgsearch.encoders.resnet import ResNet50Encoder

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def clip() -> ClipEncoder:
    from imgsearch.encoders.clip import ClipEncoder

    return ClipEncoder()


@pytest.fixture(scope="module")
def resnet() -> ResNet50Encoder:
    from imgsearch.encoders.resnet import ResNet50Encoder

    return ResNet50Encoder()


def test_clip_shapes_and_normalisation(clip: ClipEncoder) -> None:
    images = clip.encode_images([solid("red"), solid("blue")])
    texts = clip.encode_texts(["a red square", "a blue square"])
    assert images.shape == (2, 512) == texts.shape
    assert images.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(images, axis=1), 1.0, atol=1e-5)


def test_clip_matches_colour_words(clip: ClipEncoder) -> None:
    images = clip.encode_images([solid("red"), solid("blue"), solid("green")])
    texts = clip.encode_texts(["a plain red image", "a plain blue image", "a plain green image"])
    sims = texts @ images.T
    assert sims.argmax(axis=1).tolist() == [0, 1, 2]


def test_clip_is_deterministic_and_batch_independent(clip: ClipEncoder) -> None:
    one = clip.encode_images([split("red", "blue")])
    batch = clip.encode_images([solid("green"), split("red", "blue")])
    np.testing.assert_allclose(one[0], batch[1], atol=1e-4)


def test_resnet_shapes_and_self_similarity(resnet: ResNet50Encoder) -> None:
    vecs = resnet.encode_images([split("red", "blue"), split("red", "blue"), solid("green")])
    assert vecs.shape == (3, 2048)
    np.testing.assert_allclose(vecs[0] @ vecs[1], 1.0, atol=1e-5)
    assert vecs[0] @ vecs[2] < 0.99
