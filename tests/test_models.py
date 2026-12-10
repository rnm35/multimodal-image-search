"""Checks against the real models. Slow (model download on first run); excluded by
default. Run with: uv run pytest -m models"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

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


def test_resnet_raw_variant_is_the_unnormalised_direction(resnet: ResNet50Encoder) -> None:
    from imgsearch.encoders.resnet import ResNet50Encoder

    raw_encoder = ResNet50Encoder(normalise=False)
    assert raw_encoder.name == "resnet50-raw"
    images = [split("red", "blue"), solid("green")]
    raw = raw_encoder.encode_images(images)
    norms = np.linalg.norm(raw, axis=1)
    assert (norms > 1.5).all()  # pooled ReLU features are far from unit length
    np.testing.assert_allclose(raw / norms[:, None], resnet.encode_images(images), atol=1e-5)


def test_clip_activation_variant_changes_embeddings(clip: ClipEncoder) -> None:
    from imgsearch.encoders.clip import ClipEncoder

    wrong = ClipEncoder(quick_gelu=False)
    assert (clip.name, wrong.name) == ("clip-vit-b-32-openai", "clip-vit-b-32-openai-gelu")
    a = clip.encode_texts(["a photo of a dog"])
    b = wrong.encode_texts(["a photo of a dog"])
    assert float(a[0] @ b[0]) < 0.999


def test_clip_text_batching_matches_one_pass(clip: ClipEncoder) -> None:
    texts = [f"a photo of {n} dogs" for n in range(7)]
    one_pass = clip.encode_texts(texts)
    clip._batch_size, saved = 3, clip._batch_size  # pyright: ignore[reportPrivateUsage]
    try:
        batched = clip.encode_texts(texts)
    finally:
        clip._batch_size = saved  # pyright: ignore[reportPrivateUsage]
    np.testing.assert_allclose(batched, one_pass, atol=1e-5)


def test_msc_prepare_shrinks_without_smoothing() -> None:
    from imgsearch.encoders.resnet import msc_prepare

    # 1-pixel stripes: a smoothing resize gives flat grey, the MSc one picks stripes up.
    stripes = Image.fromarray(np.tile(np.array([0, 255, 0], np.uint8), (900, 300)))
    out = np.asarray(msc_prepare(stripes).convert("L"), dtype=np.float32)
    smooth = np.asarray(stripes.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
    assert out.shape == (224, 224)
    assert out.std() > 2 * smooth.std()
