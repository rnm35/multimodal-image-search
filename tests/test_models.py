"""Checks against the real models. Slow (model download on first run); excluded by
default. Run with: uv run pytest -m models"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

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


@pytest.mark.parametrize("name", ["clip-vit-b-16-openai", "siglip2-vit-b-16"])
def test_text_image_candidates_match_colours(name: str) -> None:
    from imgsearch.encoders.base import TextEncoder
    from imgsearch.eval.runner import make_encoder

    encoder = make_encoder(name)
    assert isinstance(encoder, TextEncoder)
    assert encoder.name == name
    images = encoder.encode_images([solid("red"), solid("blue"), solid("green")])
    texts = encoder.encode_texts(["a red image", "a blue image", "a green image"])
    assert images.shape == texts.shape == (3, encoder.dim)
    np.testing.assert_allclose(np.linalg.norm(images, axis=1), 1.0, atol=1e-5)
    assert (texts @ images.T).argmax(axis=1).tolist() == [0, 1, 2]


def test_siglip_tokens_are_canonical_and_padded() -> None:
    from imgsearch.encoders.siglip import SiglipTokenizer

    tokens = np.asarray(SiglipTokenizer()(["A Dog, running!", "a dog running", "word " * 200]))
    assert tokens.shape == (3, 64)
    assert tokens[0].tolist() == tokens[1].tolist()
    assert tokens[0][3:].tolist() == [1] + [0] * 60  # <eos>, then <pad>
    assert tokens[2][-1] == 1


def test_dinov2_shapes_and_self_similarity() -> None:
    from imgsearch.encoders.dinov2 import DinoV2Encoder

    vecs = DinoV2Encoder().encode_images(
        [split("red", "blue"), split("red", "blue"), solid("green")]
    )
    assert vecs.shape == (3, 768)
    np.testing.assert_allclose(vecs[0] @ vecs[1], 1.0, atol=1e-5)
    assert vecs[0] @ vecs[2] < 0.99


def test_onnx_preprocessing_matches_open_clip() -> None:
    import open_clip

    from imgsearch.encoders.siglip_onnx import preprocess

    reference: Any = open_clip.image_transform(
        (224, 224),
        is_train=False,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        interpolation="bicubic",
        resize_mode="squash",
    )
    noise = np.random.default_rng(0).integers(0, 255, (150, 400, 3), dtype=np.uint8)
    for image in (Image.fromarray(noise), Image.fromarray(noise).resize((224, 224))):
        np.testing.assert_allclose(preprocess(image), np.asarray(reference(image)), atol=1e-5)


def test_onnx_export_matches_pytorch(tmp_path: Path) -> None:
    from imgsearch.encoders.siglip import Siglip2Encoder
    from imgsearch.encoders.siglip_onnx import Siglip2OnnxEncoder
    from imgsearch.export import export_siglip2, shrink_vocabulary

    full, small = tmp_path / "full", tmp_path / "small"
    export_siglip2(full)
    shrink_vocabulary(full, small)
    noise = np.random.default_rng(0).integers(0, 255, (90, 160, 3), dtype=np.uint8)
    images = [solid("red"), split("red", "blue"), Image.fromarray(noise)]
    texts = ["a red image", "two dogs playing on a beach", "x"]

    torch_encoder = Siglip2Encoder()
    for folder, text_floor in ((full, 0.9999), (small, 0.98)):
        onnx = Siglip2OnnxEncoder(folder)
        assert onnx.loaded == ["text"]  # the image graph loads on first use
        image_cos = (torch_encoder.encode_images(images) * onnx.encode_images(images)).sum(axis=1)
        text_cos = (torch_encoder.encode_texts(texts) * onnx.encode_texts(texts)).sum(axis=1)
        assert image_cos.min() > 0.9999
        assert text_cos.min() > text_floor
        assert onnx.loaded == ["image", "text"]
        del onnx  # release the memory-mapped weights so Windows can delete tmp_path
    background = Siglip2OnnxEncoder(small)
    background.load_rest_in_background().join(60)
    assert background.loaded == ["image", "text"]
    # CI's quality gate runs on stored caption vectors from the served (8-bit vocabulary)
    # model; this export must still produce them, or the gate is testing a stale model.
    fixture_texts, fixture_vectors = _gate_texts()
    gate_cos = (background.encode_texts(fixture_texts) * fixture_vectors).sum(axis=1)
    assert gate_cos.min() > 0.99
    del background


def _gate_texts() -> tuple[list[str], np.ndarray]:
    import json

    from imgsearch.eval import gate

    texts = json.loads(gate.FIXTURE.with_suffix(".json").read_text(encoding="utf-8"))["texts"]
    _, captions = gate.load()
    return texts, captions[: len(texts)]


def test_blip_onnx_captions_match_pytorch(tmp_path: Path) -> None:
    import torch

    from imgsearch.caption import Captioner, preprocess
    from imgsearch.export import export_blip, load_blip

    export_blip(tmp_path / "blip")
    model = load_blip()
    onnx = Captioner(tmp_path / "blip")
    noise = np.random.default_rng(0).integers(0, 255, (120, 200, 3), dtype=np.uint8)
    for image in (solid("red", (300, 200)), split("green", "blue"), Image.fromarray(noise)):
        for beams in (1, 5):
            with torch.inference_mode():
                expected = model.generate(
                    pixel_values=torch.from_numpy(preprocess(image)),  # pyright: ignore[reportUnknownMemberType]
                    max_new_tokens=30,
                    num_beams=beams,
                    early_stopping=beams > 1,
                )[0].tolist()
            assert onnx.caption(image, beams=beams).tokens == expected
    del onnx  # release the memory-mapped weights so Windows can delete tmp_path
