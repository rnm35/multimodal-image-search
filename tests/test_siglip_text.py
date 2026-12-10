from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from imgsearch.encoders.siglip_onnx import Siglip2OnnxEncoder, preprocess
from imgsearch.encoders.siglip_text import canonicalise


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("A Dog, running!", "a dog running"),
        ("snake_case\n\ttabs", "snake case tabs"),
        ("salt &amp;amp; pepper", "salt pepper"),
        ("", ""),
    ],
)
def test_text_is_canonicalised(raw: str, clean: str) -> None:
    assert canonicalise(raw) == clean


def test_canonicalise_matches_open_clip() -> None:
    from open_clip.tokenizer import get_clean_fn

    reference: Any = get_clean_fn(  # pyright: ignore[reportUnknownVariableType]
        "canonicalize"
    )
    for text in ["Café &amp; bar's _x_!", "“quotes” — dash", "日本語 テスト", "Ã©té", " a  b "]:
        assert canonicalise(text) == reference(text)


def test_preprocess_squashes_to_the_model_size_and_range() -> None:
    pixels = preprocess(Image.new("RGB", (640, 100), (255, 0, 0)))
    assert pixels.shape == (3, 224, 224)
    assert pixels.dtype == "float32"
    assert (pixels.min(), pixels.max()) == (-1.0, 1.0)


def test_missing_export_is_explained(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="export-onnx"):
        Siglip2OnnxEncoder(tmp_path)
