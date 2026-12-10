from __future__ import annotations

import io

import pytest
from PIL import Image

from imgsearch.images import ImageError, ImageLimits, load_image, make_thumbnail

from .conftest import image_bytes, solid


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_allowed_formats_decode_to_rgb(fmt: str) -> None:
    img = load_image(image_bytes(solid("red").convert("RGBA" if fmt == "PNG" else "RGB"), fmt))
    assert img.mode == "RGB"
    assert img.size == (64, 48)


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "TIFF"])
def test_other_formats_are_rejected(fmt: str) -> None:
    # The MSc corpus contains a GIF and a BMP saved with a .jpg name; names are not trusted.
    with pytest.raises(ImageError) as exc:
        load_image(image_bytes(solid("red"), fmt))
    assert exc.value.code == "unsupported_format"


def test_garbage_and_empty_input() -> None:
    with pytest.raises(ImageError) as exc:
        load_image(b"definitely not an image")
    assert exc.value.code == "invalid_image"
    with pytest.raises(ImageError) as exc:
        load_image(b"")
    assert exc.value.code == "empty"


def test_truncated_image_is_rejected() -> None:
    data = image_bytes(solid("red", (400, 400)))
    with pytest.raises(ImageError) as exc:
        load_image(data[: len(data) // 3])
    assert exc.value.code == "invalid_image"


def test_byte_limit() -> None:
    data = image_bytes(solid("red"))
    with pytest.raises(ImageError) as exc:
        load_image(data, ImageLimits(max_bytes=len(data) - 1))
    assert exc.value.code == "too_large"
    assert load_image(data, ImageLimits(max_bytes=len(data))).size == (64, 48)


def test_pixel_limit_is_checked_before_decoding() -> None:
    # A PNG of a 4000x4000 single-colour image is tiny on disk but 16M pixels in memory.
    data = image_bytes(Image.new("L", (4000, 4000)), "PNG")
    assert len(data) < 100_000
    with pytest.raises(ImageError) as exc:
        load_image(data, ImageLimits(max_pixels=1_000_000))
    assert exc.value.code == "too_many_pixels"


def test_exif_orientation_is_applied() -> None:
    img = solid("red", (80, 40))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees when displayed
    out = io.BytesIO()
    img.save(out, format="JPEG", exif=exif)
    assert load_image(out.getvalue()).size == (40, 80)


def test_thumbnail_is_webp_and_bounded() -> None:
    thumb = Image.open(io.BytesIO(make_thumbnail(solid("blue", (1000, 500)))))
    assert thumb.format == "WEBP"
    assert thumb.size == (256, 128)


def test_multi_picture_jpegs_are_accepted() -> None:
    """Some cameras and phones save MPO (a JPEG plus extra pictures) as .jpg."""
    out = io.BytesIO()
    solid("red").save(out, "MPO", save_all=True, append_images=[solid("blue")])
    assert Image.open(io.BytesIO(out.getvalue())).format == "MPO"
    image = load_image(out.getvalue())
    assert image.mode == "RGB"
    red = image.getpixel((5, 5))
    assert isinstance(red, tuple)
    assert red[0] > 150 > red[2]
