"""Safe image decoding for untrusted uploads and corpus files.

Every image that enters the system goes through `load_image`, which enforces a byte
limit, a pixel limit (decompression bombs), and a format allowlist, and returns an RGB
image with EXIF orientation applied. Nothing is written to disk.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

# MPO is a JPEG followed by extra pictures (depth maps, 3D pairs); some cameras and phones
# save it as .jpg. Only the first picture is decoded.
ALLOWED_FORMATS = frozenset({"JPEG", "MPO", "PNG", "WEBP"})
DEFAULT_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_PIXELS = 40_000_000


class ImageError(ValueError):
    """The bytes are not an acceptable image. `code` is a stable machine-readable reason."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ImageLimits:
    max_bytes: int = DEFAULT_MAX_BYTES
    max_pixels: int = DEFAULT_MAX_PIXELS


def load_image(data: bytes, limits: ImageLimits | None = None) -> Image.Image:
    """Decode `data` into an RGB image, rejecting anything outside `limits`."""
    limits = limits or ImageLimits()
    if len(data) > limits.max_bytes:
        raise ImageError("too_large", f"image is larger than {limits.max_bytes} bytes")
    if not data:
        raise ImageError("empty", "image is empty")

    try:
        # Opening only reads the header, so the size check happens before any decoding.
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            probe = Image.open(io.BytesIO(data))
            if probe.format not in ALLOWED_FORMATS:
                raise ImageError("unsupported_format", f"format {probe.format} is not allowed")
            width, height = probe.size
            if width * height > limits.max_pixels:
                raise ImageError(
                    "too_many_pixels",
                    f"image has {width * height} pixels (max {limits.max_pixels})",
                )
            probe.load()
    except ImageError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageError("too_many_pixels", "image exceeds the pixel limit") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageError("invalid_image", "could not decode image") from exc

    oriented = ImageOps.exif_transpose(probe)
    return oriented.convert("RGB")


def make_thumbnail(image: Image.Image, size: int = 256) -> bytes:
    """Return a WebP thumbnail whose longer side is at most `size` pixels."""
    thumb = image.copy()
    thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    thumb.save(out, format="WEBP", quality=80, method=4)
    return out.getvalue()
