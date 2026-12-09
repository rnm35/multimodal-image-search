"""Settings, read from environment variables prefixed `IMGSEARCH_` (validated at startup)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .encoders.base import ImageEncoder, TextEncoder


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IMGSEARCH_", frozen=True)

    data_dir: Path = Path("data")
    image_encoder: str = "resnet50"
    text_encoder: str = "clip-vit-b-32-openai"
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_image_pixels: int = Field(default=40_000_000, gt=0)
    cors_origins: list[str] = Field(default_factory=list[str])
    device: str = "cpu"


def _make(name: str, device: str) -> ImageEncoder:
    # Imports are local so that tests and tools that never load a model stay fast.
    if name == "resnet50":
        from .encoders.resnet import ResNet50Encoder

        return ResNet50Encoder(device=device)
    if name == "clip-vit-b-32-openai":
        from .encoders.clip import ClipEncoder

        return ClipEncoder("ViT-B-32", "openai", device=device)
    raise ValueError(f"unknown encoder {name!r}")


def make_encoders(settings: Settings) -> tuple[ImageEncoder, TextEncoder]:
    """Build the image-search encoder and the text-search encoder. When both names are the
    same model, one instance serves both roles. The text encoder also encodes images (its
    index holds image vectors in the shared text-image space)."""
    image = _make(settings.image_encoder, settings.device)
    text = (
        image
        if settings.text_encoder == settings.image_encoder
        else _make(settings.text_encoder, settings.device)
    )
    if not isinstance(text, TextEncoder):
        raise ValueError(f"encoder {settings.text_encoder!r} cannot encode text")
    return image, text
