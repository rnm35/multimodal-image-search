"""Settings, read from environment variables prefixed `IMGSEARCH_` (validated at startup)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .encoders.base import ImageEncoder, TextEncoder


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IMGSEARCH_", frozen=True)

    data_dir: Path = Path("data")
    models_dir: Path = Path("data/models")
    image_encoder: str = "siglip2-vit-b-16-vocab8"
    text_encoder: str = "siglip2-vit-b-16-vocab8"
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_image_pixels: int = Field(default=40_000_000, gt=0)
    cors_origins: list[str] = Field(default_factory=list[str])
    device: str = "cpu"
    # Seconds between checks for newly published index versions; 0 = never (the corpus is
    # baked into the deployed image, so it only changes with a new deployment).
    index_poll_seconds: float = Field(default=0, ge=0)
    # Where clients fetch thumbnails: this service's /thumbs route by default, or a CDN
    # (CloudFront in front of S3) when the API host should not serve files.
    thumbnail_base_url: str = "/thumbs"
    # The built web app (web/, `npm run build`): served at / when it has an index.html,
    # else the plain fallback page in apps/api/static is.
    web_dir: Path = Path("apps/api/web")
    # "shard": serve one part of a split index to a router (see imgsearch.shards) instead
    # of the public API. "caption": serve BLIP captions to the API (see imgsearch.caption).
    role: Literal["api", "shard", "caption"] = "api"
    # Search an index split across these shards (`lambda:<function>` or an http(s) URL),
    # in the order of shards.json, instead of loading it here.
    shards: list[str] = Field(default_factory=list[str])
    # A cold shard may need most of a minute to load its index before it can answer.
    shard_timeout_seconds: float = Field(default=110, gt=0)
    # Where captions come from: "" (none: the endpoint answers 503), "local" (load BLIP in
    # this process, for development), or a caption service (`lambda:<function>` or a URL).
    caption: str = ""
    # A cold caption function needs about 40 s to load BLIP before it can answer.
    caption_timeout_seconds: float = Field(default=110, gt=0)
    # Query understanding (imgsearch.understand): the Claude model that rewrites queries when
    # a text search asks for it, or "" for off. Needs an API key (see anthropic_key_parameter).
    understand_model: str = ""
    # Past this, the search goes ahead with the query as typed.
    understand_timeout_seconds: float = Field(default=10, gt=0)
    # Spending cap per UTC day (imgsearch.budget); past it, queries are searched as typed.
    understand_daily_limit_usd: float = Field(default=1.0, ge=0)
    # DynamoDB table that counts the day's spending across instances; "" counts in memory,
    # per process (enough for one local server, not for Lambda).
    understand_budget_table: str = ""
    # The conversational search agent (imgsearch.agent): the Claude model behind
    # POST /api/v1/agent, or "" for off. Shares the key and the daily spend cap above.
    agent_model: str = ""
    # Per model call; a turn may make several.
    agent_timeout_seconds: float = Field(default=20, gt=0)
    # Questions about the collection (imgsearch.rag): the Claude model behind
    # GET /api/v1/ask, or "" for off. Shares the key and the daily spend cap above.
    ask_model: str = ""
    ask_timeout_seconds: float = Field(default=30, gt=0)
    # SSM parameter (SecureString) holding the Anthropic API key; "" reads ANTHROPIC_API_KEY
    # from the environment instead. The key never appears in the image or Terraform state.
    anthropic_key_parameter: str = ""
    # A shared secret the edge (the Cloudflare Worker) sends in the x-origin-auth header.
    # When set, the API refuses any other request with 403, so the public Function URL
    # cannot be used to skip the edge's cache. "" turns the check off (local runs, tests).
    # origin_secret_parameter names an SSM SecureString holding it; origin_secret takes
    # the value itself (for local trials).
    origin_secret: str = ""
    origin_secret_parameter: str = ""


def _make(name: str, settings: Settings) -> ImageEncoder:
    # Imports are local so that serving with ONNX never imports (or needs) PyTorch.
    device = settings.device
    if name in {"siglip2-vit-b-16-onnx", "siglip2-vit-b-16-vocab8"}:
        from .encoders.siglip_onnx import Siglip2OnnxEncoder

        return Siglip2OnnxEncoder(settings.models_dir / name.removesuffix("-onnx"), name=name)
    if name == "siglip2-vit-b-16":
        from .encoders.siglip import Siglip2Encoder

        return Siglip2Encoder(device=device)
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
    image = _make(settings.image_encoder, settings)
    text = (
        image
        if settings.text_encoder == settings.image_encoder
        else _make(settings.text_encoder, settings)
    )
    if not isinstance(text, TextEncoder):
        raise ValueError(f"encoder {settings.text_encoder!r} cannot encode text")
    return image, text
