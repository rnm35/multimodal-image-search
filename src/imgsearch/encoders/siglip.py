"""SigLIP 2 ViT-B/16 image and text encoder (open_clip)."""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from .clip import ClipEncoder
from .siglip_text import WEIGHTS, SiglipTokenizer


class Siglip2Encoder(ClipEncoder):
    _model_options: ClassVar[dict[str, Any]] = {
        "image_mean": (0.5, 0.5, 0.5),
        "image_std": (0.5, 0.5, 0.5),
        "image_interpolation": "bicubic",
        "image_resize_mode": "squash",
    }

    def __init__(self, device: str = "cpu", batch_size: int = 32) -> None:
        super().__init__(
            "ViT-B-16-SigLIP2", "webli", device=device, batch_size=batch_size, weights=WEIGHTS
        )
        self.name = "siglip2-vit-b-16"

    @property
    def torch_model(self) -> Any:
        """The underlying model, for export."""
        return self._model

    def _make_tokenizer(self, model_name: str) -> Any:
        tokenizer = SiglipTokenizer()
        return lambda texts: torch.from_numpy(tokenizer(texts))  # pyright: ignore
