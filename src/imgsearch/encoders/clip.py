"""CLIP image and text encoders (open_clip). Default: ViT-B/32 with OpenAI's weights,
the same model the MSc project used through the original `clip` package."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import open_clip
import torch
from PIL import Image

from .base import Vectors, l2_normalise


class ClipEncoder:
    """One model serving both image and text encoding in a shared embedding space."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str = "cpu",
        batch_size: int = 64,
        *,
        quick_gelu: bool | None = None,
    ) -> None:
        """`quick_gelu=None` picks the activation the weights were trained with; `False`
        with OpenAI weights reproduces open_clip's silent default, for evaluation only."""
        if quick_gelu is None:
            quick_gelu = pretrained == "openai"
        # OpenAI's CLIP weights were trained with QuickGELU; open_clip's plain model
        # names use standard GELU, which silently degrades the embeddings.
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=device,
            force_quick_gelu=quick_gelu,
        )
        self._model: Any = model.eval()
        self._preprocess: Any = preprocess
        self._tokenizer: Any = open_clip.get_tokenizer(model_name)
        self._device = device
        self._batch_size = batch_size
        self._lock = threading.Lock()
        suffix = "-gelu" if pretrained == "openai" and not quick_gelu else ""
        self.name = f"clip-{model_name.lower()}-{pretrained}{suffix}"
        with torch.inference_mode():
            self.dim = int(self._model.encode_text(self._tokenizer(["probe"]).to(device)).shape[-1])

    def encode_images(self, images: list[Image.Image]) -> Vectors:
        if not images:
            return np.empty((0, self.dim), dtype=np.float32)
        chunks: list[np.ndarray] = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(images), self._batch_size):
                batch = torch.stack(
                    [
                        self._preprocess(img.convert("RGB"))
                        for img in images[start : start + self._batch_size]
                    ]
                ).to(self._device)
                chunks.append(self._model.encode_image(batch).float().cpu().numpy())
        return l2_normalise(np.concatenate(chunks))

    def encode_texts(self, texts: list[str]) -> Vectors:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        # Batched like images: one forward pass over 25k captions needs tens of GB.
        chunks: list[np.ndarray] = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(texts), self._batch_size):
                tokens = self._tokenizer(texts[start : start + self._batch_size]).to(self._device)
                chunks.append(self._model.encode_text(tokens).float().cpu().numpy())
        return l2_normalise(np.concatenate(chunks))
