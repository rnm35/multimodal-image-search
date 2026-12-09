"""ResNet-50 global-average-pooled features (the MSc image-to-image model).

The MSc pipeline resized every image to 224x224 (aspect ratio not kept) and used the
2048-d pooled output without normalisation; here the vectors are L2-normalised so the
index can use cosine similarity. Phase 2 evaluates both variants.
"""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import threading
from typing import cast

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

from .base import Vectors, l2_normalise

_PREPROCESS = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class ResNet50Encoder:
    name = "resnet50"
    dim = 2048

    def __init__(self, device: str = "cpu", batch_size: int = 32) -> None:
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        backbone = models.resnet50(weights=weights)
        self._model = torch.nn.Sequential(*list(backbone.children())[:-1]).eval().to(device)
        self._device = device
        self._batch_size = batch_size
        # torch modules are not guaranteed safe to call concurrently from request threads.
        self._lock = threading.Lock()

    def encode_images(self, images: list[Image.Image]) -> Vectors:
        if not images:
            return np.empty((0, self.dim), dtype=np.float32)
        chunks: list[np.ndarray] = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(images), self._batch_size):
                batch = torch.stack(
                    [
                        cast(torch.Tensor, _PREPROCESS(img.convert("RGB")))
                        for img in images[start : start + self._batch_size]
                    ]
                ).to(self._device)
                chunks.append(self._model(batch).flatten(1).cpu().numpy())
        return l2_normalise(np.concatenate(chunks))
