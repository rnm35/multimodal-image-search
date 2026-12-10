"""DINOv2 ViT-B/14 image encoder (timm), image-to-image only."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms

from .base import Vectors, l2_normalise
from .weights import HubFile

WEIGHTS = HubFile(
    "timm/vit_base_patch14_dinov2.lvd142m",
    "4685c99dabffe5affac90bd99dbffd25801ae58d",
    "model.safetensors",
    "55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b",
)

_PREPROCESS = transforms.Compose(
    [
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class DinoV2Encoder:
    """CLS token at 224 px. The model was trained up to 518 px; 224 keeps the cost
    comparable with the other ViT-B encoders."""

    name = "dinov2-vit-b-14"
    dim = 768

    def __init__(self, device: str = "cpu", batch_size: int = 32) -> None:
        model = timm.create_model(
            "vit_base_patch14_dinov2.lvd142m",
            pretrained=True,
            pretrained_cfg_overlay={"file": str(WEIGHTS.fetch())},
            num_classes=0,
            img_size=224,
        )
        self._model: Any = model.eval().to(device)
        self._device = device
        self._batch_size = batch_size
        self._lock = threading.Lock()

    def encode_images(self, images: list[Image.Image]) -> Vectors:
        if not images:
            return np.empty((0, self.dim), dtype=np.float32)
        chunks: list[np.ndarray] = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(images), self._batch_size):
                tensors: list[Any] = [
                    _PREPROCESS(img.convert("RGB"))
                    for img in images[start : start + self._batch_size]
                ]
                batch = torch.stack(tensors).to(self._device)
                chunks.append(self._model(batch).float().cpu().numpy())
        return l2_normalise(np.concatenate(chunks))
