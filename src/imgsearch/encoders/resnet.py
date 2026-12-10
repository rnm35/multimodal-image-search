"""ResNet-50 global-average-pooled features (the MSc image-to-image model).

The MSc pipeline resized every image to 224x224 (aspect ratio not kept) and used the
2048-d pooled output without normalisation; here the vectors are L2-normalised so the
index can use cosine similarity. Phase 2 evaluates both variants.
"""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import io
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


def msc_prepare(image: Image.Image) -> Image.Image:
    """The MSc upload step: `cv2.resize` to 224x224, then save and reload as JPEG.

    cv2's default bilinear resize does not low-pass filter when shrinking, unlike PIL's, so
    large images alias. `interpolate(antialias=False)` uses the same sampling grid, which
    avoids depending on OpenCV; 95 is cv2.imwrite's default JPEG quality.
    """
    pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)[None].float()
    small = torch.nn.functional.interpolate(
        pixels, size=(224, 224), mode="bilinear", align_corners=False, antialias=False
    )
    array = small[0].round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG", quality=95)
    return Image.open(buffer).convert("RGB")


class ResNet50Encoder:
    dim = 2048

    def __init__(
        self,
        device: str = "cpu",
        batch_size: int = 32,
        *,
        normalise: bool = True,
        msc_resize: bool = False,
    ) -> None:
        """The options break the serving contract and are for evaluation only:
        `normalise=False` returns the raw pooled features; `msc_resize=True` also prepares
        images as the MSc version did (see `msc_prepare`)."""
        self.normalise = normalise
        self.msc_resize = msc_resize
        self.name = "resnet50" + ("" if normalise else "-msc" if msc_resize else "-raw")
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        backbone = models.resnet50(weights=weights)
        self._model = torch.nn.Sequential(*list(backbone.children())[:-1]).eval().to(device)
        self._device = device
        self._batch_size = batch_size
        # torch modules are not guaranteed safe to call concurrently from request threads.
        self._lock = threading.Lock()

    def _prepare(self, image: Image.Image) -> Image.Image:
        return msc_prepare(image) if self.msc_resize else image.convert("RGB")

    def encode_images(self, images: list[Image.Image]) -> Vectors:
        if not images:
            return np.empty((0, self.dim), dtype=np.float32)
        chunks: list[np.ndarray] = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(images), self._batch_size):
                batch = torch.stack(
                    [
                        cast(torch.Tensor, _PREPROCESS(self._prepare(img)))
                        for img in images[start : start + self._batch_size]
                    ]
                ).to(self._device)
                chunks.append(self._model(batch).flatten(1).cpu().numpy())
        out = np.concatenate(chunks).astype(np.float32)
        return l2_normalise(out) if self.normalise else out
