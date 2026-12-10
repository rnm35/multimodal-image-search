"""SigLIP 2 on ONNX Runtime: the same vectors as `Siglip2Encoder`, without PyTorch."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from PIL import Image

from .base import Vectors, l2_normalise
from .siglip_text import SiglipTokenizer

IMAGE_SIZE = 224


def preprocess(image: Image.Image) -> npt.NDArray[np.float32]:
    """Squash to 224x224 (bicubic) and scale to [-1, 1], as open_clip does for SigLIP 2."""
    size = (IMAGE_SIZE, IMAGE_SIZE)
    # Skip a same-size resize, as torchvision does.
    resized = image if image.size == size else image.resize(size, Image.Resampling.BICUBIC)
    pixels = np.asarray(resized.convert("RGB"), dtype=np.float32).transpose(2, 0, 1)
    return (pixels / 255.0 - 0.5) / 0.5


class Siglip2OnnxEncoder:
    """Sessions are safe to call from several threads, so no lock is needed."""

    def __init__(
        self,
        model_dir: Path,
        *,
        name: str = "siglip2-vit-b-16-onnx",
        batch_size: int = 16,
        threads: int = 0,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # 0: one per physical core
        self._sessions: dict[str, Any] = {}
        for kind in ("image", "text"):
            path = model_dir / f"{kind}.onnx"
            if not path.exists():
                raise FileNotFoundError(f"{path} not found; run `imgsearch export-onnx` first")
            self._sessions[kind] = ort.InferenceSession(str(path), options, providers=providers)
        self._tokenizer = SiglipTokenizer(model_dir / "tokenizer.json")
        self._batch_size = batch_size
        self.name = name
        self.dim = int(self._sessions["image"].get_outputs()[0].shape[-1])

    def _run(self, kind: str, batch: npt.NDArray[Any]) -> npt.NDArray[np.float32]:
        return self._sessions[kind].run(None, {"x": batch})[0]

    def encode_images(self, images: list[Image.Image]) -> Vectors:
        if not images:
            return np.empty((0, self.dim), dtype=np.float32)
        chunks = [
            self._run("image", np.stack([preprocess(i) for i in images[s : s + self._batch_size]]))
            for s in range(0, len(images), self._batch_size)
        ]
        return l2_normalise(np.concatenate(chunks))

    def encode_texts(self, texts: list[str]) -> Vectors:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        chunks = [
            self._run("text", self._tokenizer(texts[s : s + self._batch_size]))
            for s in range(0, len(texts), self._batch_size)
        ]
        return l2_normalise(np.concatenate(chunks))
