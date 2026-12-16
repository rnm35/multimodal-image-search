"""SigLIP 2 on ONNX Runtime: the same vectors as `Siglip2Encoder`, without PyTorch."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import threading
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
    """Sessions are safe to call from several threads, so no lock is needed to run them.

    Graphs in `preload` load at once; the others on first use, or on a background thread
    after `load_rest_in_background`. The default loads only the text graph: most of a cold
    start on Lambda is reading model weights from a lazily fetched container image, and a
    text search need not wait for the image graph (0.37 of the 0.91 GB). The API loads the
    image graph in the background as soon as it starts (measured: loading it only when an
    image search came made that search wait 12-14 s on a fresh start).
    """

    def __init__(
        self,
        model_dir: Path,
        *,
        name: str = "siglip2-vit-b-16-onnx",
        batch_size: int = 16,
        threads: int = 0,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        preload: Sequence[str] = ("text",),
        max_concurrent: int = 2,
    ) -> None:
        self._options = ort.SessionOptions()
        self._options.intra_op_num_threads = threads  # 0: one per physical core
        self._providers = list(providers)
        self._paths = {kind: model_dir / f"{kind}.onnx" for kind in ("image", "text")}
        for path in self._paths.values():
            if not path.exists():
                raise FileNotFoundError(f"{path} not found; run `imgsearch export-onnx` first")
        self._sessions: dict[str, Any] = {}
        self._lock = threading.Lock()
        # Each run already spreads over every core (intra-op threads), so many runs at once
        # only fight over the CPU: measured, 16 parallel requests on a 6-core PC stalled for
        # minutes. Runs beyond this many wait their turn.
        self._slots = threading.BoundedSemaphore(max(1, max_concurrent))
        for kind in preload:
            self._session(kind)
        self._tokenizer = SiglipTokenizer(model_dir / "tokenizer.json")
        self._batch_size = batch_size
        self.name = name
        # Both towers project into the same space, so either graph gives the dimension.
        kind = next(iter(self._sessions), "text")
        self.dim = int(self._session(kind).get_outputs()[0].shape[-1])

    def load_rest_in_background(self) -> threading.Thread:
        """Load the graphs not loaded yet on a background thread. A call that needs one
        meanwhile waits for it (the lock) rather than loading it twice."""

        def load() -> None:
            for kind in self._paths:
                self._session(kind)

        thread = threading.Thread(target=load, name="load-graphs", daemon=True)
        thread.start()
        return thread

    @property
    def loaded(self) -> list[str]:
        """The graphs loaded so far."""
        return sorted(self._sessions)

    def _session(self, kind: str) -> Any:
        session = self._sessions.get(kind)
        if session is None:
            with self._lock:  # two first requests must not load the same graph twice
                session = self._sessions.get(kind)
                if session is None:
                    session = ort.InferenceSession(
                        str(self._paths[kind]), self._options, providers=self._providers
                    )
                    self._sessions[kind] = session
        return session

    def _run(self, kind: str, batch: npt.NDArray[Any]) -> npt.NDArray[np.float32]:
        session = self._session(kind)
        with self._slots:
            return session.run(None, {"x": batch})[0]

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
