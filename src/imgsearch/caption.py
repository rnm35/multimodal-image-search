"""BLIP captions on ONNX Runtime, one image at a time, without PyTorch.

The model is exported as two graphs (see `imgsearch.export.export_blip`): the image graph
runs once per image, and the text graph once per generated token. Decoding is greedy or a
beam search that follows Hugging Face's `generate` (the MSc used 5 beams), so captions
match the PyTorch model's.
"""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import base64
import io
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

IMAGE_SIZE = 384
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]
START = 30522  # BLIP's [DEC] token: an unprompted caption starts here
END = 102  # [SEP]
MAX_TOKENS = 30  # MSc: 50; no caption on COCO came near either


def preprocess(image: Image.Image) -> npt.NDArray[np.float32]:
    """Squash to 384x384 (bicubic), scale to [0, 1] and normalise, as BLIP's processor does."""
    size = (IMAGE_SIZE, IMAGE_SIZE)
    resized = (
        image if image.size == size else image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
    )
    pixels = np.asarray(resized.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((pixels - MEAN) / STD)[None]


def log_softmax(logits: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


@dataclass(frozen=True)
class Caption:
    text: str
    tokens: list[int]
    timings_ms: dict[str, float] = field(default_factory=dict[str, float])


Step = Any  # (ids (beams, length) int64) -> logits (beams, vocabulary)


def greedy(step: Step, max_tokens: int = MAX_TOKENS) -> list[int]:
    ids = [START]
    for _ in range(max_tokens):
        token = int(np.argmax(step(np.array([ids], dtype=np.int64))[0]))
        ids.append(token)
        if token == END:
            break
    return ids


def beam_search(
    step: Step, beams: int, max_tokens: int = MAX_TOKENS, length_penalty: float = 1.0
) -> list[int]:
    """Hugging Face's beam search with early stopping: keep the `beams` best running
    captions; a caption ending is kept as finished if it ranks among the best `beams`
    candidates; stop once `beams` captions have finished. Finished captions are ranked by
    total log-probability over (generated length) ** length_penalty."""
    running = np.array([[START]], dtype=np.int64)
    scores = np.zeros(1, dtype=np.float64)
    finished: list[tuple[float, list[int]]] = []
    for _ in range(max_tokens):
        logp = log_softmax(step(running).astype(np.float64))
        total = scores[:, None] + logp  # (running, vocabulary)
        flat = total.ravel()
        top = np.argpartition(-flat, 2 * beams)[: 2 * beams]
        top = top[np.argsort(-flat[top], kind="stable")]
        next_rows: list[npt.NDArray[np.int64]] = []
        next_scores: list[float] = []
        for rank, index in enumerate(top):
            row, token = divmod(int(index), total.shape[1])
            sequence = np.append(running[row], token)
            if token == END:
                if rank < beams:
                    generated = len(sequence) - 1  # the start token is the prompt
                    finished.append(
                        (float(flat[index]) / generated**length_penalty, sequence.tolist())
                    )
            else:
                next_rows.append(sequence)
                next_scores.append(float(flat[index]))
            if len(next_rows) == beams:
                break
        if len(finished) >= beams:
            break
        running = np.stack(next_rows)
        scores = np.array(next_scores)
    else:
        for sequence, score in zip(running, scores, strict=True):
            generated = len(sequence) - 1
            finished.append((float(score) / generated**length_penalty, sequence.tolist()))
    return max(finished, key=lambda f: f[0])[1]


class Captioner:
    """Sessions are safe to call from several threads, so no lock is needed."""

    def __init__(
        self,
        model_dir: Path,
        *,
        threads: int = 0,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # 0: one per physical core
        self._sessions: dict[str, Any] = {}
        for kind in ("image", "text"):
            path = model_dir / f"{kind}.onnx"
            if not path.exists():
                raise FileNotFoundError(f"{path} not found; run `imgsearch export-onnx --blip`")
            self._sessions[kind] = ort.InferenceSession(str(path), options, providers=providers)
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    def caption(self, image: Image.Image, beams: int = 5) -> Caption:
        start = time.perf_counter()
        cross = self._sessions["image"].run(None, {"x": preprocess(image)})[0]
        encoded = time.perf_counter()

        def step(ids: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
            return self._sessions["text"].run(None, {"ids": ids, "cross": cross})[0]

        tokens = greedy(step) if beams <= 1 else beam_search(step, beams)
        decoded = time.perf_counter()
        text = self._tokenizer.decode([t for t in tokens if t not in (START, END)])
        return Caption(
            text.strip(),
            tokens,
            {
                "image": round((encoded - start) * 1000, 1),
                "decode": round((decoded - encoded) * 1000, 1),
            },
        )


# --- the service boundary -----------------------------------------------------------------
#
# The API and the caption service exchange the image already squashed to 384x384 (the first
# thing BLIP does to it), as PNG: a few hundred KB, whatever was uploaded, so it fits a
# direct Lambda invocation (6 MB), and the caption is the same as from the original.

MAX_BEAMS = 5


class CaptionError(RuntimeError):
    pass


def pack_image(image: Image.Image) -> str:
    size = (IMAGE_SIZE, IMAGE_SIZE)
    squashed = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
    out = io.BytesIO()
    squashed.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


def unpack_image(data: str) -> Image.Image:
    image = Image.open(io.BytesIO(base64.b64decode(data, validate=True)))
    if image.format != "PNG" or image.size != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("expected a 384x384 PNG")
    return image.convert("RGB")


class CaptionService:
    """What the caption function runs: requests in, captions out; bad requests get
    {"error": ...}, never an exception."""

    def __init__(self, model_dir: Path) -> None:
        self.captioner = Captioner(model_dir)

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        try:
            op = request.get("op")
            if op == "info":
                return {"model": "blip-image-captioning-base"}
            if op != "caption":
                return {"error": f"unknown op {op!r}"}
            beams = int(request.get("beams", MAX_BEAMS))
            if not 1 <= beams <= MAX_BEAMS:
                return {"error": f"beams must be between 1 and {MAX_BEAMS}"}
            image = unpack_image(str(request.get("image", "")))
        except (ValueError, TypeError, OSError) as exc:
            return {"error": str(exc)[:200]}
        caption = self.captioner.caption(image, beams=beams)
        return {"caption": caption.text, "timings_ms": caption.timings_ms}


def caption_client(target: str, model_dir: Path, timeout: float) -> Any:
    """A callable taking a request dict, for the API: in-process for "local", else the
    caption service through the same transports as the shards."""
    if target == "local":
        return CaptionService(model_dir).handle
    from .shards import make_transports

    return make_transports([target], timeout, path="/internal/v1/caption")[0]
