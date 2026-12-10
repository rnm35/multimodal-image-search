"""SigLIP 2 text preparation and pinned files, with no PyTorch dependency so that the
ONNX encoder can run without it."""

from __future__ import annotations

import html
import string
from pathlib import Path
from typing import Any

import ftfy
import numpy as np
import numpy.typing as npt
from tokenizers import Tokenizer

from .weights import HubFile

_REPO = "timm/ViT-B-16-SigLIP2"
_REVISION = "eee10eff6dd8cabae2d7f379d4e8cfcd352030aa"
WEIGHTS = HubFile(
    _REPO,
    _REVISION,
    "open_clip_model.safetensors",
    "d0a51069d2fa6c95b371b3bffd2a2c765c1815004798ee99f075290dbca73041",
)
TOKENIZER = HubFile(
    _REPO,
    _REVISION,
    "tokenizer.json",
    "220c63d496e0c14e63eb656c91e0215e926202e4c74b1f089e09f1920d779b04",
)
CONTEXT_LENGTH = 64
_NO_PUNCTUATION = str.maketrans("", "", string.punctuation)


def canonicalise(text: str) -> str:
    """Lowercase without punctuation or extra spaces, as SigLIP was trained (the same
    result as open_clip's "canonicalize" cleaning)."""
    text = html.unescape(html.unescape(ftfy.fix_text(text))).strip()
    return " ".join(text.replace("_", " ").translate(_NO_PUNCTUATION).lower().split())


class SiglipTokenizer:
    """open_clip's SigLIP 2 tokenisation without depending on `transformers`:
    canonicalise, append end-of-sequence, pad to 64 tokens."""

    def __init__(self, path: Path | None = None) -> None:
        """`path` is a local tokenizer.json; by default the pinned one is downloaded."""
        self._tokenizer: Any = Tokenizer.from_file(str(path or TOKENIZER.fetch()))
        self._eos = int(self._tokenizer.token_to_id("<eos>"))
        self._pad = int(self._tokenizer.token_to_id("<pad>"))

    def __call__(self, texts: list[str]) -> npt.NDArray[np.int64]:
        rows: list[list[int]] = []
        for text in texts:
            ids: list[int] = self._tokenizer.encode(
                canonicalise(text), add_special_tokens=False
            ).ids[: CONTEXT_LENGTH - 1]
            rows.append([*ids, self._eos] + [self._pad] * (CONTEXT_LENGTH - 1 - len(ids)))
        return np.array(rows, dtype=np.int64)
