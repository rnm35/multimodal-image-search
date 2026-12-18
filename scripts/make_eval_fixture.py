"""Build the small evaluation fixture that CI's quality gate runs on.

From the cached SigLIP 2 (served model) embeddings of the COCO Karpathy 5k test split, keep
the first 2,000 images and the first caption of each, as float16 (about 6 MB), plus the
first 64 caption texts so a model test can check the encoder still produces the same
vectors. The gate's baseline is computed on the fixture itself, with the same code the gate
runs, and committed beside it.

    uv run python scripts/make_eval_fixture.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from imgsearch.eval.datasets import load_coco5k
from imgsearch.eval.gate import FIXTURE, SERVED_SPEC, evaluate

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "eval" / "cache" / "coco5k"
ENCODER = "siglip2-vit-b-16-vocab8"
IMAGES = 2000
TEXTS = 64


def _cached(kind: str) -> np.ndarray:
    (path,) = CACHE.glob(f"{ENCODER}-{kind}-*.npy")
    return np.load(path)


def main() -> int:
    dataset = load_coco5k(ROOT / "data" / "eval" / "coco5k")
    images = _cached("images")
    captions = _cached("captions")
    first: dict[int, int] = {}
    for position, image in enumerate(dataset.caption_image):
        first.setdefault(image, position)
    chosen: list[int] = [first[i] for i in range(IMAGES)]
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FIXTURE,
        images=images[:IMAGES].astype(np.float16),
        captions=captions[chosen].astype(np.float16),
    )
    texts: list[str] = [dataset.captions[p] for p in chosen[:TEXTS]]
    result = evaluate()
    baseline: dict[str, object] = {
        "dataset": "coco5k (Karpathy test), first 2,000 images, first caption each",
        "encoder": ENCODER,
        "dtype": "float16",
        "served_index": SERVED_SPEC.params(),
        "texts": texts,
        **result,
    }
    FIXTURE.with_suffix(".json").write_text(json.dumps(baseline, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"wrote {FIXTURE.relative_to(ROOT)} ({FIXTURE.stat().st_size:,} bytes): {result}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
