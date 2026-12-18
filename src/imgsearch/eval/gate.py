"""The quality gate CI runs on every push: retrieval quality on a small committed fixture.

The fixture (eval/fixtures/coco2k-siglip2.npz, made by scripts/make_eval_fixture.py) holds
the served model's embeddings of 2,000 COCO test images and one caption each. The gate
indexes the images with the same code the service uses and searches with the captions:

- exact text-to-photo Recall@10 must stay within 1 point of the committed baseline, and
- the served HNSW index (8-bit, M=32, efSearch 256) must find at least 95% of the exact
  top 10.

Embeddings are fixed, so this catches changes to indexing, scoring, ids and metrics, not
to the model; the model test in tests/test_models.py checks the encoder against the
fixture's texts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from imgsearch.eval.metrics import recall_at_k
from imgsearch.index import IndexSpec, build_index

FIXTURE = Path(__file__).resolve().parents[3] / "eval" / "fixtures" / "coco2k-siglip2.npz"
SERVED_SPEC = IndexSpec(kind="hnsw", m=32, ef_construction=200, ef_search=256, sq8=True)
MAX_RECALL_DROP = 1.0  # points of Recall@10
MIN_ANN_RECALL = 0.95


def load(path: Path = FIXTURE) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    with np.load(path) as data:
        images: npt.NDArray[np.float32] = np.asarray(data["images"], dtype=np.float32)
        captions: npt.NDArray[np.float32] = np.asarray(data["captions"], dtype=np.float32)
    # float16 storage loses a little length; the service stores unit vectors.
    images /= np.linalg.norm(images, axis=1, keepdims=True)
    captions /= np.linalg.norm(captions, axis=1, keepdims=True)
    return images, captions


def evaluate(path: Path = FIXTURE) -> dict[str, Any]:
    """Recall@1/5/10 (caption i describes image i) with exact search, and how much of the
    exact top 10 the served HNSW index finds."""
    images, captions = load(path)
    ids = np.arange(1, len(images) + 1, dtype=np.int64)  # ids start at 1, as in the corpus
    exact = build_index(IndexSpec(), "fixture", images.shape[1], ids, images)
    hnsw = build_index(SERVED_SPEC, "fixture", images.shape[1], ids, images)
    _, exact_ids = exact.search(captions, 10)
    _, ann_ids = hnsw.search(captions, 10)
    out: dict[str, Any] = {"images": len(images)}
    for k in (1, 5, 10):
        hits = [recall_at_k(list(row), {i + 1}, k) for i, row in enumerate(exact_ids)]
        out[f"text_to_image_R@{k}"] = round(100 * float(np.mean(hits)), 2)
    overlap = [
        len(set(a) & set(e)) / len(e)
        for a, e in zip(ann_ids.tolist(), exact_ids.tolist(), strict=True)
    ]
    out["ann_recall@10"] = round(float(np.mean(overlap)), 4)
    return out


def report(result: dict[str, Any], baseline: dict[str, Any]) -> tuple[bool, str]:
    """Whether the gate passes, and a Markdown table of the run against the baseline."""
    floor = float(baseline["text_to_image_R@10"]) - MAX_RECALL_DROP
    checks = [
        (
            "Recall@10, exact search",
            result["text_to_image_R@10"],
            f">= {floor:.2f}",
            result["text_to_image_R@10"] >= floor,
        ),
        (
            "Top 10 found by the served index",
            result["ann_recall@10"],
            f">= {MIN_ANN_RECALL}",
            result["ann_recall@10"] >= MIN_ANN_RECALL,
        ),
    ]
    lines = [
        f"### Quality gate: COCO, {result['images']:,} images",
        "",
        "| Check | This run | Baseline | Required | |",
        "|---|---:|---:|---:|---|",
    ]
    keys = ("text_to_image_R@10", "ann_recall@10")
    for (name, value, required, ok), key in zip(checks, keys, strict=True):
        lines.append(
            f"| {name} | {value} | {baseline[key]} | {required} | {'pass' if ok else '**FAIL**'} |"
        )
    lines.append("")
    lines.append(f"Recall@1 {result['text_to_image_R@1']}, Recall@5 {result['text_to_image_R@5']}.")
    return all(ok for *_, ok in checks), "\n".join(lines) + "\n"


def main() -> int:
    """`python -m imgsearch.eval.gate`: run the gate, print the table, exit 1 on failure.
    In GitHub Actions the table is also added to the run's summary page."""
    import json
    import os
    import sys

    baseline = json.loads(FIXTURE.with_suffix(".json").read_text(encoding="utf-8"))
    passed, table = report(evaluate(), baseline)
    sys.stdout.write(table)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a", encoding="utf-8") as out:
            out.write(table)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
