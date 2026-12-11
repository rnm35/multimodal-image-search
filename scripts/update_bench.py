"""Measure the HNSW index under colour filters and updates, against exact search.

uv run python scripts/update_bench.py data/train200k eval/ann/updates-200k.json \
    --captions data/eval/cache/coco5k/siglip2-vit-b-16-vocab8-captions-<hash>.npy

Uses the corpus's active index for its vectors and changes nothing on disk. Recall@10 is
measured against exact search over the same live vectors (and the same filter), on photo
queries held out of the index and on COCO captions. Latency is per query on 2 threads.

- filters: every colour filter, through `HnswIndex.search` (exact scan for small filters,
  a widened graph search for large ones).
- additions: a graph built from part of the corpus with the rest added afterwards,
  compared with a graph built from everything at once.
- removals: growing shares of tombstones, compared with a rebuild without them (to choose
  when to rebuild).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import faiss  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import numpy.typing as npt

from imgsearch.colour_index import ColourIndex
from imgsearch.colours import COLOUR_NAMES
from imgsearch.corpus import CorpusPaths
from imgsearch.index import (
    SCAN_PER_EF,
    FlatIndex,
    HnswIndex,
    IdFilter,
    IndexSpec,
    VectorIndex,
    filtered_plan,
    live_vectors,
)
from imgsearch.metadata import MetadataStore

F32 = npt.NDArray[np.float32]
I64 = npt.NDArray[np.int64]
K = 10
SPEC = IndexSpec(kind="hnsw", m=32, ef_construction=200, ef_search=128)


def log(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def recall(found: I64, truth: I64) -> float:
    rows = [
        len(set(f[f >= 0]) & set(t[t >= 0])) / max(1, min(K, int((t >= 0).sum())))
        for f, t in zip(found, truth, strict=True)
    ]
    return float(np.mean(rows))


def timed(index: VectorIndex, queries: F32, allowed: IdFilter | None = None) -> tuple[I64, float]:
    """Ids found, and p50 milliseconds per single query on 2 threads."""
    threads = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(2)
    try:
        times: list[float] = []
        rows: list[I64] = []
        for q in queries:
            start = time.perf_counter()
            _, ids = index.search(q[None, :], K, allowed=allowed)
            times.append(time.perf_counter() - start)
            row = np.full(K, -1, dtype=np.int64)
            row[: ids.shape[1]] = ids[0]
            rows.append(row)
    finally:
        faiss.omp_set_num_threads(threads)
    return np.stack(rows), float(np.median(times) * 1000)


def per_kind(found: I64, truth: I64, n_image: int) -> dict[str, float]:
    return {
        "recall_at_10": recall(found, truth),
        "recall_at_10_image": recall(found[:n_image], truth[:n_image]),
        "recall_at_10_text": recall(found[n_image:], truth[n_image:]),
    }


def build(ids: I64, vectors: F32) -> tuple[HnswIndex, float]:
    start = time.perf_counter()
    index = HnswIndex("bench", vectors.shape[1], SPEC)
    index.add(ids, vectors)
    return index, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=500, help="of each kind")
    args = parser.parse_args()

    paths = CorpusPaths(args.corpus)
    (encoder,) = paths.encoders()
    ids_all, vecs_all = live_vectors(paths.index_store(encoder).load())
    rng = np.random.default_rng(0)
    held = rng.choice(len(ids_all), args.queries, replace=False)
    keep = np.ones(len(ids_all), dtype=np.bool_)
    keep[held] = False
    ids, vecs = ids_all[keep], np.ascontiguousarray(vecs_all[keep])
    captions = np.load(args.captions).astype(np.float32)[::5][: args.queries]
    captions /= np.linalg.norm(captions, axis=1, keepdims=True)
    queries = np.ascontiguousarray(np.concatenate([vecs_all[held], captions]))
    n_image = args.queries
    exact = FlatIndex("bench", vecs.shape[1])
    exact.add(ids, vecs)
    results: dict[str, Any] = {
        "corpus": str(args.corpus),
        "vectors": len(ids),
        "queries": {"image": n_image, "text": len(captions)},
        "spec": SPEC.params(),
        "scan_per_ef": SCAN_PER_EF,
        "faiss": faiss.__version__,
    }

    full, full_s = build(ids, vecs)
    log(f"full build {full_s:.0f} s")
    truth, exact_ms = timed(exact, queries)
    found, ms = timed(full, queries)
    results["unfiltered"] = {
        "exact_p50_ms": exact_ms,
        "p50_ms": ms,
        **per_kind(found, truth, n_image),
    }
    log(json.dumps(results["unfiltered"]))

    # Colour filters, against the corpus's own colour data (held-out ids filtered out too).
    colours = ColourIndex.load_or_build(
        paths.colours, MetadataStore(paths.metadata, read_only=True)
    )
    rows: list[dict[str, Any]] = []
    for colour in COLOUR_NAMES:
        allowed_ids = np.intersect1d(colours.allowed(colour).ids(), ids)
        allowed = IdFilter.from_ids(allowed_ids)
        truth_c, exact_c = timed(exact, queries, allowed)
        found_c, ms_c = timed(full, queries, allowed)
        row = {
            "colour": colour,
            "allowed": len(allowed_ids),
            "share": len(allowed_ids) / len(ids),
            "path": filtered_plan(allowed.count, len(ids), SPEC.ef_search, K)[0],
            "exact_p50_ms": exact_c,
            "p50_ms": ms_c,
            **per_kind(found_c, truth_c, n_image),
        }
        rows.append(row)
        log(json.dumps(row))
    results["filters"] = rows

    # Additions: build from 80%, then add the remaining 20% in 2% steps.
    order = rng.permutation(len(ids))
    split = int(len(ids) * 0.8)
    grown, grow_s = build(ids[order[:split]], vecs[order[:split]])
    add_s = 0.0
    for chunk in np.array_split(order[split:], 10):
        start = time.perf_counter()
        grown.add(ids[chunk], vecs[chunk])
        add_s += time.perf_counter() - start
    found_g, ms_g = timed(grown, queries)
    results["additions"] = {
        "initial": split,
        "added": len(ids) - split,
        "initial_build_s": grow_s,
        "add_s": add_s,
        "add_per_1k_s": add_s / (len(ids) - split) * 1000,
        "p50_ms": ms_g,
        **per_kind(found_g, truth, n_image),
    }
    log(json.dumps(results["additions"]))

    # Removals: tombstones in the full graph vs a rebuild of what is left.
    rows = []
    removed_so_far = 0
    for share in (0.05, 0.1, 0.2, 0.3, 0.5):
        target = int(len(ids) * share)
        full.remove(ids[order[removed_so_far:target]])
        removed_so_far = target
        left = order[target:]
        exact_left = FlatIndex("bench", vecs.shape[1])
        exact_left.add(ids[left], vecs[left])
        truth_r, _ = timed(exact_left, queries)
        found_r, ms_r = timed(full, queries)
        rebuilt, rebuild_s = build(ids[left], vecs[left])
        found_b, ms_b = timed(rebuilt, queries)
        row = {
            "removed_share": share,
            "tombstoned": {"p50_ms": ms_r, **per_kind(found_r, truth_r, n_image)},
            "rebuilt": {
                "p50_ms": ms_b,
                "build_s": rebuild_s,
                **per_kind(found_b, truth_r, n_image),
            },
        }
        rows.append(row)
        log(json.dumps(row))
    results["removals"] = rows

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
