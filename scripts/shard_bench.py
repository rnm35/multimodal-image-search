"""Check that splitting an index into shards keeps its recall, against exact search.

uv run python scripts/shard_bench.py data/train1m eval/ann/shards-1m.json \\
    --exact-version <full-precision version> --single-version <unsplit version> \\
    --images data/eval/cache/coco5k/<encoder>-images-....npy \\
    --captions data/eval/cache/coco5k/<encoder>-captions-....npy

Queries are COCO photos and captions, none of them in the corpus. Ground truth is exact
search over the full-precision vectors of the whole corpus. The unsplit index and the shards
(searched one after another here, merged as the router merges them) are compared on
recall@10 and single-query latency (2 threads; on Lambda the shards run in parallel, so a
query waits for the slower shard: `slowest_shard_p50_ms`).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import faiss  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import numpy.typing as npt

from imgsearch.corpus import CorpusPaths
from imgsearch.index import VectorIndex, live_vectors
from imgsearch.shards import merge, read_manifest, shard_root

K = 10
THREADS = 2


def log(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def recall(found: npt.NDArray[np.int64], truth: npt.NDArray[np.int64]) -> float:
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


def timed_search(index: VectorIndex, query: npt.NDArray[np.float32]) -> tuple[Any, Any, float]:
    start = time.perf_counter()
    scores, ids = index.search(query, K)
    return scores, ids, (time.perf_counter() - start) * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exact-version", required=True)
    parser.add_argument("--single-version", required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=5000, help="of each kind")
    args = parser.parse_args()

    paths = CorpusPaths(args.corpus)
    (encoder,) = paths.encoders()
    images = np.load(args.images).astype(np.float32)[: args.queries]
    captions = np.load(args.captions).astype(np.float32)
    # Five captions per COCO image: take one per image so queries differ.
    captions = captions[:: max(1, len(captions) // args.queries)][: args.queries]
    queries = np.ascontiguousarray(np.concatenate([images, captions]))
    is_text = np.arange(len(queries)) >= len(images)

    store = paths.index_store(encoder)
    ids, vectors = live_vectors(store.load(args.exact_version))
    exact = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))
    exact.add_with_ids(vectors, ids)
    start = time.perf_counter()
    _, truth = exact.search(queries, K)
    log(
        f"ground truth: {len(queries)} queries over {len(ids)} vectors in "
        f"{time.perf_counter() - start:.1f} s"
    )
    del exact, vectors

    faiss.omp_set_num_threads(THREADS)
    single = store.load(args.single_version)
    manifest = read_manifest(paths.root)
    shards = [
        CorpusPaths(shard_root(paths.root, n)).index_store(encoder).load()
        for n in range(len(manifest["shards"]))
    ]
    if sum(len(s) for s in shards) != len(single):
        raise SystemExit("the shards do not hold the same number of images as the index")

    found_single: list[Any] = []
    found_sharded: list[Any] = []
    single_ms: list[float] = []
    shard_ms: list[list[float]] = [[] for _ in shards]
    for i in range(len(queries)):
        q = queries[i : i + 1]
        _, got, ms = timed_search(single, q)
        found_single.append(got[0])
        single_ms.append(ms)
        parts: list[tuple[Any, Any]] = []
        for n, shard in enumerate(shards):
            scores, got, ms = timed_search(shard, q)
            parts.append((scores, got))
            shard_ms[n].append(ms)
        found_sharded.append(merge(parts, K)[1][0])
        if i % 2000 == 0:
            log(f"{i} queries")

    def summary(found: list[Any]) -> dict[str, float]:
        f = np.array(found, dtype=np.int64)
        return {
            "recall_at_10": recall(f, truth),
            "recall_at_10_image": recall(f[~is_text], truth[~is_text]),
            "recall_at_10_text": recall(f[is_text], truth[is_text]),
        }

    slowest = np.max(np.array(shard_ms), axis=0)
    result = {
        "corpus": str(args.corpus),
        "encoder": encoder,
        "images": len(single),
        "queries": {"image": int((~is_text).sum()), "text": int(is_text.sum())},
        "k": K,
        "threads": THREADS,
        "faiss": faiss.__version__,
        "cpu": platform.processor(),
        "single": {
            "version": args.single_version,
            "params": single.params,
            **summary(found_single),
            "p50_ms": float(np.median(single_ms)),
            "p99_ms": float(np.percentile(single_ms, 99)),
        },
        "sharded": {
            "shards": [
                {
                    "version": manifest["shards"][n]["indexes"][encoder]["version"],
                    "images": len(s),
                    "ids": manifest["shards"][n]["ids"],
                    "p50_ms": float(np.median(shard_ms[n])),
                }
                for n, s in enumerate(shards)
            ],
            "params": shards[0].params,
            **summary(found_sharded),
            "slowest_shard_p50_ms": float(np.median(slowest)),
            "slowest_shard_p99_ms": float(np.percentile(slowest, 99)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
