"""Compare approximate nearest-neighbour indexes against exact search on a built corpus.

uv run python scripts/ann_bench.py data/train200k eval/ann/train200k.json

Queries: photos held out of the corpus (image search) and COCO captions (text search),
both embedded with the corpus encoder. Ground truth is exact search over the remaining
vectors. For every index and search setting it records recall@10 (per query kind),
single-query latency (p50/p99, 2 threads, about a Lambda's 3 GB share), batched throughput
(all threads), build time, size on disk and load time.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import numpy.typing as npt

from imgsearch.index import live_vectors
from imgsearch.index_store import IndexStore

F32 = npt.NDArray[np.float32]
I64 = npt.NDArray[np.int64]

IP = faiss.METRIC_INNER_PRODUCT
LATENCY_THREADS = 2
K = 10
GROUND_TRUTH_K = 100


@dataclass(frozen=True)
class Candidate:
    """One index type, and the search setting swept for it."""

    name: str
    build: Callable[[int], Any]  # dim -> untrained index
    knob: str | None = None  # faiss ParameterSpace name, e.g. "efSearch" or "nprobe"
    values: tuple[int, ...] = ()


def candidates() -> Iterator[Candidate]:
    yield Candidate("Flat", lambda d: faiss.IndexFlatIP(d))
    for m in (16, 32):

        def hnsw(d: int, m: int = m) -> Any:
            index = faiss.IndexHNSWFlat(d, m, IP)
            index.hnsw.efConstruction = 200
            return index

        yield Candidate(f"HNSW{m},Flat", hnsw, "efSearch", (16, 32, 64, 128, 256))

    def hnsw_sq8(d: int) -> Any:
        index = faiss.IndexHNSWSQ(d, faiss.ScalarQuantizer.QT_8bit, 32, IP)
        index.hnsw.efConstruction = 200
        return index

    yield Candidate("HNSW32,SQ8", hnsw_sq8, "efSearch", (16, 32, 64, 128, 256))
    nprobes = (4, 8, 16, 32, 64, 128)
    for spec in ("IVF1024,Flat", "IVF1024,PQ96", "OPQ96,IVF1024,PQ96", "IVF1024,PQ96,RFlat"):
        yield Candidate(spec, lambda d, s=spec: faiss.index_factory(d, s, IP), "nprobe", nprobes)


def log(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def ground_truth(base: F32, queries: F32) -> I64:
    exact = faiss.IndexFlatIP(base.shape[1])
    exact.add(base)
    _, ids = exact.search(queries, GROUND_TRUTH_K)
    return ids.astype(np.int64)


def recall_at_k(found: I64, truth: I64) -> float:
    hits = [len(set(f[:K]) & set(t[:K])) for f, t in zip(found, truth, strict=True)]
    return float(np.mean(hits)) / K


def serialised(index: Any) -> tuple[int, float]:
    """Size in bytes, and seconds to load it back."""
    blob = faiss.serialize_index(index)
    start = time.perf_counter()
    faiss.deserialize_index(blob)
    return int(blob.size), time.perf_counter() - start


def measure(
    index: Any, queries: F32, truth: I64, kinds: dict[str, npt.NDArray[np.bool_]], sample: I64
) -> dict[str, Any]:
    threads = faiss.omp_get_max_threads()
    start = time.perf_counter()
    _, found = index.search(queries, K)
    batch_s = time.perf_counter() - start
    faiss.omp_set_num_threads(LATENCY_THREADS)
    try:
        times: list[float] = []
        for i in sample:
            q = queries[i : i + 1]
            start = time.perf_counter()
            index.search(q, K)
            times.append(time.perf_counter() - start)
    finally:
        faiss.omp_set_num_threads(threads)
    ms = np.array(times) * 1000
    found = found.astype(np.int64)
    return {
        "recall_at_10": recall_at_k(found, truth),
        **{f"recall_at_10_{k}": recall_at_k(found[m], truth[m]) for k, m in kinds.items()},
        "p50_ms": float(np.percentile(ms, 50)),
        "p99_ms": float(np.percentile(ms, 99)),
        "batch_qps": len(queries) / batch_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="a folder written by `imgsearch build assemble`")
    parser.add_argument("output", type=Path)
    parser.add_argument("--captions", type=Path, required=True, help="caption vectors (.npy)")
    parser.add_argument("--image-queries", type=int, default=5000)
    parser.add_argument("--text-queries", type=int, default=5000)
    parser.add_argument("--latency-queries", type=int, default=1000)
    args = parser.parse_args()

    (index_dir,) = (args.corpus / "indexes").iterdir()
    # The active version (or the pre-versioning index), in insertion order.
    _, vectors = live_vectors(IndexStore(index_dir).load())
    rng = np.random.default_rng(0)
    held_out = rng.choice(len(vectors), args.image_queries, replace=False)
    keep = np.ones(len(vectors), dtype=np.bool_)
    keep[held_out] = False
    base = np.ascontiguousarray(vectors[keep])
    captions = np.load(args.captions).astype(np.float32)
    # Five captions per COCO image: take one per image so queries differ.
    text = captions[:: max(1, len(captions) // args.text_queries)][: args.text_queries]
    if text.shape[1] != base.shape[1]:
        raise ValueError(f"caption vectors are {text.shape[1]}-d, corpus is {base.shape[1]}-d")
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    queries = np.ascontiguousarray(np.concatenate([vectors[held_out], text]))
    kinds = {
        "image": np.arange(len(queries)) < args.image_queries,
        "text": np.arange(len(queries)) >= args.image_queries,
    }
    sample = rng.choice(len(queries), args.latency_queries, replace=False).astype(np.int64)

    start = time.perf_counter()
    truth = ground_truth(base, queries)
    log(
        f"ground truth: {len(queries)} queries over {len(base)} vectors in "
        f"{time.perf_counter() - start:.1f} s"
    )

    rows: list[dict[str, Any]] = []
    for cand in candidates():
        index = cand.build(base.shape[1])
        start = time.perf_counter()
        if not index.is_trained:
            index.train(base)
        index.add(base)
        build_s = time.perf_counter() - start
        size, load_s = serialised(index)
        if isinstance(index, faiss.IndexRefine):
            index.k_factor = 4
        params = faiss.ParameterSpace()
        for value in cand.values or (None,):
            if cand.knob is not None:
                params.set_index_parameter(index, cand.knob, value)
            row = {
                "index": cand.name,
                "knob": cand.knob,
                "value": value,
                "build_s": build_s,
                "bytes": size,
                "load_s": load_s,
                **measure(index, queries, truth, kinds, sample),
            }
            rows.append(row)
            log(json.dumps(row))
        del index

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "corpus": str(args.corpus),
                "vectors": len(base),
                "dim": int(base.shape[1]),
                "queries": {"image": args.image_queries, "text": len(text)},
                "k": K,
                "latency_threads": LATENCY_THREADS,
                "batch_threads": faiss.omp_get_max_threads(),
                "faiss": faiss.__version__,
                "cpu": platform.processor(),
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
