"""Measure hybrid text search (vectors + label BM25) against vector search alone.

uv run python scripts/hybrid_eval.py data/train1m \\
    data/openimages/narratives/open_images_train_v6_captions.jsonl eval/hybrid/train1m.json

Queries are Localized Narratives (Pont-Tuset et al., 2020): one person's spoken description
of one Open Images photo, transcribed. Each is a known-item query: the described photo is
the one right answer, and the score is where it lands. The labels BM25 searches and the
narratives were written by different people for different tasks, so neither can leak into
the other; label-name queries scored against the same labels would make BM25 perfect by
construction. Other photos that fit a narrative count as misses here, which understates
every method alike.

The queries are split in two at random: the label weight is chosen on the first half and
every number reported comes from the second. Each method reads the top 100 of each list,
exactly as the service does (imgsearch.search: HYBRID_CANDIDATES, RRF_K, fuse).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from imgsearch.config import Settings, make_encoders
from imgsearch.corpus import CorpusPaths
from imgsearch.encoders.siglip_text import CONTEXT_LENGTH, canonicalise
from imgsearch.eval.download import sha256_file
from imgsearch.labels import photo_ids
from imgsearch.search import HYBRID_CANDIDATES, RRF_K, SearchService, fuse

WEIGHTS = (0.25, 0.5, 0.75, 1.0, 1.5)
CUTOFFS = (1, 5, 10)


def log(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def load_queries(path: Path, photos: dict[str, int], n: int, seed: int) -> list[tuple[int, str]]:
    """(corpus id, narrative): the first narrative of each corpus photo, `n` at random."""
    first: dict[int, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            id_ = photos.get(row["image_id"])
            if id_ is not None and id_ not in first:
                first[id_] = row["caption"].strip()
    log(f"{len(first):,} corpus photos have a narrative")
    chosen = sorted(first)
    random.Random(seed).shuffle(chosen)  # noqa: S311 - a reproducible sample, not a secret
    return [(i, first[i]) for i in chosen[:n]]


def rank_of(target: int, ids: np.ndarray) -> int:
    """1-based rank of `target` in `ids`, or 0 if absent."""
    hit = np.flatnonzero(ids == target)
    return int(hit[0]) + 1 if len(hit) else 0


def summarise(ranks: np.ndarray) -> dict[str, float]:
    found = ranks > 0
    out = {f"recall@{c}": round(float((found & (ranks <= c)).mean()), 4) for c in CUTOFFS}
    out["mrr@100"] = round(float(np.where(found, 1.0 / np.maximum(ranks, 1), 0.0).mean()), 4)
    return out


def paired_ci(a: np.ndarray, b: np.ndarray, rounds: int = 2000, seed: int = 0) -> list[float]:
    """95% bootstrap interval of mean(b) - mean(a), resampling queries."""
    rng = np.random.default_rng(seed)
    diff = b.astype(np.float64) - a.astype(np.float64)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(rounds)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("narratives", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--queries", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    paths = CorpusPaths(args.corpus)
    image_encoder, text_encoder = make_encoders(Settings())
    service = SearchService(paths, image_encoder, text_encoder)
    labels = service.labels
    if labels is None:
        raise SystemExit("no label index: run `imgsearch labels join` first")
    queries = load_queries(args.narratives, photo_ids(service.store), args.queries, args.seed)
    targets = np.array([i for i, _ in queries], dtype=np.int64)
    # SigLIP reads the first 64 tokens of a query; BM25 reads every word.
    settings = Settings()
    tokenizer = Tokenizer.from_file(
        str(settings.models_dir / settings.text_encoder / "tokenizer.json")
    )
    tokens = np.array([len(tokenizer.encode(canonicalise(q)).ids) for _, q in queries])
    long = tokens >= CONTEXT_LENGTH  # cut short: the end-of-sequence token takes one place

    log(f"encoding {len(queries):,} narratives")
    started = time.perf_counter()
    vectors = np.concatenate(
        [
            text_encoder.encode_texts([q for _, q in queries[s : s + 64]])
            for s in range(0, len(queries), 64)
        ]
    )
    log(f"encoded in {time.perf_counter() - started:.0f} s; searching")
    index = service.text_index
    vector_ids: list[np.ndarray] = []
    for s in range(0, len(queries), 256):
        _, ids = index.search(vectors[s : s + 256], HYBRID_CANDIDATES)
        vector_ids.extend(ids)
    label_ids: list[np.ndarray] = []
    label_ms: list[float] = []
    no_terms = 0
    for n, (_, text) in enumerate(queries):
        t0 = time.perf_counter()
        hits = labels.search(text, HYBRID_CANDIDATES)
        label_ms.append((time.perf_counter() - t0) * 1000)
        label_ids.append(hits.ids)
        no_terms += not hits.terms
        if (n + 1) % 2000 == 0:
            log(f"  label search {n + 1:,}/{len(queries):,}")

    def ranks_for(method: str, weight: float = 0.0) -> np.ndarray:
        out = np.zeros(len(queries), dtype=np.int64)
        for q, target in enumerate(targets):
            v, lab = vector_ids[q], label_ids[q]
            if method == "vector":
                ids = v
            elif method == "labels":
                ids = lab
            elif method == "hybrid":
                ids, _ = fuse([v, lab], [1.0, weight], HYBRID_CANDIDATES)
            else:  # "rerank": labels only reorder the vector top 100
                ids, _ = fuse([v, lab[np.isin(lab, v)]], [1.0, weight], HYBRID_CANDIDATES)
            out[q] = rank_of(int(target), ids)
        return out

    rng = np.random.default_rng(args.seed)
    tune = rng.random(len(queries)) < 0.5
    test = ~tune
    vector = ranks_for("vector")
    ranks: dict[str, np.ndarray] = {"vector": vector, "labels": ranks_for("labels")}
    tuning: dict[str, dict[str, float]] = {}
    best: dict[str, float] = {}
    for method in ("hybrid", "rerank"):
        by_weight = {w: ranks_for(method, w) for w in WEIGHTS}
        tuning[method] = {str(w): summarise(r[tune])["recall@10"] for w, r in by_weight.items()}
        best[method] = max(WEIGHTS, key=lambda w: summarise(by_weight[w][tune])["recall@10"])
        ranks[method] = by_weight[best[method]]
        for w, r in by_weight.items():
            ranks[f"{method}@{w}"] = r

    def at10(r: np.ndarray) -> np.ndarray:
        return (r > 0) & (r <= 10)

    report: dict[str, Any] = {
        "queries": len(queries),
        "test_queries": int(test.sum()),
        "seed": args.seed,
        "narratives": {"file": args.narratives.name, "sha256": sha256_file(args.narratives)},
        "labels": {"source": labels.source, "photos": labels.photos},
        "index_versions": service.versions,
        "candidates": HYBRID_CANDIDATES,
        "rrf_k": RRF_K,
        "chosen_label_weight": best,
        "tuning_recall@10": tuning,
        "test": {m: summarise(ranks[m][test]) for m in ("vector", "labels", "hybrid", "rerank")},
        "test_all_weights": {m: summarise(r[test]) for m, r in ranks.items() if "@" in m},
        "recall@10_change_vs_vector_95ci": {
            m: paired_ci(at10(vector[test]), at10(ranks[m][test])) for m in ("hybrid", "rerank")
        },
        "by_length": {
            name: {
                "queries": int((test & group).sum()),
                **{
                    m: summarise(ranks[m][test & group])
                    for m in ("vector", "labels", "hybrid", "rerank")
                },
            }
            for name, group in (("fits in 64 tokens", ~long), ("cut at 64 tokens", long))
        },
        "queries_with_no_label_terms": no_terms,
        "label_search_ms": {
            "p50": round(float(np.percentile(label_ms, 50)), 2),
            "p90": round(float(np.percentile(label_ms, 90)), 2),
            "p99": round(float(np.percentile(label_ms, 99)), 2),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(
        json.dumps({k: report[k] for k in ("chosen_label_weight", "test")}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
