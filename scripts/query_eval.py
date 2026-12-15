"""Score search methods on the labelled query set, from the judge's relevance grades.

uv run python scripts/query_eval.py eval/judge/pool.json eval/queries/results.json \\
    eval/judge/full-judgements.jsonl eval/judge/variants-judgements.jsonl

The methods are those recorded in the pool (vector search, hybrid search and its variants).
Every photo in each method's top 20 was graded (0, 1 or 2) by the judge, so the scores need
no assumption about unjudged photos. Reported per method, for all queries, per query type
(vague, specific) and per tag:

- precision@10, strict: share of the top 10 graded 2 (relevant)
- precision@10, lenient: share graded 1 or 2 (at least partly relevant)
- nDCG@10 with the grade as gain; the ideal ranking is built from every photo judged for the
  query (every method's top 20), so a method is scored against the best photos found by any
- success@1: whether the first result is graded 2

Each method's difference from vector search is given with a 95% interval from a paired
bootstrap over queries.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

from imgsearch.eval.metrics import graded_ndcg_at_k

ROOT = Path(__file__).resolve().parent.parent
QUERIES = ROOT / "eval" / "queries" / "queries.jsonl"
K = 10
BASELINE = "vector"
METRICS = ("p10_strict", "p10_lenient", "ndcg10", "success1")


def scores(ranked: list[int], grades: dict[int, int]) -> dict[str, float]:
    top = [grades[i] for i in ranked[:K]]
    ndcg = graded_ndcg_at_k(ranked, grades, K)
    return {
        "p10_strict": sum(g == 2 for g in top) / K,
        "p10_lenient": sum(g >= 1 for g in top) / K,
        "ndcg10": 0.0 if math.isnan(ndcg) else ndcg,
        "success1": float(bool(top) and top[0] == 2),
    }


def summarise(rows: list[dict[str, Any]], methods: list[str], rng: random.Random) -> dict[str, Any]:
    out: dict[str, Any] = {"queries": len(rows)}
    if not rows:
        return out
    for method in methods:
        out[method] = {m: round(statistics.mean(r[method][m] for r in rows), 3) for m in METRICS}
    for method in methods:
        if method == BASELINE:
            continue
        for metric in ("ndcg10", "p10_strict"):
            diffs = [r[method][metric] - r[BASELINE][metric] for r in rows]
            boots = sorted(statistics.mean(rng.choice(diffs) for _ in diffs) for _ in range(2000))
            out[method][f"minus_{BASELINE}_{metric}"] = {
                "mean": round(statistics.mean(diffs), 4),
                "ci95": [round(boots[50], 4), round(boots[1949], 4)],
                "better": sum(d > 0 for d in diffs),
                "worse": sum(d < 0 for d in diffs),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("judgements", type=Path, nargs="+")
    parser.add_argument("--judge", default="haiku")
    args = parser.parse_args()

    queries = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines()]
    pooled = json.loads(args.pool.read_text(encoding="utf-8"))
    grades: dict[str, dict[int, int]] = {}
    missing = 0
    lines = [ln for f in args.judgements for ln in f.read_text(encoding="utf-8").splitlines()]
    for line in lines:
        r = json.loads(line)
        if r["judge"] != args.judge:
            continue
        if r.get("grade") is None:
            missing += 1
            continue
        query_id, image_id = r["pair"].split("-", 1)
        grades.setdefault(query_id, {})[int(image_id)] = int(r["grade"])

    first = pooled["queries"][queries[0]["id"]]
    methods = [m for m in first if m != "pool"]
    rows: list[dict[str, Any]] = []
    for q in queries:
        mine = grades.get(q["id"], {})
        runs = pooled["queries"][q["id"]]
        if not all(i in mine for m in methods for i in runs[m][:K]):
            missing += 1
            continue
        row: dict[str, Any] = {"id": q["id"], "type": q["type"], "tags": q["tags"]}
        for method in methods:
            row[method] = scores(runs[method], mine)
        rows.append(row)

    rng = random.Random(0)  # noqa: S311 - a reproducible bootstrap, not a secret
    report: dict[str, Any] = {
        "judge": args.judge,
        "depth": K,
        "unscored": missing,
        "index_versions": pooled.get("index_versions"),
        "methods": pooled.get("methods"),
        "all": summarise(rows, methods, rng),
        "by_type": {
            t: summarise([r for r in rows if r["type"] == t], methods, rng)
            for t in ("vague", "specific")
        },
    }
    tags = sorted({t for r in rows for t in r["tags"]})
    report["by_tag"] = {
        t: summarise(sel, methods, rng)
        for t in tags
        if len(sel := [r for r in rows if t in r["tags"]]) >= 8
    }
    report["per_query"] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    short = {k: report[k] for k in ("judge", "unscored", "all", "by_type")}
    sys.stdout.write(json.dumps(short, indent=1) + "\n")


if __name__ == "__main__":
    main()
