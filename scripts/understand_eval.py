"""Measure LLM query understanding on the labelled query set.

uv run python scripts/understand_eval.py plans claude-haiku-5-5
uv run python scripts/understand_eval.py plans claude-sonnet-5-5
uv run python scripts/understand_eval.py pool data/train1m eval/judge/pool.json \\
    eval/judge/understand.jsonl

`plans` asks a model to rewrite every one of the 240 queries (router off, so every query has
a plan) and saves each plan with its latency, tokens and cost to
eval/understand/plans-<model>.jsonl; queries already planned are skipped. `pool` searches
with the plans and adds, per model, two methods to the judging pool: `understand_<model>`
(every query rewritten) and `understand_<model>_routed` (only the queries the router sends
to the model; the rest searched as typed). It lists the pairs not judged yet, for
scripts/judge.py submit, and scripts/query_eval.py then scores every method.

Billed: about 240 short requests per model (cents with Haiku). The API key is read from
`.env`, as in scripts/judge.py.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from judge import DEPTH, client, read_queries  # scripts/judge.py

from imgsearch.understand import QueryPlan, QueryUnderstander, route

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "understand"
TAGS = {"claude-haiku-5-5": "haiku", "claude-sonnet-5-5": "sonnet"}


def log(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def plans_path(model: str) -> Path:
    return OUT / f"plans-{TAGS[model]}.jsonl"


def read_plans(model: str) -> dict[str, dict[str, Any]]:
    path = plans_path(model)
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {r["id"]: r for r in rows}


def make_plans(model: str, workers: int = 6) -> None:
    understander = QueryUnderstander(client(), model=model, timeout_seconds=30, use_router=False)
    done = read_plans(model)
    todo = [q for q in read_queries() if q["id"] not in done]
    OUT.mkdir(parents=True, exist_ok=True)

    def one(q: dict[str, Any]) -> dict[str, Any]:
        u = understander.understand(q["query"])
        return {"id": q["id"], "query": q["query"], "router": route(q["query"])} | u.summary()

    with (
        ThreadPoolExecutor(workers) as pool,
        plans_path(model).open("a", encoding="utf-8", newline="\n") as f,
    ):
        for row in pool.map(one, todo):
            f.write(json.dumps(row) + "\n")
            f.flush()
    rows = list(read_plans(model).values())
    ok = [r for r in rows if r["source"] == "llm"]
    report = {
        "model": model,
        "queries": len(rows),
        "planned": len(ok),
        "fell_back": {r["id"]: r["error"] for r in rows if r["source"] != "llm"},
        "unchanged": sum(r["search_text"].lower() == r["query"].lower() for r in ok),
        "with_exclude": sum(bool(r["exclude"]) for r in ok),
        "latency_ms_p50": round(statistics.median(r["latency_ms"] for r in rows), 1),
        "latency_ms_p95": round(statistics.quantiles([r["latency_ms"] for r in rows], n=20)[18], 1),
        "cache_read_share": round(sum(r["usage"].get("cache_read", 0) > 0 for r in ok) / len(ok), 3)
        if ok
        else None,
        "usd_total": round(sum(r["cost_usd"] for r in rows), 5),
        "usd_per_1k_queries": round(sum(r["cost_usd"] for r in rows) / len(rows) * 1000, 4),
    }
    (OUT / f"plans-{TAGS[model]}-summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


def extend_pool(corpus: Path, pool_path: Path, out: Path) -> None:
    from imgsearch.config import Settings, make_encoders
    from imgsearch.corpus import CorpusPaths
    from imgsearch.search import SearchService

    image_encoder, text_encoder = make_encoders(Settings())
    service = SearchService(CorpusPaths(corpus), image_encoder, text_encoder)
    report = json.loads(pool_path.read_text(encoding="utf-8"))
    judged = {(q, i) for q, p in report["queries"].items() for i in p["pool"]}
    queries = read_queries()
    new_pairs: list[dict[str, Any]] = []
    for model, tag in TAGS.items():
        plans = read_plans(model)
        if len(plans) < len(queries):
            log(f"skipping {model}: {len(plans)} of {len(queries)} queries planned")
            continue
        for q in queries:
            entry = report["queries"][q["id"]]
            plan = plans[q["id"]]
            if plan["source"] == "llm":
                checked = QueryPlan(search_text=plan["search_text"], exclude=plan["exclude"])
                ids = [
                    h.id
                    for h in service.search_by_text(
                        checked.search_text, k=DEPTH, exclude=checked.exclude
                    ).hits
                ]
            else:
                ids = entry["vector"]
            entry[f"understand_{tag}"] = ids
            entry[f"understand_{tag}_routed"] = ids if plan["router"] else entry["vector"]
            pool_ids = set(entry["pool"]) | set(ids)
            new_pairs.extend(
                {"pair": f"{q['id']}-{i}", "query": q["id"], "image": i}
                for i in sorted(pool_ids - set(entry["pool"]))
                if (q["id"], i) not in judged
            )
            judged |= {(q["id"], i) for i in pool_ids}
            entry["pool"] = sorted(pool_ids)
        report["methods"][f"understand_{tag}"] = f"query rewritten by {model}, every query"
        report["methods"][f"understand_{tag}_routed"] = (
            f"query rewritten by {model} when the router sends it; otherwise as typed"
        )
    report["pairs"] = sum(len(p["pool"]) for p in report["queries"].values())
    pool_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for pair in new_pairs:
            f.write(json.dumps(pair) + "\n")
    log(f"{len(new_pairs)} new pairs -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plans")
    p.add_argument("model", choices=list(TAGS))
    o = sub.add_parser("pool")
    o.add_argument("corpus", type=Path)
    o.add_argument("pool", type=Path)
    o.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "plans":
        make_plans(args.model)
    else:
        extend_pool(args.corpus, args.pool, args.out)


if __name__ == "__main__":
    main()
