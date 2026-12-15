"""Evaluate the conversational search agent on scripted multi-turn tasks.

uv run python scripts/agent_eval.py run claude-haiku-5-5 data/train1m
uv run python scripts/agent_eval.py run claude-sonnet-5-5 data/train1m
uv run python scripts/agent_eval.py baselines data/train1m
uv run python scripts/agent_eval.py pairs eval/agent/pairs-1.jsonl
uv run python scripts/judge.py submit eval/agent/pairs-1.jsonl data/train1m \\
    data/openimages/train/large --judges haiku
uv run python scripts/judge.py collect eval/agent/pairs-1.jsonl
uv run python scripts/agent_eval.py score

Each task in eval/agent/tasks.jsonl is a scripted conversation (the person's messages, in
order) and a criterion that the photos shown at the end must meet ("a dog on a beach at
sunset"). `run` plays each conversation through the agent against the local collection: the
agent's reply and the photos it showed are added to the conversation before the next
message, as the web page would. `baselines` searches each task without an agent, two ways:
the last message alone, and every message joined into one query. `pairs` lists the final
top-10 photos of every method not judged yet; scripts/judge.py grades each one 0/1/2 against
the task's criterion (the same Haiku judge and rubric as the query set). `score` reports per
method: precision@10 (share graded 2), success (precision@10 of at least 0.6), per task type,
and the agent's tool calls, fallbacks, cost and latency.

Billed: the agent runs (about 2-3 model calls per message) and the judging.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "agent"
TASKS = OUT / "tasks.jsonl"
TAGS = {"claude-haiku-5-5": "haiku", "claude-sonnet-5-5": "sonnet"}
TOP = 10
SUCCESS = 0.6


def log(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def read_tasks() -> list[dict[str, Any]]:
    return read_jsonl(TASKS)


def runs_path(method: str) -> Path:
    return OUT / f"runs-{method}.jsonl"


def service(corpus: Path) -> Any:
    from imgsearch.config import Settings, make_encoders
    from imgsearch.corpus import CorpusPaths
    from imgsearch.search import SearchService

    image_encoder, text_encoder = make_encoders(Settings())
    return SearchService(CorpusPaths(corpus), image_encoder, text_encoder)


def run(model: str, corpus: Path, only: list[str]) -> None:
    from judge import client  # scripts/judge.py: reads the key from .env

    from imgsearch.agent import SearchAgent, Turn

    path = runs_path(TAGS[model])
    done = {r["id"] for r in read_jsonl(path)}
    agent = SearchAgent(client(), service(corpus), model=model, timeout_seconds=60)
    for task in read_tasks():
        if task["id"] in done or (only and task["id"] not in only):
            continue
        turns: list[Turn] = []
        rows: list[dict[str, Any]] = []
        for message in task["turns"]:
            turns.append(Turn(role="user", content=message))
            reply = agent.reply(turns)
            ids = [h.id for h in reply.hits]
            turns.append(Turn(role="assistant", content=reply.text, results=ids))
            rows.append(
                {
                    "user": message,
                    "reply": reply.text,
                    "results": ids,
                    "source": reply.source,
                    "error": reply.error,
                    "tool_calls": [
                        {"name": c.name, "input": c.input, "error": c.error, "found": c.found}
                        for c in reply.tool_calls
                    ],
                    "model_calls": reply.model_calls,
                    "latency_ms": round(reply.latency_ms, 1),
                    "usage": reply.usage,
                    "cost_usd": round(reply.cost_usd, 6),
                }
            )
        record = {
            "id": task["id"],
            "method": TAGS[model],
            "model": model,
            "final": rows[-1]["results"][:TOP],
            "cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
            "turns": rows,
        }
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record) + "\n")
        calls = [c["name"] for r in rows for c in r["tool_calls"]]
        log(f"{task['id']} ${record['cost_usd']:.4f} {calls} {[r['error'] for r in rows]}")


def baselines(corpus: Path) -> None:
    svc = service(corpus)

    def last(task: dict[str, Any]) -> str:
        return str(task["turns"][-1])

    def joined(task: dict[str, Any]) -> str:
        return ". ".join(str(t) for t in task["turns"])

    for method, text_of in (("last", last), ("joined", joined)):
        with runs_path(method).open("w", encoding="utf-8", newline="\n") as f:
            for task in read_tasks():
                query = text_of(task)
                ids = [h.id for h in svc.search_by_text(query, k=TOP).hits]
                f.write(
                    json.dumps({"id": task["id"], "method": method, "query": query, "final": ids})
                    + "\n"
                )
        log(f"{method} -> {runs_path(method)}")


def judged() -> dict[str, int | None]:
    grades: dict[str, int | None] = {}
    for path in sorted(OUT.glob("*-judgements.jsonl")):
        for row in read_jsonl(path):
            grades[row["pair"]] = row.get("grade")
    return grades


def methods() -> list[str]:
    return sorted(p.stem.removeprefix("runs-") for p in OUT.glob("runs-*.jsonl"))


def pairs(out: Path) -> None:
    criteria = {t["id"]: t["criterion"] for t in read_tasks()}
    seen = set(judged())
    new: dict[str, dict[str, Any]] = {}
    for method in methods():
        for row in read_jsonl(runs_path(method)):
            for image in row["final"]:
                pair = f"{row['id']}-{image}"
                if pair not in seen:
                    new[pair] = {
                        "pair": pair,
                        "query": row["id"],
                        "image": image,
                        "text": criteria[row["id"]],
                    }
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for pair in new.values():
            f.write(json.dumps(pair) + "\n")
    log(f"{len(new)} new pairs -> {out}")


def quantile(values: list[float], q: float) -> float:
    return statistics.quantiles(values, n=100)[int(q * 100) - 1] if len(values) > 1 else values[0]


def score() -> None:
    tasks = {t["id"]: t for t in read_tasks()}
    grades = judged()
    report: dict[str, Any] = {"top": TOP, "success_p10": SUCCESS, "methods": {}}
    for method in methods():
        rows = read_jsonl(runs_path(method))
        per_task: dict[str, float] = {}
        missing = 0
        for row in rows:
            got = [grades.get(f"{row['id']}-{i}") for i in row["final"][:TOP]]
            missing += sum(g is None for g in got)
            per_task[row["id"]] = sum(g == 2 for g in got) / TOP  # fewer than TOP photos: misses
        summary: dict[str, Any] = {
            "tasks": len(per_task),
            "unjudged": missing,
            "p10": round(statistics.mean(per_task.values()), 3),
            "success": round(statistics.mean(v >= SUCCESS for v in per_task.values()), 3),
            "by_type": {},
            "per_task": per_task,
        }
        for kind in sorted({t["type"] for t in tasks.values()}):
            mine = [v for k, v in per_task.items() if tasks[k]["type"] == kind]
            if mine:
                summary["by_type"][kind] = {
                    "tasks": len(mine),
                    "p10": round(statistics.mean(mine), 3),
                    "success": round(statistics.mean(v >= SUCCESS for v in mine), 3),
                }
        turns = [t for row in rows for t in row.get("turns", [])]
        if turns:
            latencies = [t["latency_ms"] for t in turns]
            summary["agent"] = {
                "messages": len(turns),
                "tool_calls_per_message": round(
                    statistics.mean(len(t["tool_calls"]) for t in turns), 2
                ),
                "model_calls_per_message": round(
                    statistics.mean(t["model_calls"] for t in turns), 2
                ),
                "tool_errors": sum(c["error"] is not None for t in turns for c in t["tool_calls"]),
                "fallbacks": sum(t["source"] == "fallback" for t in turns),
                "errors": sorted({t["error"] for t in turns if t["error"]}),
                "tools_used": {
                    name: sum(c["name"] == name for t in turns for c in t["tool_calls"])
                    for name in ("search_photos", "search_similar", "get_photo")
                },
                "latency_ms_p50": round(statistics.median(latencies)),
                "latency_ms_p95": round(quantile(latencies, 0.95)),
                "cost_usd_total": round(sum(r["cost_usd"] for r in rows), 4),
                "cost_usd_per_task": round(statistics.mean(r["cost_usd"] for r in rows), 5),
            }
        report["methods"][method] = summary
        log(f"{method}: P@10 {summary['p10']}, success {summary['success']}, unjudged {missing}")
    (OUT / "results.json").write_text(
        json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("model", choices=list(TAGS))
    r.add_argument("corpus", type=Path)
    r.add_argument("--tasks", default="", help="comma-separated task ids (default: all)")
    b = sub.add_parser("baselines")
    b.add_argument("corpus", type=Path)
    p = sub.add_parser("pairs")
    p.add_argument("out", type=Path)
    sub.add_parser("score")
    args = parser.parse_args()
    if args.command == "run":
        run(args.model, args.corpus, [t for t in args.tasks.split(",") if t])
    elif args.command == "baselines":
        baselines(args.corpus)
    elif args.command == "pairs":
        pairs(args.out)
    else:
        score()


if __name__ == "__main__":
    main()
