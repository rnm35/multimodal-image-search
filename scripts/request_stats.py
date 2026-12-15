# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Latency per endpoint and per stage from the API's request log records on Lambda.

uv run python scripts/request_stats.py --hours 24 [--since 2026-12-15T21:50] [--out FILE]

The API logs one JSON line per /api request (`"event": "request"`: path, status, total ms
and stage timings; never the query). This reads them back from CloudWatch and reports
p50/p90/p99 for each path and each of its stages. AWS calls use the `imgsearch` profile,
or credentials in the environment (see scripts/cold_start_bench.py).
"""

from __future__ import annotations

import argparse
import calendar
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from cold_start_bench import session

LOG_GROUP = "/aws/lambda/imgsearch-api"


def records(since: float, until: float) -> list[dict[str, Any]]:
    logs: Any = session().client("logs")
    out: list[dict[str, Any]] = []
    kwargs: dict[str, Any] = {
        "logGroupName": LOG_GROUP,
        "startTime": int(since * 1000),
        "endTime": int(until * 1000),
        "filterPattern": '"\\"event\\": \\"request\\""',
    }
    while True:
        page = logs.filter_log_events(**kwargs)
        for event in page["events"]:
            text = event["message"]
            try:
                record = json.loads(text[text.index("{") :])
            except ValueError:
                continue
            if record.get("event") == "request":
                out.append(record)
        if "nextToken" not in page:
            return out
        kwargs["nextToken"] = page["nextToken"]


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    rank = max(1, min(len(ordered), math.ceil(q / 100 * len(ordered))))
    return round(ordered[rank - 1], 1)


def summarise(values: list[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p99": percentile(values, 99),
    }


def report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_path[f"{row['method']} {row['path']}"].append(row)
    out: dict[str, Any] = {}
    for path, group in sorted(by_path.items(), key=lambda item: -len(item[1])):
        ok = [r for r in group if r["status"] < 400]
        stages: dict[str, list[float]] = defaultdict(list)
        for r in ok:
            for name, ms in r["stages"].items():
                stages[name].append(float(ms))
        out[path] = {
            "requests": len(group),
            "errors": len(group) - len(ok),
            "total_ms": summarise([float(r["ms"]) for r in ok]) if ok else None,
            "stages_ms": {name: summarise(v) for name, v in sorted(stages.items())},
        }
    return out


def utc(text: str) -> float:
    return calendar.timegm(time.strptime(text, "%Y-%m-%dT%H:%M"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--since", help="UTC start, e.g. 2026-12-15T21:50 (overrides --hours)")
    parser.add_argument("--until", help="UTC end (default: now)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    until = utc(args.until) if args.until else time.time()
    since = utc(args.since) if args.since else until - args.hours * 3600
    rows = records(since, until)
    result = {
        "from": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(since)),
        "to": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(until)),
        "requests": len(rows),
        "paths": report(rows),
    }
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
