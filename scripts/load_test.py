"""Run the Locust load test at several levels of concurrency and collect the results.

uv run python scripts/load_test.py --host http://127.0.0.1:8000 --users 1 2 4 8 16 \
    --seconds 60 --out eval/load/pc.json

For each user class (text, image, mixed) and each number of users: a warm-up of 10 s that
is not counted, then a headless Locust run of --seconds. Reports requests per second,
failures, and p50/p90/p99 per request type, from Locust's CSV statistics.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

CLASSES = {"text": "TextUser", "image": "ImageUser", "mixed": "MixedUser"}


def locust(host: str, cls: str, users: int, seconds: int, csv_prefix: Path | None) -> None:
    command = [
        sys.executable, "-m", "locust", "-f", "loadtest/locustfile.py", "--host", host,
        "--headless", "-u", str(users), "-r", str(users), "-t", f"{seconds}s",
        "--only-summary", "--loglevel", "WARNING", cls,
    ]  # fmt: skip
    if csv_prefix is not None:
        command += ["--csv", str(csv_prefix)]
    subprocess.run(command, check=False, capture_output=True)  # noqa: S603 - fixed argv


def read_stats(prefix: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with Path(f"{prefix}_stats.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["Name"]
            n = int(row["Request Count"])
            out[name] = {
                "requests": n,
                "failures": int(row["Failure Count"]),
                "rps": round(float(row["Requests/s"]), 2),
                "p50_ms": float(row["50%"] or 0),
                "p90_ms": float(row["90%"] or 0),
                "p99_ms": float(row["99%"] or 0),
                "max_ms": round(float(row["Max Response Time"] or 0), 1),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--users", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--classes", nargs="+", default=list(CLASSES), choices=list(CLASSES))
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results: dict[str, Any] = {
        "date": time.strftime("%Y-%m-%d"),
        "host": args.host,
        "seconds": args.seconds,
        "levels": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name in args.classes:
            for users in args.users:
                locust(args.host, CLASSES[name], users, 10, None)  # warm-up, not counted
                prefix = Path(tmp) / f"{name}-{users}"
                locust(args.host, CLASSES[name], users, args.seconds, prefix)
                stats = read_stats(prefix)
                results["levels"][f"{name}/{users}"] = stats
                agg = stats.get("Aggregated", {})
                sys.stderr.write(
                    f"{name:6} users={users:3} rps={agg.get('rps')} p50={agg.get('p50_ms')} "
                    f"p99={agg.get('p99_ms')} failures={agg.get('failures')}\n"
                )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
