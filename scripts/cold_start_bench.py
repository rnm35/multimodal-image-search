# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Measure fresh starts of the deployed API (router and shard functions) on Lambda.

uv run python scripts/cold_start_bench.py <function-url> --out eval/aws/cold-start-<tag>.json

Each run forces new execution environments for every function (a configuration change: a
nonce in the description, cleared at the end), waits until the update is live, then times:

    readyz_s        the first GET /readyz: the router started and both shards answered
                    (the method of eval/aws/lambda-1m-shards2.json)
    search_s        the first text search after that (warm by then)

and, in a second phase per run, a visitor's path through a freshly forced start:

    first_search_s  a text search sent as the first request (no /readyz first): what someone
                    who searches straight away waits

The router's start-up record ("event": "startup", logged since 4f7c8c5) and Lambda's
REPORT lines are read back from CloudWatch for the stage times. AWS calls use the
`imgsearch` profile (or credentials in the environment); nothing here calls Claude.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

FUNCTIONS = ("imgsearch-api", "imgsearch-shard-0", "imgsearch-shard-1")
QUERY = "a red double-decker bus in London"


def log(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def session() -> Any:
    """Credentials from the environment when set (e.g. from `aws configure
    export-credentials --profile imgsearch`, for a profile that signs in through the
    browser), else the `imgsearch` profile."""
    import os

    import boto3  # pyright: ignore[reportMissingTypeStubs]

    if os.environ.get("AWS_ACCESS_KEY_ID"):
        return boto3.Session(region_name="eu-north-1")
    return boto3.Session(profile_name="imgsearch", region_name="eu-north-1")


def lambda_client() -> Any:

    return session().client("lambda")  # pyright: ignore[reportUnknownMemberType]


def force_cold(client: Any, description: str) -> None:
    for name in FUNCTIONS:
        client.update_function_configuration(FunctionName=name, Description=description)
    for name in FUNCTIONS:
        while True:
            config = client.get_function_configuration(FunctionName=name)
            if config["LastUpdateStatus"] == "Successful" and config["State"] == "Active":
                break
            if config["LastUpdateStatus"] == "Failed":
                raise RuntimeError(f"{name}: {config.get('LastUpdateStatusReason')}")
            time.sleep(1)


def timed_get(http: httpx.Client, url: str, **params: Any) -> tuple[float, int]:
    started = time.perf_counter()
    response = http.get(url, params=params)
    return time.perf_counter() - started, response.status_code


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base = args.url.rstrip("/")
    client = lambda_client()
    http = httpx.Client(timeout=180)
    runs: list[dict[str, Any]] = []
    started_at = time.time()
    try:
        for n in range(args.runs):
            run: dict[str, Any] = {}
            force_cold(client, f"cold-start bench {uuid.uuid4().hex[:8]}")
            run["readyz_s"], status = timed_get(http, f"{base}/readyz")
            run["readyz_status"] = status
            run["search_s"], _ = timed_get(http, f"{base}/api/v1/search/text", q=QUERY, k=24)
            force_cold(client, f"cold-start bench {uuid.uuid4().hex[:8]}")
            run["first_search_s"], status = timed_get(
                http, f"{base}/api/v1/search/text", q=QUERY, k=24
            )
            run["first_search_status"] = status
            runs.append({k: round(v, 2) if isinstance(v, float) else v for k, v in run.items()})
            log(f"run {n + 1}: {runs[-1]}")
    finally:
        force_cold(client, "")  # back to Terraform's (empty) description
    report: dict[str, Any] = {
        "date": time.strftime("%Y-%m-%d", time.gmtime(started_at)),
        "url": base,
        "query": QUERY,
        "runs": runs,
    }
    for key in ("readyz_s", "first_search_s", "search_s"):
        values = [r[key] for r in runs]
        report[f"{key}_median"] = round(statistics.median(values), 2)
        report[f"{key}_max"] = round(max(values), 2)
    report["startup_records"] = startup_records(started_at)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    log(json.dumps({k: v for k, v in report.items() if k.endswith(("_median", "_max"))}))


def startup_records(since: float) -> list[dict[str, Any]]:
    """The router's start-up stage records logged during the bench."""

    logs: Any = session().client("logs")  # pyright: ignore[reportUnknownMemberType]
    records: list[dict[str, Any]] = []
    kwargs: dict[str, Any] = {
        "logGroupName": "/aws/lambda/imgsearch-api",
        "startTime": int(since * 1000),
        "filterPattern": '"\\"event\\": \\"startup\\""',
    }
    while True:
        page = logs.filter_log_events(**kwargs)
        for event in page["events"]:
            text = event["message"]
            try:
                records.append(json.loads(text[text.index("{") :]))
            except ValueError:
                continue
        if "nextToken" not in page:
            return records
        kwargs["nextToken"] = page["nextToken"]


if __name__ == "__main__":
    main()
