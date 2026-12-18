"""Compute cost per 1,000 warm searches from measured timings and the functions' memory.

Reads the request timings measured on Lambda (eval/aws/request-stats-4765e71.json), the
memory of the router and the shards (eval/aws/lambda-1m-shards2.json) and the list prices
recorded with the ARM comparison (eval/aws/arm64-vs-x86.json), and writes
eval/aws/cost.json. The in-app time is used as the billed time for the router, and each
shard is charged its whole round trip from the router, an over-estimate.

    uv run python scripts/cost_estimate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AWS = ROOT / "eval" / "aws"
PER_REQUEST_USD = 0.20 / 1_000_000  # Lambda list price, every region


def main() -> int:
    stats = json.loads((AWS / "request-stats-4765e71.json").read_text(encoding="utf-8"))
    layout = json.loads((AWS / "lambda-1m-shards2.json").read_text(encoding="utf-8"))["layout"]
    price = json.loads((AWS / "arm64-vs-x86.json").read_text(encoding="utf-8"))
    per_gb_s = price["price_per_gb_s_usd"]["x86_64"]
    router_gb = layout["router"]["memory_mb"] / 1024
    shard_gbs = [s["memory_mb"] / 1024 for s in layout["shards"]]
    out: dict[str, object] = {
        "sources": [
            "eval/aws/request-stats-4765e71.json",
            "eval/aws/lambda-1m-shards2.json",
            "eval/aws/arm64-vs-x86.json",
        ],
        "price_per_gb_s_usd": per_gb_s,
        "price_per_request_usd": PER_REQUEST_USD,
        "method": "median in-app time x memory for the router; each shard charged its median "
        "round trip from the router (an over-estimate); three invocations per search",
    }
    for name, path in (("text", "GET /api/v1/search/text"), ("image", "POST /api/v1/search/image")):
        row = stats["paths"][path]
        router_s = row["total_ms"]["p50"] / 1000
        shard_s = [row["stages_ms"][f"shard{i}_call"]["p50"] / 1000 for i in range(len(shard_gbs))]
        compute = router_s * router_gb + sum(
            s * gb for s, gb in zip(shard_s, shard_gbs, strict=True)
        )
        per_search = compute * per_gb_s + (1 + len(shard_gbs)) * PER_REQUEST_USD
        out[f"{name}_search"] = {
            "router_ms": row["total_ms"]["p50"],
            "shard_call_ms": [round(s * 1000, 1) for s in shard_s],
            "gb_seconds": round(compute, 4),
            "usd_per_1000": round(per_search * 1000, 4),
        }
    path = AWS / "cost.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(json.dumps({k: v for k, v in out.items() if k.endswith("_search")}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
