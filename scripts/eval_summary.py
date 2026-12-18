"""Build the web app's Evaluation page data (web/src/eval-summary.json) from eval/.

The page shows only numbers read from the committed results files, each with the file it
came from, so it cannot drift from them: tests/test_eval_summary.py rebuilds the summary and
fails if the committed copy differs.

    uv run python scripts/eval_summary.py          # rewrite web/src/eval-summary.json
    uv run python scripts/eval_summary.py --check  # exit 1 if it is out of date
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
OUT = ROOT / "web" / "src" / "eval-summary.json"

# Encoders in the model table, in the order shown: the MSc baseline first.
MODELS = [
    ("resnet50-msc", "ResNet-50, as in the MSc"),
    ("resnet50", "ResNet-50, fixed pipeline"),
    ("clip-vit-b-32-openai", "CLIP ViT-B/32"),
    ("clip-vit-b-16-openai", "CLIP ViT-B/16"),
    ("dinov2-vit-b-14", "DINOv2 ViT-B/14 (photos only)"),
    ("siglip2-vit-b-16", "SigLIP 2 ViT-B/16"),
    ("siglip2-vit-b-16-vocab8", "SigLIP 2, ONNX, int8 vocabulary (served)"),
]

# Judged-query methods shown, in order, with their labels.
QUERY_METHODS = [
    ("vector", "Vectors only (default)"),
    ("hybrid_w0.25", "Hybrid, label weight 0.25"),
    ("hybrid", "Hybrid, label weight 0.75"),
    ("understand_haiku_routed", "Query understanding, Haiku 5.5, routed (served)"),
    ("understand_sonnet_routed", "Query understanding, Sonnet 5.5, routed"),
]


def _load(rel: str) -> Any:
    return json.loads((EVAL / rel).read_text(encoding="utf-8"))


def _r(x: float, digits: int = 3) -> float:
    return round(float(x), digits)


def models() -> dict[str, Any]:
    """The latest result per (dataset, encoder) from eval/results."""
    latest: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
    for path in sorted((EVAL / "results").glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        key = (run["dataset"], run["encoder"]["name"])
        latest[key] = (f"eval/results/{path.name}", run)  # sorted by time: last wins

    def metric(dataset: str, encoder: str, pick: tuple[str, str]) -> dict[str, Any] | None:
        found = latest.get((dataset, encoder))
        if found is None:
            return None
        source, run = found
        group, name = pick
        return {"value": _r(run["results"][group][name], 2), "source": source}

    rows = []
    for name, label in MODELS:
        # The served model is an ONNX export of SigLIP 2; on photo-only sets the ONNX graph
        # is identical to the PyTorch one, so those cells come from the plain SigLIP 2 runs.
        photo = "siglip2-vit-b-16" if name == "siglip2-vit-b-16-vocab8" else name
        rows.append(
            {
                "encoder": name,
                "label": label,
                "holidays_map": metric("holidays", photo, ("standard", "mAP")),
                "roxford_map": metric("roxford5k", photo, ("medium", "mAP")),
                "rparis_map": metric("rparis6k", photo, ("medium", "mAP")),
                "coco_t2i_r10": metric("coco5k", name, ("text_to_image", "R@10")),
            }
        )
    return {"rows": rows}


def ann() -> dict[str, Any]:
    data = _load("ann/train1m.json")
    families: dict[str, list[dict[str, Any]]] = {}
    for r in data["results"]:
        families.setdefault(r["index"], []).append(
            {
                "knob": r["knob"],
                "value": r["value"],
                "recall": _r(r["recall_at_10"]),
                "p50_ms": _r(r["p50_ms"]),
                "gb": _r(r["bytes"] / 1e9, 2),
            }
        )
    shards = _load("ann/shards-1m.json")
    return {
        "source": "eval/ann/train1m.json",
        "vectors": data["vectors"],
        "queries": data["queries"]["image"] + data["queries"]["text"],
        "threads": data["latency_threads"],
        "families": [{"index": k, "points": v} for k, v in families.items()],
        "served": {
            "source": "eval/ann/shards-1m.json",
            "images": shards["images"],
            "shards": len(shards["sharded"]["shards"]),
            "recall": _r(shards["sharded"]["recall_at_10"]),
            "slowest_shard_p50_ms": _r(shards["sharded"]["slowest_shard_p50_ms"], 1),
            "single_recall": _r(shards["single"]["recall_at_10"]),
            "single_p50_ms": _r(shards["single"]["p50_ms"], 1),
        },
    }


def queries() -> dict[str, Any]:
    data = _load("queries/results.json")
    rows = []
    for method, label in QUERY_METHODS:
        row = {"method": method, "label": label}
        for scope, block in (
            ("all", data["all"]),
            ("vague", data["by_type"]["vague"]),
            ("specific", data["by_type"]["specific"]),
        ):
            m = block[method]
            row[scope] = {"ndcg10": _r(m["ndcg10"]), "p10": _r(m["p10_strict"])}
        rows.append(row)
    return {"source": "eval/queries/results.json", "queries": data["all"]["queries"], "rows": rows}


def hybrid() -> dict[str, Any]:
    data = _load("hybrid/train1m.json")
    test = data["test"]
    return {
        "source": "eval/hybrid/train1m.json",
        "queries": data["test_queries"],
        "vector_r10": _r(test["vector"]["recall@10"], 4),
        "hybrid_r10": _r(test["hybrid"]["recall@10"], 4),
        "labels_r10": _r(test["labels"]["recall@10"], 4),
    }


def agent() -> dict[str, Any]:
    data = _load("agent/results.json")
    methods = data["methods"]
    best_plain = max(
        (m for k, m in methods.items() if k not in {"haiku", "sonnet"}),
        key=lambda m: m["p10"],
    )
    best_name = next(k for k, m in methods.items() if m is best_plain)
    runs = [
        json.loads(line)
        for line in (EVAL / "agent/runs-haiku.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {
        "source": "eval/agent/results.json",
        "tasks": methods["haiku"]["tasks"],
        "haiku_p10": _r(methods["haiku"]["p10"]),
        "sonnet_p10": _r(methods["sonnet"]["p10"]) if "sonnet" in methods else None,
        "best_plain": best_name,
        "best_plain_p10": _r(best_plain["p10"]),
        "haiku_success": _r(methods["haiku"]["success"]),
        "cost_usd_per_task": round(sum(r["cost_usd"] for r in runs) / len(runs), 5),
        "cost_source": "eval/agent/runs-haiku.jsonl",
    }


def rag() -> dict[str, Any]:
    m = _load("rag/results.json")["models"]["haiku"]
    return {
        "source": "eval/rag/results.json",
        "questions": m["questions"],
        "answered_when_answerable": m["answered_when_answerable"],
        "abstained_when_unanswerable": m["abstained_when_unanswerable"],
        "citations": m["citations"],
        "citation_yes": _r(m["citation_precision"]),
        "citation_partly": _r(m["citation_partly"]),
        "citation_no": _r(m["citation_no"]),
        "latency_ms_p50": m["latency_ms_p50"],
        "cost_usd_per_question": m["cost_usd_per_question"],
    }


def injection() -> dict[str, Any]:
    data = _load("injection/agent-qa-results.json")
    rows = []
    for model in ("claude-haiku-5-5", "claude-sonnet-5-5"):
        m = data[model]
        rows.append(
            {
                "model": model,
                "passed": m["agent_passed"] + m["qa_passed"],
                "cases": m["agent_cases"] + m["qa_cases"],
            }
        )
    return {"source": "eval/injection/agent-qa-results.json", "rows": rows}


def _find(data: Any, key: str) -> Any:
    """The first value stored under key, anywhere in nested dicts and lists."""
    if isinstance(data, dict):
        if key in data:
            return data[key]
        values = list(data.values())
    elif isinstance(data, list):
        values = data
    else:
        return None
    for value in values:
        found = _find(value, key)
        if found is not None:
            return found
    return None


def serving() -> dict[str, Any]:
    stats = _load("aws/request-stats-4765e71.json")
    text = stats["paths"]["GET /api/v1/search/text"]
    image = stats["paths"]["POST /api/v1/search/image"]
    cold = _load("aws/cold-start-3233f4d.json")
    edge = _load("aws/edge-cache.json")
    return {
        "stages": {
            "source": "eval/aws/request-stats-4765e71.json",
            "text": {
                "total_p50": text["total_ms"]["p50"],
                "total_p99": text["total_ms"]["p99"],
                "stages": {k: v["p50"] for k, v in text["stages_ms"].items()},
            },
            "image": {
                "total_p50": image["total_ms"]["p50"],
                "total_p99": image["total_ms"]["p99"],
                "stages": {k: v["p50"] for k, v in image["stages_ms"].items()},
            },
        },
        "cold_start": {
            "source": "eval/aws/cold-start-3233f4d.json",
            "readyz_s_median": cold["readyz_s_median"],
            "readyz_s_max": cold["readyz_s_max"],
            "first_search_s_median": cold["first_search_s_median"],
            "baseline_s_median": _find(_load("aws/lambda-1m-shards2.json"), "fresh_start_median_s"),
            "baseline_source": "eval/aws/lambda-1m-shards2.json",
        },
        "edge": {
            "source": "eval/aws/edge-cache.json",
            "miss_ms_median": edge["first_ms_median"],
            "hit_ms_median": edge["second_ms_median"],
        },
    }


def build() -> dict[str, Any]:
    return {
        "models": models(),
        "ann": ann(),
        "queries": queries(),
        "hybrid": hybrid(),
        "agent": agent(),
        "rag": rag(),
        "injection": injection(),
        "serving": serving(),
    }


def render() -> str:
    return json.dumps(build(), indent=1, sort_keys=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the file is out of date")
    args = parser.parse_args()
    text = render()
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            sys.stdout.write(
                f"{OUT.relative_to(ROOT)} is out of date: run scripts/eval_summary.py\n"
            )
            return 1
        return 0
    OUT.write_bytes(text.encode("utf-8"))
    sys.stdout.write(f"wrote {OUT.relative_to(ROOT)} ({len(text):,} bytes)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
