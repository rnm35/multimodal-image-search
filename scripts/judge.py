"""Relevance judgements for the labelled query set (eval/queries), by a vision model.

uv run python scripts/judge.py pool data/train1m eval/judge/pool.json
uv run python scripts/judge.py pilot eval/judge/pool.json eval/judge/pilot.jsonl
uv run python scripts/judge.py estimate eval/judge/pilot.jsonl data/train1m \\
    data/openimages/train/large

uv run python scripts/judge.py submit eval/judge/pilot.jsonl data/train1m \\
    data/openimages/train/large
uv run python scripts/judge.py collect eval/judge/pilot.jsonl
uv run python scripts/judge.py pairs eval/judge/pool.json eval/judge/full.jsonl
uv run python scripts/judge.py submit eval/judge/full.jsonl data/train1m \\
    data/openimages/train/large --judges haiku
uv run python scripts/judge.py collect eval/judge/full.jsonl
uv run python scripts/judge.py variants data/train1m eval/judge/pool.json \\
    eval/judge/variants.jsonl
uv run python scripts/judge.py agree eval/judge/pilot.jsonl eval/judge/hand-grades.jsonl
uv run python scripts/judge.py review eval/judge/pilot.jsonl eval/judge/hand-grades.jsonl \\
    data/train1m data/openimages/train/large
uv run python scripts/judge.py page eval/judge/pilot.jsonl data/train1m \\
    data/openimages/train/large

`pool` runs every query through each method compared (vector search alone and hybrid
search), keeps each one's top 20, and records the union per query: the photos to judge.
`pilot` draws 300 of the pooled pairs, half from vague queries and half from specific ones,
for choosing a judge. `estimate` builds the exact requests for some pilot pairs, counts their
tokens with the API's free counting endpoint for each candidate judge, and prices the pilot
and the full set at Message Batches prices. It sends no billed request. `submit` sends
every pair to every candidate judge in one Message Batch (billed) and records its id;
`collect` waits for it, saves each judgement with its token usage, and reports the cost.
`agree` compares each judge with the hand grades: exact
agreement, Cohen's kappa (unweighted and quadratic-weighted), kappa on the two cut points
(grade 2 vs below: strict relevance; grade 1 or 2 vs 0: lenient relevance), a bootstrap
interval, and the confusion matrix, overall and per query type. `page` writes a local HTML
page for grading the same pairs by hand, blind to the judges. `review` writes a page of the
pairs where any judge disagreed with the hand grade, with every judge's grade and reason, for
an adjudication pass: keep or change the hand grade, and note any rubric or query problem.

Each request: the rubric (eval/queries/rubric.md, below its `---` line) as a cached system
prompt; the photo's 512 px copy and the query as the user turn; a JSON schema for the answer
({"grade": 0|1|2, "reason": "..."}); low effort, and thinking off where the model allows.

The API key is read from `.env` (ANTHROPIC_API_KEY=...), which git ignores.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import anthropic

from imgsearch.eval.agreement import cohen_kappa

ROOT = Path(__file__).resolve().parent.parent
QUERIES = ROOT / "eval" / "queries" / "queries.jsonl"
RUBRIC = ROOT / "eval" / "queries" / "rubric.md"
DEPTH = 20
PILOT_PAIRS = 300

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "grade": {"type": "integer", "enum": [0, 1, 2]},
        "reason": {"type": "string"},
    },
    "required": ["grade", "reason"],
    "additionalProperties": False,
}

# Batch prices in USD per million tokens (half the standard price): input, output, cache
# read, 5-minute cache write. Haiku 5.5's prices hold for prompts of 100K tokens or fewer.
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-haiku-5-5": (0.05, 0.25, 0.005, 0.0625),
    "claude-sonnet-5-5": (1.0, 5.0, 0.05, 1.25),
    "claude-opus-5-5": (2.0, 10.0, 0.10, 2.5),
}
# Per-model settings: thinking off where the model allows it, low effort everywhere.
# Claude Opus 5.5 cannot turn thinking off; low effort keeps it short.
SETTINGS: dict[str, dict[str, Any]] = {
    "claude-haiku-5-5": {"thinking": {"type": "disabled"}, "max_tokens": 1024},
    "claude-sonnet-5-5": {"thinking": {"type": "between_tools"}, "max_tokens": 1024},
    "claude-opus-5-5": {"max_tokens": 4096},
}
# Expected output tokens per judgement (the JSON answer), plus thinking for Opus: guesses
# until the pilot measures them.
OUTPUT_TOKENS = {"claude-haiku-5-5": 60, "claude-sonnet-5-5": 60, "claude-opus-5-5": 260}


def log(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def read_queries() -> list[dict[str, Any]]:
    with QUERIES.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def rubric() -> str:
    text = RUBRIC.read_text(encoding="utf-8")
    return text.split("\n---\n", 1)[1].strip()


def client() -> anthropic.Anthropic:
    env = ROOT / ".env"
    key = next(
        (
            line.split("=", 1)[1].strip().strip("\"'")
            for line in env.read_text(encoding="utf-8").splitlines()
            if line.startswith("ANTHROPIC_API_KEY=")
        ),
        None,
    )
    if not key:
        raise SystemExit("no ANTHROPIC_API_KEY line in .env")
    return anthropic.Anthropic(api_key=key)


def pool(corpus: Path, out: Path) -> None:
    from imgsearch.config import Settings, make_encoders
    from imgsearch.corpus import CorpusPaths
    from imgsearch.search import LABEL_WEIGHT, SearchService

    image_encoder, text_encoder = make_encoders(Settings())
    service = SearchService(CorpusPaths(corpus), image_encoder, text_encoder)
    pooled: dict[str, Any] = {}
    for q in read_queries():
        vector = [h.id for h in service.search_by_text(q["query"], k=DEPTH).hits]
        hybrid = [h.id for h in service.search_by_text(q["query"], k=DEPTH, hybrid=True).hits]
        pooled[q["id"]] = {
            "vector": vector,
            "hybrid": hybrid,
            "pool": sorted(set(vector) | set(hybrid)),
        }
    sizes = [len(p["pool"]) for p in pooled.values()]
    report = {
        "depth": DEPTH,
        "methods": {"vector": "text search", "hybrid": f"label weight {LABEL_WEIGHT}"},
        "index_versions": service.versions,
        "labels": service.labels.source if service.labels else None,
        "pairs": sum(sizes),
        "queries": pooled,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    log(f"{sum(sizes):,} pairs; {statistics.mean(sizes):.1f} photos per query (max {max(sizes)})")


VARIANTS: dict[str, tuple[str, float]] = {
    "hybrid_w0.25": ("hybrid", 0.25),
    "hybrid_w0.5": ("hybrid", 0.5),
    "rerank_w0.25": ("rerank", 0.25),
    "rerank_w0.5": ("rerank", 0.5),
    "rerank_w0.75": ("rerank", 0.75),
}


def variants(corpus: Path, pool_path: Path, out: Path) -> None:
    """Add the label-weight and rerank variants to the pool, and list the pairs not yet
    judged. `hybrid` fuses the vector and label top 100s; `rerank` lets labels only reorder
    the vector top 100 (labels outside it are dropped), so it can promote but never add."""
    import numpy as np

    from imgsearch.config import Settings, make_encoders
    from imgsearch.corpus import CorpusPaths
    from imgsearch.search import HYBRID_CANDIDATES, LABEL_WEIGHT, SearchService, fuse

    image_encoder, text_encoder = make_encoders(Settings())
    service = SearchService(CorpusPaths(corpus), image_encoder, text_encoder)
    labels = service.labels
    if labels is None:
        raise SystemExit("this corpus has no label index")
    report = json.loads(pool_path.read_text(encoding="utf-8"))
    judged = {(q, i) for q, p in report["queries"].items() for i in p["pool"]}
    new_pairs: list[dict[str, Any]] = []
    mismatched = 0
    for q in read_queries():
        entry = report["queries"][q["id"]]
        v = np.array(
            [h.id for h in service.search_by_text(q["query"], k=HYBRID_CANDIDATES).hits],
            dtype=np.int64,
        )
        lab = labels.search(q["query"], HYBRID_CANDIDATES).ids
        check, _ = fuse([v, lab], [1.0, LABEL_WEIGHT], DEPTH)
        mismatched += check.tolist() != entry["hybrid"]
        for name, (method, weight) in VARIANTS.items():
            other = lab if method == "hybrid" else lab[np.isin(lab, v)]
            ids, _ = fuse([v, other], [1.0, weight], DEPTH)
            entry[name] = ids.tolist()
        pool_ids = set(entry["pool"]).union(*(entry[n] for n in VARIANTS))
        for i in sorted(pool_ids - set(entry["pool"])):
            if (q["id"], i) not in judged:
                new_pairs.append({"pair": f"{q['id']}-{i}", "query": q["id"], "image": i})
        entry["pool"] = sorted(pool_ids)
    report["methods"].update({n: f"{m}, label weight {w}" for n, (m, w) in VARIANTS.items()})
    report["pairs"] = sum(len(p["pool"]) for p in report["queries"].values())
    pool_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for pair in new_pairs:
            f.write(json.dumps(pair) + "\n")
    log(f"{len(new_pairs)} new pairs -> {out}; hybrid recomputed differently for {mismatched}")


def pilot(pool_path: Path, out: Path, seed: int = 0) -> None:
    pooled = json.loads(pool_path.read_text(encoding="utf-8"))["queries"]
    by_type: dict[str, list[tuple[str, int]]] = {"vague": [], "specific": []}
    for q in read_queries():
        by_type[q["type"]].extend((q["id"], i) for i in pooled[q["id"]]["pool"])
    rng = random.Random(seed)  # noqa: S311 - a reproducible sample, not a secret
    chosen = [p for pairs in by_type.values() for p in rng.sample(pairs, PILOT_PAIRS // 2)]
    rng.shuffle(chosen)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for query_id, image_id in chosen:
            f.write(
                json.dumps({"pair": f"{query_id}-{image_id}", "query": query_id, "image": image_id})
                + "\n"
            )
    log(f"{len(chosen)} pairs from {len({q for q, _ in chosen})} queries -> {out}")


def photo_path(corpus: Path, large: Path, image_id: int) -> Path:
    from imgsearch.metadata import MetadataStore

    record = MetadataStore(corpus / "metadata.sqlite", read_only=True).get(image_id)
    if record is None:
        raise KeyError(image_id)
    return large / f"{Path(record.filename).stem}.webp"


def request_params(model: str, query: str, photo: Path) -> dict[str, Any]:
    image = base64.standard_b64encode(photo.read_bytes()).decode("ascii")
    settings = SETTINGS[model]
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": settings["max_tokens"],
        "system": [{"type": "text", "text": rubric(), "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/webp", "data": image},
                    },
                    {"type": "text", "text": f"Query: {query}"},
                ],
            }
        ],
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
    }
    if "thinking" in settings:
        params["thinking"] = settings["thinking"]
    return params


def estimate(pilot_path: Path, corpus: Path, large: Path, sample: int = 12) -> None:
    pairs = [json.loads(line) for line in pilot_path.read_text(encoding="utf-8").splitlines()]
    texts = {q["id"]: q["query"] for q in read_queries()}
    pool_pairs = json.loads((pilot_path.parent / "pool.json").read_text(encoding="utf-8"))["pairs"]
    api = client()
    rubric_only: dict[str, int] = {}
    report: dict[str, Any] = {"sampled_pairs": sample, "full_set_pairs": pool_pairs}
    for model in PRICES:
        counts: list[int] = []
        for pair in pairs[:sample]:
            params = request_params(
                model, texts[pair["query"]], photo_path(corpus, large, pair["image"])
            )
            counted = api.messages.count_tokens(
                model=model,
                system=params["system"],
                messages=params["messages"],
                output_config=params["output_config"],
                **({"thinking": params["thinking"]} if "thinking" in params else {}),
            )
            counts.append(counted.input_tokens)
        rubric_only[model] = api.messages.count_tokens(
            model=model,
            system=[{"type": "text", "text": rubric()}],
            messages=[{"role": "user", "content": "Query: x"}],
        ).input_tokens
        price_in, price_out, price_read, _write = PRICES[model]  # one write per batch: negligible
        mean_in = statistics.mean(counts)
        cached = rubric_only[model]
        out = OUTPUT_TOKENS[model]
        # Best case: the rubric is read from the cache; worst case: never cached.
        best = ((mean_in - cached) * price_in + cached * price_read + out * price_out) / 1e6
        worst = (mean_in * price_in + out * price_out) / 1e6
        report[model] = {
            "input_tokens_mean": round(mean_in),
            "input_tokens_range": [min(counts), max(counts)],
            "rubric_tokens": cached,
            "assumed_output_tokens": out,
            "usd_per_1k_pairs": [round(best * 1000, 3), round(worst * 1000, 3)],
            "usd_pilot": [round(best * len(pairs), 2), round(worst * len(pairs), 2)],
            "usd_full_set": [round(best * pool_pairs, 2), round(worst * pool_pairs, 2)],
            "usd_full_set_plus_30pct": [
                round(best * pool_pairs * 1.3, 2),
                round(worst * pool_pairs * 1.3, 2),
            ],
        }
    total = [sum(report[m]["usd_pilot"][i] for m in PRICES) for i in (0, 1)]
    report["usd_pilot_all_three"] = [round(total[0], 2), round(total[1], 2)]
    out_path = pilot_path.parent / "estimate.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


MODEL_TAGS = {"claude-haiku-5-5": "haiku", "claude-sonnet-5-5": "sonnet", "claude-opus-5-5": "opus"}


BATCH_BYTES = 150_000_000  # well under the API's 256 MB per batch


def submit(pairs_path: Path, corpus: Path, large: Path, judges: list[str]) -> None:
    pairs = [json.loads(line) for line in pairs_path.read_text(encoding="utf-8").splitlines()]
    texts = {q["id"]: q["query"] for q in read_queries()}
    models = {tag: model for model, tag in MODEL_TAGS.items() if tag in judges}
    chunks: list[list[dict[str, Any]]] = [[]]
    size = 0
    for pair in pairs:
        photo = photo_path(corpus, large, pair["image"])
        for tag, model in models.items():
            request = {
                "custom_id": f"{tag}-{pair['pair']}",
                # A pair may carry its own text (agent tasks judge against a criterion).
                "params": request_params(model, pair.get("text") or texts[pair["query"]], photo),
            }
            request_size = len(json.dumps(request))
            if size + request_size > BATCH_BYTES and chunks[-1]:
                chunks.append([])
                size = 0
            chunks[-1].append(request)
            size += request_size
    api = client()
    batches: list[str] = []
    for chunk in chunks:
        batch = api.messages.batches.create(requests=chunk)  # type: ignore[arg-type]
        batches.append(batch.id)
        log(f"batch {batch.id}: {len(chunk)} requests, status {batch.processing_status}")
    record = {"batches": batches, "judges": sorted(models), "requests": sum(map(len, chunks))}
    batch_file(pairs_path).write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def all_pairs(pool_path: Path, out: Path) -> None:
    pooled = json.loads(pool_path.read_text(encoding="utf-8"))["queries"]
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for q in read_queries():
            for image_id in pooled[q["id"]]["pool"]:
                pair = {"pair": f"{q['id']}-{image_id}", "query": q["id"], "image": image_id}
                f.write(json.dumps(pair) + "\n")
    log(f"{sum(len(p['pool']) for p in pooled.values())} pairs -> {out}")


def batch_file(pairs_path: Path) -> Path:
    return pairs_path.with_name(pairs_path.stem + "-batch.json")


def collect(pairs_path: Path, wait: bool = True) -> None:
    import time

    api = client()
    record = json.loads(batch_file(pairs_path).read_text(encoding="utf-8"))
    batch_ids: list[str] = record.get("batches") or [record["batch"]]
    while True:
        batches = [api.messages.batches.retrieve(b) for b in batch_ids]
        if all(b.processing_status == "ended" for b in batches) or not wait:
            break
        done = sum(b.request_counts.succeeded for b in batches)
        left = sum(b.request_counts.processing for b in batches)
        log(f"{done} done, {left} to go")
        time.sleep(60)
    if not all(b.processing_status == "ended" for b in batches):
        log("not finished")
        return
    results = [r for b in batch_ids for r in api.messages.batches.results(b)]
    rows: list[dict[str, Any]] = []
    for result in results:
        tag, pair = result.custom_id.split("-", 1)
        row: dict[str, Any] = {"pair": pair, "judge": tag, "status": result.result.type}
        if result.result.type == "succeeded":
            message = result.result.message
            usage = message.usage
            row["usage"] = {
                "input": usage.input_tokens,
                "output": usage.output_tokens,
                "cache_read": usage.cache_read_input_tokens or 0,
                "cache_write": usage.cache_creation_input_tokens or 0,
            }
            row["stop_reason"] = message.stop_reason
            text = next((b.text for b in message.content if b.type == "text"), "")
            try:
                answer = json.loads(text)
                row["grade"], row["reason"] = int(answer["grade"]), str(answer["reason"])
            except (ValueError, KeyError, TypeError):
                row["grade"], row["raw"] = None, text[:200]
        else:
            row["error"] = str(getattr(result.result, "error", ""))[:300]
        rows.append(row)
    out = pairs_path.with_name(pairs_path.stem + "-judgements.jsonl")
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for row in sorted(rows, key=lambda r: (r["judge"], r["pair"])):
            f.write(json.dumps(row) + "\n")
    report: dict[str, Any] = {}
    for model, tag in MODEL_TAGS.items():
        mine = [r for r in rows if r["judge"] == tag]
        if not mine:
            continue
        ok = [r for r in mine if r.get("grade") is not None]
        price_in, price_out, price_read, price_write = PRICES[model]
        cost = (
            sum(
                r["usage"]["input"] * price_in
                + r["usage"]["output"] * price_out
                + r["usage"]["cache_read"] * price_read
                + r["usage"]["cache_write"] * price_write
                for r in mine
                if "usage" in r
            )
            / 1e6
        )
        report[tag] = {
            "requests": len(mine),
            "graded": len(ok),
            "failed": len(mine) - len(ok),
            "grades": dict(sorted(Counter(r["grade"] for r in ok).items())),
            "output_tokens_mean": round(statistics.mean(r["usage"]["output"] for r in ok), 1)
            if ok
            else None,
            "cache_read_share": round(sum(r["usage"]["cache_read"] > 0 for r in ok) / len(ok), 3)
            if ok
            else None,
            "usd": round(cost, 4),
            "usd_per_1k_pairs": round(cost / max(len(mine), 1) * 1000, 3),
        }
    report["usd_total"] = round(sum(v["usd"] for v in report.values()), 4)
    cost_path = pairs_path.with_name(pairs_path.stem + "-cost.json")
    cost_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Grade pairs by hand</title>
<style>
 body{font:15px/1.45 system-ui,sans-serif;margin:0;background:#16181b;color:#e6e6e6}
 main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:24px;padding:20px 28px}
 .photo{display:flex;align-items:center;justify-content:center;height:72vh;background:#0e0f11;
   border-radius:8px}
 .photo img{max-width:100%;max-height:72vh;border-radius:4px}
 .query{font-size:22px;margin:14px 0 4px}
 .meta{color:#9a9ea5;font-size:13px}
 aside h2{font-size:15px;margin:0 0 8px}
 aside li{margin-bottom:6px}
 button{font:inherit;padding:10px 0;width:100%;margin:4px 0;border-radius:6px;cursor:pointer;
   border:1px solid #3a3e44;background:#22252a;color:inherit;text-align:left;padding-left:12px}
 button.on{background:#2f5fa8;border-color:#2f5fa8}
 .bar{height:4px;background:#2a2d31;border-radius:2px;margin:10px 0}
 .bar div{height:4px;background:#4b8ef0;border-radius:2px}
 .nav{display:flex;gap:8px} .nav button{text-align:center;padding-left:0}
</style></head><body><main>
<section><div class="photo"><img id="img" alt=""></div>
<div class="query" id="query"></div><div class="meta" id="meta"></div></section>
<aside>
 <h2>Grade (press 2, 1 or 0)</h2>
 <button data-g="2"><b>2</b> relevant: what the query asks for</button>
 <button data-g="1"><b>1</b> partly: main subject, a stated detail wrong or missing</button>
 <button data-g="0"><b>0</b> not relevant</button>
 <div class="nav"><button id="prev">&larr; back</button><button id="next">skip &rarr;</button></div>
 <div class="bar"><div id="done"></div></div><div class="meta" id="count"></div>
 <h2 style="margin-top:18px">Reminders (full rules: eval/queries/rubric.md)</h2>
 <ul class="meta">
  <li>Judge only what is visible. Specific queries literally; vague ones generously but
   honestly.</li>
  <li>An excluded thing present: 0. A wrong count: 1. Another breed or model: 1.</li>
  <li>A painting or toy of the thing is not the thing, unless the query allows it.</li>
  <li>Photo quality does not matter unless the query asks for it.</li>
 </ul>
 <button id="export" style="text-align:center;padding-left:0">Export my grades</button>
 <div class="meta">Grades save in this browser as you go. Export writes hand-grades.jsonl to
  your downloads folder; move it next to this page.</div>
</aside></main>
<script>
const PAIRS = __PAIRS__;
const KEY = "imgsearch-hand-grades-v1";
const grades = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = Math.max(0, PAIRS.findIndex(p => !(p.pair in grades)));
const $ = id => document.getElementById(id);
function show() {
  const p = PAIRS[i];
  $("img").src = p.src; $("query").textContent = p.text;
  $("meta").textContent = `pair ${i + 1} of ${PAIRS.length} - ${p.type} query`;
  document.querySelectorAll("[data-g]").forEach(b =>
    b.classList.toggle("on", grades[p.pair] === Number(b.dataset.g)));
  const n = Object.keys(grades).length;
  $("count").textContent = `${n} of ${PAIRS.length} graded`;
  $("done").style.width = (100 * n / PAIRS.length) + "%";
  if (PAIRS[i + 1]) new Image().src = PAIRS[i + 1].src;
}
function grade(g) {
  grades[PAIRS[i].pair] = g; localStorage.setItem(KEY, JSON.stringify(grades));
  if (i < PAIRS.length - 1) i++; show();
}
document.querySelectorAll("[data-g]").forEach(b => b.onclick = () => grade(Number(b.dataset.g)));
$("prev").onclick = () => { if (i > 0) i--; show(); };
$("next").onclick = () => { if (i < PAIRS.length - 1) i++; show(); };
document.addEventListener("keydown", e => {
  if (["0", "1", "2"].includes(e.key)) grade(Number(e.key));
  else if (e.key === "ArrowLeft") $("prev").click();
  else if (e.key === "ArrowRight") $("next").click();
});
$("export").onclick = () => {
  const lines = PAIRS.filter(p => p.pair in grades)
    .map(p => JSON.stringify({pair: p.pair, judge: "human", grade: grades[p.pair]}));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], {type: "text/plain"}));
  a.download = "hand-grades.jsonl"; a.click();
};
show();
</script></body></html>
"""


REVIEW = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Review disagreements</title>
<style>
 body{font:15px/1.45 system-ui,sans-serif;margin:0;background:#16181b;color:#e6e6e6}
 main{display:grid;grid-template-columns:minmax(0,1fr) 420px;gap:24px;padding:20px 28px}
 .photo{display:flex;align-items:center;justify-content:center;height:70vh;background:#0e0f11;
   border-radius:8px}
 .photo img{max-width:100%;max-height:70vh;border-radius:4px}
 .query{font-size:22px;margin:14px 0 4px}
 .meta{color:#9a9ea5;font-size:13px}
 h2{font-size:15px;margin:14px 0 6px}
 .judge{background:#1f2226;border-radius:6px;padding:8px 10px;margin:6px 0}
 .judge b{display:inline-block;min-width:64px}
 .g{display:inline-block;width:22px;text-align:center;border-radius:4px;background:#30343a;
   margin-right:6px}
 .yours{font-size:16px}
 button{font:inherit;padding:8px 10px;margin:3px 0;border-radius:6px;cursor:pointer;
   border:1px solid #3a3e44;background:#22252a;color:inherit}
 button.on{background:#2f5fa8;border-color:#2f5fa8}
 .row{display:flex;gap:6px;flex-wrap:wrap}
 label{display:flex;gap:6px;align-items:center;margin:4px 0}
 textarea{width:100%;box-sizing:border-box;font:inherit;background:#1f2226;color:inherit;
   border:1px solid #3a3e44;border-radius:6px;padding:6px;height:56px}
 .bar{height:4px;background:#2a2d31;border-radius:2px;margin:10px 0}
 .bar div{height:4px;background:#4b8ef0;border-radius:2px}
</style></head><body><main>
<section><div class="photo"><img id="img" alt=""></div>
<div class="query" id="query"></div><div class="meta" id="meta"></div></section>
<aside>
 <div class="yours">Your grade: <span class="g" id="yours"></span></div>
 <h2>The judges</h2><div id="judges"></div>
 <h2>Final grade (press 2, 1 or 0)</h2>
 <div class="row" id="final"></div>
 <h2>Why they differ</h2>
 <label><input type="checkbox" value="my-slip"> I misread or mis-clicked</label>
 <label><input type="checkbox" value="judges-wrong"> the judges misread the photo</label>
 <label><input type="checkbox" value="rubric-unclear"> the rubric does not settle it</label>
 <label><input type="checkbox" value="query-ambiguous"> the query can be read two ways</label>
 <label><input type="checkbox" value="rubric-disagree"> I disagree with the rubric's rule</label>
 <textarea id="note"
  placeholder="optional note: what the rubric should say, what the query means"></textarea>
 <div class="row"><button id="prev">&larr; back</button><button id="next">next &rarr;</button>
  <button id="export">Export review</button></div>
 <div class="bar"><div id="done"></div></div><div class="meta" id="count"></div>
 <div class="meta">Saved in this browser as you go. Export writes review.jsonl to your
  downloads folder; move it into eval/judge.</div>
</aside></main>
<script>
const ITEMS = __ITEMS__;
const KEY = "imgsearch-review-v1";
const saved = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = Math.max(0, ITEMS.findIndex(x => !(x.pair in saved)));
const $ = id => document.getElementById(id);
const boxes = [...document.querySelectorAll("input[type=checkbox]")];
function save(patch) {
  const x = ITEMS[i];
  saved[x.pair] = Object.assign({final: x.hand, causes: [], note: ""}, saved[x.pair], patch);
  localStorage.setItem(KEY, JSON.stringify(saved)); count();
}
function count() {
  const n = Object.keys(saved).length;
  $("count").textContent = `${n} of ${ITEMS.length} reviewed`;
  $("done").style.width = (100 * n / ITEMS.length) + "%";
}
function show() {
  const x = ITEMS[i], s = saved[x.pair] || {final: null, causes: [], note: ""};
  $("img").src = x.src; $("query").textContent = x.text;
  $("meta").textContent = `${i + 1} of ${ITEMS.length} - ${x.type} query - ${x.pair}`;
  $("yours").textContent = x.hand;
  $("judges").innerHTML = "";
  for (const j of x.judges) {
    const d = document.createElement("div"); d.className = "judge";
    const b = document.createElement("b"); b.textContent = j.judge;
    const g = document.createElement("span"); g.className = "g"; g.textContent = j.grade;
    const r = document.createElement("span"); r.textContent = j.reason;
    d.append(b, g, r); $("judges").append(d);
  }
  $("final").innerHTML = "";
  for (const g of [2, 1, 0]) {
    const b = document.createElement("button");
    b.textContent = g === x.hand ? `${g} (keep mine)` : `${g}`;
    b.classList.toggle("on", s.final === g);
    b.onclick = () => { save({final: g}); show(); };
    $("final").append(b);
  }
  boxes.forEach(c => { c.checked = s.causes.includes(c.value); });
  $("note").value = s.note;
  count();
  if (ITEMS[i + 1]) new Image().src = ITEMS[i + 1].src;
}
boxes.forEach(c => c.onchange = () =>
  save({causes: boxes.filter(b => b.checked).map(b => b.value)}));
$("note").oninput = () => save({note: $("note").value});
$("prev").onclick = () => { if (i > 0) i--; show(); };
$("next").onclick = () => {
  if (!(ITEMS[i].pair in saved)) save({});
  if (i < ITEMS.length - 1) i++;
  show();
};
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") return;
  if (["0", "1", "2"].includes(e.key)) { save({final: Number(e.key)}); show(); }
  else if (e.key === "ArrowLeft") $("prev").click();
  else if (e.key === "ArrowRight" || e.key === "Enter") $("next").click();
});
$("export").onclick = () => {
  const lines = ITEMS.filter(x => x.pair in saved).map(x => JSON.stringify(
    Object.assign({pair: x.pair, hand: x.hand}, saved[x.pair])));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], {type: "text/plain"}));
  a.download = "review.jsonl"; a.click();
};
show();
</script></body></html>
"""


def review(pairs_path: Path, hand_path: Path, corpus: Path, large: Path) -> None:
    import os

    pairs = [json.loads(line) for line in pairs_path.read_text(encoding="utf-8").splitlines()]
    queries = {q["id"]: q for q in read_queries()}
    hand = {
        r["pair"]: int(r["grade"])
        for r in map(json.loads, hand_path.read_text(encoding="utf-8").splitlines())
    }
    judged: dict[str, dict[str, dict[str, Any]]] = {}
    judgements = pairs_path.with_name(pairs_path.stem + "-judgements.jsonl")
    for line in judgements.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        judged.setdefault(r["pair"], {})[r["judge"]] = r
    out = pairs_path.with_name(pairs_path.stem + "-review.html")
    items: list[dict[str, Any]] = []
    for p in pairs:
        mine, theirs = hand.get(p["pair"]), judged.get(p["pair"], {})
        if mine is None or all(theirs[t].get("grade") == mine for t in MODEL_TAGS.values()):
            continue
        items.append(
            {
                "pair": p["pair"],
                "text": queries[p["query"]]["query"],
                "type": queries[p["query"]]["type"],
                "hand": mine,
                "judges": [
                    {
                        "judge": t,
                        "grade": theirs[t].get("grade"),
                        "reason": theirs[t].get("reason", ""),
                    }
                    for t in MODEL_TAGS.values()
                ],
                "src": Path(
                    os.path.relpath(photo_path(corpus, large, p["image"]), out.parent)
                ).as_posix(),
            }
        )
    # Pairs where all three judges agree against the hand grade first: the likeliest slips.
    items.sort(key=lambda x: (len({j["grade"] for j in x["judges"]}) != 1, x["pair"]))
    out.write_text(REVIEW.replace("__ITEMS__", json.dumps(items)), encoding="utf-8", newline="\n")
    log(f"{len(items)} disagreements -> {out}")


def page(pairs_path: Path, corpus: Path, large: Path) -> None:
    import os

    pairs = [json.loads(line) for line in pairs_path.read_text(encoding="utf-8").splitlines()]
    queries = {q["id"]: q for q in read_queries()}
    out = pairs_path.with_name(pairs_path.stem + "-grade.html")
    rows = [
        {
            "pair": p["pair"],
            "text": queries[p["query"]]["query"],
            "type": queries[p["query"]]["type"],
            "src": Path(
                os.path.relpath(photo_path(corpus, large, p["image"]), out.parent)
            ).as_posix(),
        }
        for p in pairs
    ]
    html = PAGE.replace("__PAIRS__", json.dumps(rows))
    out.write_text(html, encoding="utf-8", newline="\n")
    log(f"{len(rows)} pairs -> {out}")


GRADES = (0, 1, 2)


def agreement(human: list[int], judge: list[int], rng: random.Random) -> dict[str, Any]:
    n = len(human)
    strict_h, strict_j = [int(g == 2) for g in human], [int(g == 2) for g in judge]
    lenient_h, lenient_j = [int(g >= 1) for g in human], [int(g >= 1) for g in judge]
    boots: list[float] = []
    for _ in range(2000):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(cohen_kappa([human[i] for i in idx], [judge[i] for i in idx], weighted=True))
    boots.sort()
    return {
        "pairs": n,
        "exact": round(sum(h == j for h, j in zip(human, judge, strict=True)) / n, 3),
        "kappa": round(cohen_kappa(human, judge), 3),
        "kappa_weighted": round(cohen_kappa(human, judge, weighted=True), 3),
        "kappa_weighted_95ci": [round(boots[50], 3), round(boots[1949], 3)],
        "kappa_strict": round(cohen_kappa(strict_h, strict_j), 3),
        "kappa_lenient": round(cohen_kappa(lenient_h, lenient_j), 3),
        "mean_grade_diff": round((sum(judge) - sum(human)) / n, 3),
        "confusion_human_rows": [
            [sum(h == r and j == c for h, j in zip(human, judge, strict=True)) for c in GRADES]
            for r in GRADES
        ],
    }


def agree(pairs_path: Path, hand_path: Path) -> None:
    pairs = [json.loads(line) for line in pairs_path.read_text(encoding="utf-8").splitlines()]
    kinds = {q["id"]: q["type"] for q in read_queries()}
    hand = {
        r["pair"]: int(r["grade"])
        for r in map(json.loads, hand_path.read_text(encoding="utf-8").splitlines())
    }
    judged: dict[str, dict[str, int]] = {}
    judgements = pairs_path.with_name(pairs_path.stem + "-judgements.jsonl")
    for line in judgements.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("grade") is not None:
            judged.setdefault(r["judge"], {})[r["pair"]] = int(r["grade"])
    rng = random.Random(0)  # noqa: S311 - a reproducible bootstrap, not a secret
    report: dict[str, Any] = {
        "hand_grades": dict(sorted(Counter(hand.values()).items())),
        "hand_graded_pairs": len(hand),
    }
    for tag in MODEL_TAGS.values():
        per: dict[str, Any] = {}
        for kind in ("all", "vague", "specific"):
            keys = [
                p["pair"]
                for p in pairs
                if p["pair"] in hand
                and p["pair"] in judged.get(tag, {})
                and kind in ("all", kinds[p["query"]])
            ]
            per[kind] = agreement([hand[k] for k in keys], [judged[tag][k] for k in keys], rng)
        report[tag] = per
    out = pairs_path.with_name(pairs_path.stem + "-agreement.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pool")
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    s = sub.add_parser("pilot")
    s.add_argument("pool", type=Path)
    s.add_argument("out", type=Path)
    e = sub.add_parser("estimate")
    e.add_argument("pilot", type=Path)
    e.add_argument("corpus", type=Path)
    e.add_argument("large", type=Path)
    b = sub.add_parser("submit")
    b.add_argument("pairs", type=Path)
    b.add_argument("corpus", type=Path)
    b.add_argument("large", type=Path)
    b.add_argument("--judges", nargs="+", default=list(MODEL_TAGS.values()))
    w = sub.add_parser("variants")
    w.add_argument("corpus", type=Path)
    w.add_argument("pool", type=Path)
    w.add_argument("out", type=Path)
    f = sub.add_parser("pairs")
    f.add_argument("pool", type=Path)
    f.add_argument("out", type=Path)
    c = sub.add_parser("collect")
    c.add_argument("pairs", type=Path)
    c.add_argument("--no-wait", action="store_true")
    g = sub.add_parser("page")
    g.add_argument("pairs", type=Path)
    g.add_argument("corpus", type=Path)
    g.add_argument("large", type=Path)
    a = sub.add_parser("agree")
    a.add_argument("pairs", type=Path)
    a.add_argument("hand", type=Path)
    r = sub.add_parser("review")
    r.add_argument("pairs", type=Path)
    r.add_argument("hand", type=Path)
    r.add_argument("corpus", type=Path)
    r.add_argument("large", type=Path)
    args = parser.parse_args()
    if args.command == "review":
        review(args.pairs, args.hand, args.corpus, args.large)
    elif args.command == "agree":
        agree(args.pairs, args.hand)
    elif args.command == "page":
        page(args.pairs, args.corpus, args.large)
    elif args.command == "submit":
        submit(args.pairs, args.corpus, args.large, args.judges)
    elif args.command == "variants":
        variants(args.corpus, args.pool, args.out)
    elif args.command == "pairs":
        all_pairs(args.pool, args.out)
    elif args.command == "collect":
        collect(args.pairs, wait=not args.no_wait)
    elif args.command == "pool":
        pool(args.corpus, args.out)
    elif args.command == "pilot":
        pilot(args.pool, args.out)
        counts = Counter(json.loads(line)["query"][0] for line in args.out.open(encoding="utf-8"))
        log(f"vague {counts['v']}, specific {counts['s']}")
    else:
        estimate(args.pilot, args.corpus, args.large)


if __name__ == "__main__":
    main()
