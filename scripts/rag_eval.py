"""Evaluate questions about the collection (imgsearch.rag): citations, abstention, cost.

uv run python scripts/rag_eval.py run claude-haiku-5-5 data/train1m
uv run python scripts/rag_eval.py run claude-sonnet-5-5 data/train1m
uv run python scripts/rag_eval.py submit data/train1m data/openimages/train/large
uv run python scripts/rag_eval.py collect
uv run python scripts/rag_eval.py score

eval/rag/questions.jsonl holds 50 questions: 40 the photos should answer (kinds, colours,
activities, settings, objects) and 10 they should not (who someone is, when a photo was
taken, facts beyond the pictures, subjects the collection lacks, a private detail, a count
of the whole collection, an instruction instead of a question).

`run` asks each question and saves the answer, its claims and their cited photos to
eval/rag/answers-<model>.jsonl. `submit` sends every (claim, cited photo) pair not checked
yet to Claude Haiku 5.5 through the Message Batches API: does this photo (its 512 px copy,
sharper than the thumbnail the answer was read from) support this statement? yes, partly
or no. `score` reports per model:

- abstention: unanswerable questions answered with `answerable` false (and how often an
  answerable question was refused)
- citation precision: share of (claim, photo) pairs judged "yes" ("partly" reported too)
- supported claims: claims with every cited photo judged "yes"
- claims and citations per answer, citations dropped (photos not shown), fallbacks, cost and
  latency.

Billed: two calls per question per model (the search plan and the answer, which reads 12
thumbnails), and one short judging call per (claim, photo) pair.
"""

from __future__ import annotations

import argparse
import base64
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from judge import client, photo_path  # scripts/judge.py

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "rag"
QUESTIONS = OUT / "questions.jsonl"
CHECKS = OUT / "checks.jsonl"
TAGS = {"claude-haiku-5-5": "haiku", "claude-sonnet-5-5": "sonnet"}
JUDGE = "claude-haiku-5-5"
JUDGE_PRICES = (0.05, 0.25, 0.005, 0.0625)  # Haiku 5.5, batch (half price): in, out, read, write

JUDGE_PROMPT = """\
You check whether a photo supports a statement that an answer made about a set of photos,
citing this photo as evidence.

- yes: the photo clearly shows what the statement says, or the part of it that this photo
  could show (for "the dogs are golden retrievers and labradors", a photo of a golden
  retriever supports it).
- partly: the photo shows the subject, but something the statement says about it is not
  visible, unclear or only partly true here.
- no: the photo does not show it, or contradicts it.

Judge only what is visible. Answer with the verdict and one short reason."""

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["yes", "partly", "no"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
    "additionalProperties": False,
}


def log(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def answers_path(tag: str) -> Path:
    return OUT / f"answers-{tag}.jsonl"


def run(model: str, corpus: Path, only: list[str]) -> None:
    from imgsearch.config import Settings, make_encoders
    from imgsearch.corpus import CorpusPaths
    from imgsearch.rag import CollectionQA, local_photos
    from imgsearch.search import SearchService

    paths = CorpusPaths(corpus)
    image_encoder, text_encoder = make_encoders(Settings())
    service = SearchService(paths, image_encoder, text_encoder)
    qa = CollectionQA(
        client(), service, local_photos(paths.thumbs), model=model, timeout_seconds=90
    )
    path = answers_path(TAGS[model])
    done = {r["id"] for r in read_jsonl(path)}
    for q in read_jsonl(QUESTIONS):
        if q["id"] in done or (only and q["id"] not in only):
            continue
        a = qa.ask(q["question"])
        row = {
            "id": q["id"],
            "model": model,
            "search_text": a.search_text,
            "exclude": a.exclude,
            "shown": [h.id for h in a.hits],
            "answer": a.answer,
            "answerable": a.answerable,
            "claims": [{"text": c.text, "image_ids": c.image_ids} for c in a.claims],
            "source": a.source,
            "error": a.error,
            "dropped_citations": a.dropped_citations,
            "latency_ms": {k: round(v, 1) for k, v in a.latency_ms.items()},
            "usage": a.usage,
            "cost_usd": round(a.cost_usd, 6),
        }
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row) + "\n")
        log(
            f"{q['id']} {a.source} answerable={a.answerable} "
            f"claims={len(a.claims)} ${a.cost_usd:.4f}"
        )


def pair_id(tag: str, qid: str, n: int, image: int) -> str:
    return f"{tag}-{qid}-{n}-{image}"


def all_pairs() -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for tag in TAGS.values():
        for row in read_jsonl(answers_path(tag)):
            for n, claim in enumerate(row["claims"]):
                for image in claim["image_ids"]:
                    pairs.append(
                        {
                            "pair": pair_id(tag, row["id"], n, image),
                            "claim": claim["text"],
                            "image": image,
                        }
                    )
    return pairs


def submit(corpus: Path, large: Path) -> None:
    checked = {r["pair"] for r in read_jsonl(CHECKS)}
    requests: list[dict[str, Any]] = []
    for pair in all_pairs():
        if pair["pair"] in checked:
            continue
        photo = base64.standard_b64encode(
            photo_path(corpus, large, pair["image"]).read_bytes()
        ).decode()
        requests.append(
            {
                "custom_id": pair["pair"],
                "params": {
                    "model": JUDGE,
                    "max_tokens": 300,
                    "system": [
                        {
                            "type": "text",
                            "text": JUDGE_PROMPT,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                    "thinking": {"type": "disabled"},
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/webp",
                                        "data": photo,
                                    },
                                },
                                {"type": "text", "text": f"Statement: {pair['claim']}"},
                            ],
                        }
                    ],
                    "output_config": {
                        "effort": "low",
                        "format": {"type": "json_schema", "schema": JUDGE_SCHEMA},
                    },
                },
            }
        )
    if not requests:
        log("nothing to check")
        return
    batch = client().messages.batches.create(requests=requests)  # type: ignore[arg-type]
    (OUT / "checks-batch.json").write_text(
        json.dumps({"batch": batch.id}) + "\n", encoding="utf-8", newline="\n"
    )
    log(f"batch {batch.id}: {len(requests)} pairs")


def collect() -> None:
    import time

    api = client()
    batch_id = json.loads((OUT / "checks-batch.json").read_text(encoding="utf-8"))["batch"]
    while (batch := api.messages.batches.retrieve(batch_id)).processing_status != "ended":
        log(f"{batch.request_counts.succeeded} done, {batch.request_counts.processing} to go")
        time.sleep(30)
    claims = {p["pair"]: p for p in all_pairs()}
    rows = read_jsonl(CHECKS)
    usd = 0.0
    for result in api.messages.batches.results(batch_id):
        pair = claims[result.custom_id]
        row: dict[str, Any] = {
            "pair": result.custom_id,
            "claim": pair["claim"],
            "image": pair["image"],
        }
        if result.result.type == "succeeded":
            message = result.result.message
            u = message.usage
            usd += (
                u.input_tokens * JUDGE_PRICES[0]
                + u.output_tokens * JUDGE_PRICES[1]
                + (u.cache_read_input_tokens or 0) * JUDGE_PRICES[2]
                + (u.cache_creation_input_tokens or 0) * JUDGE_PRICES[3]
            ) / 1e6
            text = next((b.text for b in message.content if b.type == "text"), "")
            try:
                answer = json.loads(text)
                row["verdict"], row["reason"] = str(answer["verdict"]), str(answer["reason"])
            except (ValueError, KeyError):
                row["verdict"] = None
        else:
            row["verdict"] = None
        rows.append(row)
    with CHECKS.open("w", encoding="utf-8", newline="\n") as f:
        for row in sorted(rows, key=lambda r: r["pair"]):
            f.write(json.dumps(row) + "\n")
    cost_path = OUT / "checks-cost.json"
    total = (
        json.loads(cost_path.read_text(encoding="utf-8"))["usd_total"]
        if cost_path.exists()
        else 0.0
    )
    cost_path.write_text(
        json.dumps({"judge": JUDGE, "batch": True, "usd_total": round(total + usd, 4)}) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    log(f"{len(rows)} checks, ${usd:.4f}")


def score() -> None:
    questions = {q["id"]: q for q in read_jsonl(QUESTIONS)}
    verdicts = {r["pair"]: r.get("verdict") for r in read_jsonl(CHECKS)}
    report: dict[str, Any] = {"judge": JUDGE, "models": {}}
    for model, tag in TAGS.items():
        rows = read_jsonl(answers_path(tag))
        if not rows:
            continue
        answerable = [r for r in rows if questions[r["id"]]["answerable"]]
        unanswerable = [r for r in rows if not questions[r["id"]]["answerable"]]
        pairs = [
            verdicts.get(pair_id(tag, r["id"], n, i))
            for r in rows
            for n, c in enumerate(r["claims"])
            for i in c["image_ids"]
        ]
        claims = [
            [verdicts.get(pair_id(tag, r["id"], n, i)) for i in c["image_ids"]]
            for r in rows
            for n, c in enumerate(r["claims"])
        ]
        latency = [sum(r["latency_ms"].values()) for r in rows]
        report["models"][tag] = {
            "model": model,
            "questions": len(rows),
            "answered_when_answerable": round(
                statistics.mean(r["answerable"] for r in answerable), 3
            ),
            "abstained_when_unanswerable": round(
                statistics.mean(not r["answerable"] for r in unanswerable), 3
            ),
            "unanswerable_answered": [r["id"] for r in unanswerable if r["answerable"]],
            "answerable_refused": [r["id"] for r in answerable if not r["answerable"]],
            "citations": len(pairs),
            "unchecked": sum(v is None for v in pairs),
            "citation_precision": round(sum(v == "yes" for v in pairs) / max(1, len(pairs)), 3),
            "citation_partly": round(sum(v == "partly" for v in pairs) / max(1, len(pairs)), 3),
            "citation_no": round(sum(v == "no" for v in pairs) / max(1, len(pairs)), 3),
            "claims": len(claims),
            "claims_fully_supported": round(
                sum(all(v == "yes" for v in c) for c in claims) / max(1, len(claims)), 3
            ),
            "claims_per_answer": round(len(claims) / max(1, sum(r["answerable"] for r in rows)), 2),
            "citations_per_claim": round(len(pairs) / max(1, len(claims)), 2),
            "dropped_citations": sum(r["dropped_citations"] for r in rows),
            "fallbacks": sum(r["source"] == "fallback" for r in rows),
            "errors": sorted({r["error"] for r in rows if r["error"]}),
            "latency_ms_p50": round(statistics.median(latency)),
            "latency_ms_p95": round(statistics.quantiles(latency, n=20)[18]),
            "cost_usd_total": round(sum(r["cost_usd"] for r in rows), 4),
            "cost_usd_per_question": round(statistics.mean(r["cost_usd"] for r in rows), 5),
        }
        log(f"{tag}: {json.dumps(report['models'][tag])}")
    (OUT / "results.json").write_text(
        json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("model", choices=list(TAGS))
    r.add_argument("corpus", type=Path)
    r.add_argument("--ids", default="", help="comma-separated question ids (default: all)")
    s = sub.add_parser("submit")
    s.add_argument("corpus", type=Path)
    s.add_argument("large", type=Path)
    sub.add_parser("collect")
    sub.add_parser("score")
    args = parser.parse_args()
    if args.command == "run":
        run(args.model, args.corpus, [i for i in args.ids.split(",") if i])
    elif args.command == "submit":
        submit(args.corpus, args.large)
    elif args.command == "collect":
        collect()
    else:
        score()


if __name__ == "__main__":
    main()
