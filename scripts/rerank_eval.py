"""Re-rank vector search's top 50 with BLIP's image-text matching head, on the judged queries.

uv run python scripts/rerank_eval.py rank data/train1m data/openimages/train/large
uv run python scripts/rerank_eval.py pool eval/judge/pool.json eval/judge/rerank.jsonl

SigLIP compares one vector per photo with one vector per query, so details and relations
("a grand piano on a stage") are squeezed through a single dot product. BLIP ITM
(Salesforce/blip-itm-base-coco) reads the query and the photo together with cross-attention
and outputs the probability that they match; it is too slow to search a million photos, but
fast enough to reorder a short list.

`rank` takes each query's vector top 50, scores every photo with BLIP ITM (CPU, PyTorch,
photos at 384 px from their 512 px copies) and saves the scores and timings to
eval/rerank/blip-itm.json. `pool` adds two methods to the judging pool:

    rerank_blip         the top 50 ordered by BLIP's match probability
    rerank_blip_fused   BLIP's order and the vector order fused (reciprocal rank fusion,
                        equal weights), in case BLIP alone discards what the vectors got right

and lists the pairs not judged yet, for scripts/judge.py submit.
"""
# torch and transformers ship partial type information.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from judge import DEPTH, read_queries  # scripts/judge.py

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "rerank" / "blip-itm.json"
MODEL = "Salesforce/blip-itm-base-coco"
CANDIDATES = 50
RRF_K = 60


def log(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def rank(corpus: Path, large: Path, threads: int) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from transformers import BlipForImageTextRetrieval, BlipProcessor

    from imgsearch.config import Settings, make_encoders
    from imgsearch.corpus import CorpusPaths
    from imgsearch.search import SearchService

    torch.set_num_threads(threads)
    processor: Any = BlipProcessor.from_pretrained(MODEL)  # kwargs typed too narrowly
    model = BlipForImageTextRetrieval.from_pretrained(MODEL).eval()
    image_encoder, text_encoder = make_encoders(Settings())
    service = SearchService(CorpusPaths(corpus), image_encoder, text_encoder)

    def pixel_values(ids: list[int]) -> Any:
        records = service.store.get_many(ids)
        images = [
            Image.open(large / f"{Path(r.filename).stem}.webp").convert("RGB")
            for r in records
            if r is not None
        ]
        return processor(images=images, return_tensors="pt")["pixel_values"]

    # Saved after every query, so a stopped run resumes where it left off.
    partial = OUT.with_suffix(".partial.jsonl")
    done: dict[str, Any] = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["id"]] = row
    results: dict[str, Any] = {k: v["result"] for k, v in done.items()}
    seconds: list[float] = [v["seconds"] for v in done.values()]
    queries = read_queries()
    for n, q in enumerate(queries):
        if q["id"] in done:
            continue
        ids = [h.id for h in service.search_by_text(q["query"], k=CANDIDATES).hits]
        pv = pixel_values(ids)
        started = time.perf_counter()
        text = processor(text=[q["query"]] * len(ids), return_tensors="pt", padding=True)
        with torch.inference_mode():
            logits = model(
                input_ids=text["input_ids"],
                attention_mask=text["attention_mask"],
                pixel_values=pv,
                use_itm_head=True,
            ).itm_score
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        seconds.append(time.perf_counter() - started)
        order = np.argsort(-probs, kind="stable")
        results[q["id"]] = {
            "vector": ids,
            "blip": [ids[i] for i in order],
            "blip_prob": {str(ids[i]): round(float(probs[i]), 5) for i in order},
        }
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with partial.open("a", encoding="utf-8", newline="\n") as f:
            row = {"id": q["id"], "seconds": seconds[-1], "result": results[q["id"]]}
            f.write(json.dumps(row) + "\n")
        log(f"{n + 1}/{len(queries)} queries, {statistics.median(seconds):.2f} s per query")
    report = {
        "model": MODEL,
        "candidates": CANDIDATES,
        "threads": threads,
        "seconds_per_query_p50": round(statistics.median(seconds), 3),
        "seconds_per_query_p95": round(statistics.quantiles(seconds, n=20)[18], 3),
        "note": "BLIP ITM forward pass over 50 query-photo pairs on CPU; reading and "
        "preprocessing the photos excluded",
        "queries": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    partial.unlink()
    log(f"saved {OUT}: {report['seconds_per_query_p50']} s p50 per query")


def fused(vector: list[int], blip: list[int]) -> list[int]:
    scores: dict[int, float] = {}
    for ranked in (vector, blip):
        for r, i in enumerate(ranked, start=1):
            scores[i] = scores.get(i, 0.0) + 1.0 / (RRF_K + r)
    return sorted(scores, key=lambda i: -scores[i])  # stable: vector order wins ties


def extend_pool(pool_path: Path, out: Path) -> None:
    ranked = json.loads(OUT.read_text(encoding="utf-8"))["queries"]
    report = json.loads(pool_path.read_text(encoding="utf-8"))
    judged = {(q, i) for q, p in report["queries"].items() for i in p["pool"]}
    new_pairs: list[dict[str, Any]] = []
    for q in read_queries():
        entry = report["queries"][q["id"]]
        r = ranked[q["id"]]
        entry["rerank_blip"] = r["blip"][:DEPTH]
        entry["rerank_blip_fused"] = fused(r["vector"], r["blip"])[:DEPTH]
        pool_ids = set(entry["pool"]) | set(entry["rerank_blip"]) | set(entry["rerank_blip_fused"])
        new_pairs.extend(
            {"pair": f"{q['id']}-{i}", "query": q["id"], "image": i}
            for i in sorted(pool_ids - set(entry["pool"]))
            if (q["id"], i) not in judged
        )
        entry["pool"] = sorted(pool_ids)
    report["methods"]["rerank_blip"] = f"vector top {CANDIDATES} reordered by {MODEL}"
    report["methods"]["rerank_blip_fused"] = f"vector and {MODEL} orders fused (RRF)"
    report["pairs"] = sum(len(p["pool"]) for p in report["queries"].values())
    pool_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for pair in new_pairs:
            f.write(json.dumps(pair) + "\n")
    log(f"{len(new_pairs)} new pairs -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("rank")
    r.add_argument("corpus", type=Path)
    r.add_argument("large", type=Path)
    r.add_argument("--threads", type=int, default=8)
    p = sub.add_parser("pool")
    p.add_argument("pool", type=Path)
    p.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "rank":
        rank(args.corpus, args.large, args.threads)
    else:
        extend_pool(args.pool, args.out)


if __name__ == "__main__":
    main()
