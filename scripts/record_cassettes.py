"""Record the Claude cassettes that tests/test_cassettes.py replays in CI.

Runs each case in eval/cassettes/cases.jsonl through the real SearchAgent / CollectionQA,
against the local corpus and the Claude API (ANTHROPIC_API_KEY), keeping every request,
response and search call. Costs about $0.005 with Haiku. Re-run after changing a prompt,
a tool or a schema:

    uv run python scripts/record_cassettes.py [--model claude-haiku-5-5] [--only ID ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASSETTES = ROOT / "eval" / "cassettes"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--corpus", type=Path, default=ROOT / "data" / "train1m")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    import anthropic

    from imgsearch.config import Settings, make_encoders
    from imgsearch.corpus import CorpusPaths
    from imgsearch.eval.cassette import RecordingClient, RecordingService, prompt_versions, run_case
    from imgsearch.search import SearchService

    image_encoder, text_encoder = make_encoders(Settings())
    service = SearchService(CorpusPaths(args.corpus), image_encoder, text_encoder)
    api = anthropic.Anthropic(max_retries=2)
    cases = [
        json.loads(line)
        for line in (CASSETTES / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    total = 0.0
    for case in cases:
        if args.only and case["id"] not in args.only:
            continue
        client, recorder = RecordingClient(api), RecordingService(service)
        outcome = run_case(case, client, recorder, args.model)
        cassette = {
            "case": case,
            "model": args.model,
            "prompt_versions": prompt_versions(),
            "outcome": outcome,
            "claude": client.calls,
            "search": recorder.calls,
        }
        path = CASSETTES / f"{case['id']}.json"
        path.write_text(
            json.dumps(cassette, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        costs = [r["cost_usd"] for r in outcome.get("replies", [outcome])]
        total += sum(costs)
        sys.stdout.write(f"{case['id']}: {len(client.calls)} Claude calls, ${sum(costs):.5f}\n")
    sys.stdout.write(f"total ${total:.4f}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
