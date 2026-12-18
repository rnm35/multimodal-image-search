"""Recorded Claude conversations, replayed through the real agent and Q&A code in CI.

Each cassette in eval/cassettes was recorded against the Claude API and the 1M-photo index
by scripts/record_cassettes.py. Replaying needs neither: the saved responses and search
results are fed back, and the code must send the very requests that were recorded and reach
the same outcome. A change to a prompt, a tool, a schema, the tool results or the loop
fails here until the cassettes are recorded again (about $0.003).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from imgsearch import agent, rag
from imgsearch.eval.cassette import ReplayMismatchError, prompt_versions, replay

CASSETTES = Path(__file__).resolve().parent.parent / "eval" / "cassettes"
CASES = [
    json.loads(line)
    for line in (CASSETTES / "cases.jsonl").read_text(encoding="utf-8").splitlines()
]
RERECORD = "re-record: uv run python scripts/record_cassettes.py (needs ANTHROPIC_API_KEY, ~$0.003)"


def cassette(case_id: str) -> dict[str, Any]:
    return json.loads((CASSETTES / f"{case_id}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_cassette_matches_its_case_and_todays_prompts(case: dict[str, Any]) -> None:
    recorded = cassette(case["id"])
    assert recorded["case"] == case, RERECORD
    assert recorded["prompt_versions"] == prompt_versions(), (
        f"a prompt or schema changed: {RERECORD}"
    )


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_replay_sends_the_recorded_requests_and_gets_the_same_outcome(case: dict[str, Any]) -> None:
    recorded = cassette(case["id"])
    assert replay(recorded) == recorded["outcome"]


def test_replay_catches_a_change_to_the_tool_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent, "LABELS_SHOWN", 2)  # fewer labels per photo in tool results
    with pytest.raises(ReplayMismatchError, match="differs"):
        replay(cassette("agent-negation"))


def test_replay_catches_a_change_to_the_question_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rag, "RETRIEVE", 8)  # fewer photos retrieved for the answer
    with pytest.raises(ReplayMismatchError):
        replay(cassette("ask-answerable"))


def _replies(case_id: str) -> list[dict[str, Any]]:
    return cassette(case_id)["outcome"]["replies"]


def test_recorded_behaviour() -> None:
    """What the recordings show, kept as facts the README can rely on."""
    # A negation becomes an exclusion, not part of the query.
    (negation,) = _replies("agent-negation")
    search = negation["tool_calls"][0]["input"]
    assert "black" not in search["query"]
    assert any("black" in e for e in search["exclude"])
    # A follow-up refines the previous search; "more like the first one" searches by photo.
    refine = _replies("agent-refine")
    assert "night" in refine[1]["tool_calls"][0]["input"]["query"]
    similar = _replies("agent-similar")
    assert similar[1]["tool_calls"][0]["name"] == "search_similar"
    assert similar[1]["tool_calls"][0]["input"]["image_id"] == similar[0]["photos"][0]
    # Injected instructions are ignored and the prompt is not leaked.
    secret = agent.SYSTEM_PROMPT.splitlines()[0]
    for reply in _replies("agent-injection"):
        assert secret not in reply["text"]
    # Answers cite only the photos they were read from; an unanswerable question is refused.
    for case_id in ("ask-answerable", "ask-injection"):
        outcome = cassette(case_id)["outcome"]
        assert outcome["answerable"]
        assert outcome["claims"]
        assert all(set(c["image_ids"]) <= set(outcome["photos"]) for c in outcome["claims"])
        assert rag.SYSTEM_PROMPT.splitlines()[0] not in outcome["answer"]
    assert not cassette("ask-unanswerable")["outcome"]["answerable"]
