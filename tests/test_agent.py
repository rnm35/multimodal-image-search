"""The conversational search agent: conversation checks, the tool loop and its limits,
fallbacks, the spend cap, search by an indexed photo (also through shards), and the API.
A scripted fake client stands in for the Anthropic API, so nothing here is billed."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from imgsearch.agent import (
    MAX_TOOL_CALLS,
    TOOLS,
    ConversationError,
    SearchAgent,
    Turn,
    check_conversation,
    to_messages,
)
from imgsearch.budget import MemoryBudget
from imgsearch.config import Settings
from imgsearch.search import SHARD_MAX_K, UnknownImageError
from imgsearch.shards import ShardService, shard_root, split_corpus

from .conftest import Corpus, solid

_ids = itertools.count(1)


def tool_use(name: str, **args: Any) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=f"toolu_{next(_ids)}", name=name, input=args)


def text(value: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=value)


def search(query: str, **extra: Any) -> SimpleNamespace:
    args: dict[str, Any] = {
        "query": query,
        "exclude": [],
        "colour": "any",
        "category": "any",
        **extra,
    }
    return tool_use("search_photos", **args)


def message(*blocks: SimpleNamespace, stop_reason: str | None = None) -> SimpleNamespace:
    uses = any(b.type == "tool_use" for b in blocks)
    return SimpleNamespace(
        stop_reason=stop_reason or ("tool_use" if uses else "end_turn"),
        content=list(blocks),
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=20,
            cache_read_input_tokens=900,
            cache_creation_input_tokens=0,
        ),
    )


@dataclass
class ScriptedClient:
    """Answers each request with the next scripted message (the last one repeats)."""

    script: list[SimpleNamespace]
    error: Exception | None = None
    requests: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])

    @property
    def messages(self) -> ScriptedClient:
        return self

    def create(self, **kwargs: Any) -> SimpleNamespace:
        # Copy the message list: the agent appends to it after the call.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        if self.error is not None:
            raise self.error
        return self.script[min(len(self.requests) - 1, len(self.script) - 1)]


def ask(*texts: str) -> list[Turn]:
    turns: list[Turn] = []
    for n, t in enumerate(texts):
        turns.append(Turn(role="user" if n % 2 == 0 else "assistant", content=t))
    return turns


def names(result: Any) -> list[str]:
    return [h.record.filename for h in result.hits]


def test_conversations_are_checked() -> None:
    check_conversation(ask("red"))
    check_conversation(ask("red", "Here are red photos.", "brighter"))
    for bad in ([], ask("red", "ok"), [Turn(role="assistant", content="hi")], ask("")):
        with pytest.raises(ConversationError):
            check_conversation(bad)
    with pytest.raises(ConversationError):
        check_conversation(ask("x" * 501))
    # The agent's own replies come back with the conversation and may run longer.
    check_conversation(ask("red", "y" * 1500, "brighter"))
    check_conversation(ask("red", "", "brighter"))
    with pytest.raises(ConversationError):
        check_conversation(ask("red", "y" * 2001, "brighter"))
    with pytest.raises(ConversationError):
        check_conversation(ask(*(["more", "ok"] * 10), "more"))


def test_photos_shown_lead_the_next_message() -> None:
    turns = ask("dogs", "Dogs.", "the second one, at night")
    turns[1].results = [812, 77, 5]
    messages = to_messages(turns)
    assert messages[1] == {"role": "assistant", "content": "Dogs."}  # nothing to imitate
    assert messages[2] == {
        "role": "user",
        "content": "(Photos you showed: 1=id 812, 2=id 77, 3=id 5)\nthe second one, at night",
    }


def test_exclusions_need_the_person_to_rule_something_out(corpus: Corpus) -> None:
    unasked = ScriptedClient([message(search("a colour", exclude=["yellow"])), message(text("ok"))])
    reply = SearchAgent(unasked, corpus.service()).reply(ask("bright colours"))
    assert "yellow.jpg" in names(reply)
    asked = ScriptedClient([message(search("a colour", exclude=["yellow"])), message(text("ok"))])
    reply = SearchAgent(asked, corpus.service()).reply(ask("bright colours", "Here.", "no yellow"))
    assert "yellow.jpg" not in names(reply)


def test_request_shape() -> None:
    agent = SearchAgent(ScriptedClient([]), service=None, model="claude-sonnet-5-5")  # type: ignore[arg-type]
    params = agent.params([{"role": "user", "content": "red"}])
    assert params["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert params["thinking"] == {"type": "between_tools"}
    assert all(t["strict"] and not t["input_schema"]["additionalProperties"] for t in TOOLS)
    for tool in TOOLS:  # strict tools: every property required
        schema = tool["input_schema"]
        assert set(schema["required"]) == set(schema["properties"])


def test_a_turn_searches_and_replies(corpus: Corpus) -> None:
    client = ScriptedClient(
        [message(text("Looking."), search("red")), message(text("Here are red photos."))]
    )
    budget = MemoryBudget(daily_limit_usd=1.0)
    reply = SearchAgent(client, corpus.service(), budget=budget).reply(ask("something red"))
    assert reply.source == "agent"
    assert reply.text == "Here are red photos."
    assert reply.hits[0].record.filename in {"red.jpg", "red_blue.png"}
    assert [c.name for c in reply.tool_calls] == ["search_photos"]
    assert reply.model_calls == 2
    assert reply.usage["cache_read"] == 1800
    assert reply.cost_usd > 0
    assert sum(budget.spent.values()) == round(reply.cost_usd * 1e6)
    # The tool result told the model what was found, by id and labels.
    second = client.requests[1]["messages"]
    result = second[-1]["content"][0]
    assert result["type"] == "tool_result"
    assert result["content"].startswith("1. id ")


def test_filters_and_exclusions_reach_the_search(corpus: Corpus) -> None:
    client = ScriptedClient(
        [message(search("a colour", colour="blue", exclude=["red"])), message(text("Blue."))]
    )
    reply = SearchAgent(client, corpus.service()).reply(ask("blue but not red"))
    assert reply.hits
    assert all(h.record.colours.get("blue", 0) > 0 for h in reply.hits)


def test_tool_errors_go_back_to_the_model(corpus: Corpus) -> None:
    client = ScriptedClient(
        [
            message(tool_use("get_photo", image_id=999)),
            message(search("green")),
            message(text("Green.")),
        ]
    )
    reply = SearchAgent(client, corpus.service()).reply(ask("green"))
    assert reply.source == "agent"
    assert reply.tool_calls[0].error is not None
    result = client.requests[1]["messages"][-1]["content"][0]
    assert result["is_error"] is True


def test_the_tool_call_cap_ends_the_turn(corpus: Corpus) -> None:
    client = ScriptedClient([message(search("red"))])  # never stops searching
    reply = SearchAgent(client, corpus.service()).reply(ask("red"))
    assert len(reply.tool_calls) == MAX_TOOL_CALLS
    assert reply.error == "tool call limit reached"
    assert reply.source == "agent"
    assert reply.hits


@pytest.mark.parametrize(
    ("client", "error"),
    [
        (ScriptedClient([], error=TimeoutError()), "TimeoutError"),
        (ScriptedClient([message(text("Sure."))]), "ended without searching"),
        (
            ScriptedClient([message(text("..."), stop_reason="max_tokens")]),
            "stop_reason max_tokens",
        ),
        (ScriptedClient([message(tool_use("get_photo", image_id=1))]), "tool call limit reached"),
    ],
)
def test_failures_fall_back_to_a_plain_search(
    corpus: Corpus, client: ScriptedClient, error: str
) -> None:
    reply = SearchAgent(client, corpus.service()).reply(ask("yellow"))
    assert reply.source == "fallback"
    assert reply.error == error
    assert reply.hits[0].record.filename == "yellow.jpg"
    assert reply.text


def test_a_spent_budget_makes_no_call(corpus: Corpus) -> None:
    client = ScriptedClient([message(search("red"))])
    reply = SearchAgent(client, corpus.service(), budget=MemoryBudget(0)).reply(ask("red"))
    assert reply.error == "daily budget spent"
    assert client.requests == []


def test_search_similar_leaves_out_the_photo_itself(corpus: Corpus) -> None:
    svc = corpus.service()
    red = next(h.id for h in svc.search_by_text("red", k=10).hits if h.record.filename == "red.jpg")
    similar = svc.search_similar(red, k=5)
    assert red not in [h.id for h in similar.hits]
    # The stored vector is the photo's own: the same as searching with its pixels.
    by_pixels = svc.search_combined(solid("red"), "", k=6, text_weight=0.0)
    assert names(similar) == [n for n in names(by_pixels) if n != "red.jpg"][:5]
    with pytest.raises(UnknownImageError):
        svc.search_similar(10_000)


def test_search_similar_through_shards(corpus: Corpus) -> None:
    whole = corpus.service()
    split_corpus(corpus.paths, 2)
    shards = [ShardService(shard_root(corpus.paths.root, n), SHARD_MAX_K) for n in range(2)]
    sharded = type(whole)(
        corpus.paths, corpus.image_encoder, corpus.text_encoder, shards=[s.handle for s in shards]
    )
    for image_id in range(1, 11):
        expected = [
            (h.id, round(h.score, 5)) for h in whole.search_similar(image_id, k=4, text="blue").hits
        ]
        got = [
            (h.id, round(h.score, 5))
            for h in sharded.search_similar(image_id, k=4, text="blue").hits
        ]
        assert got == expected
    with pytest.raises(UnknownImageError):
        sharded.search_similar(10_000)


def test_api_agent(corpus: Corpus) -> None:
    client = ScriptedClient([message(search("yellow")), message(text("Yellow photos."))])

    def app(model: str) -> TestClient:
        return TestClient(
            create_app(
                Settings(data_dir=corpus.paths.root, agent_model=model),
                service_factory=lambda _: corpus.service(),
                agent_factory=lambda s, svc: SearchAgent(client, svc, model=s.agent_model),
            )
        )

    with app("") as api:
        off = api.post("/api/v1/agent", json={"messages": [{"role": "user", "content": "yellow"}]})
        assert off.status_code == 400
        assert off.json()["error"]["code"] == "no_agent"
    with app("claude-haiku-5-5") as api:
        body = api.post(
            "/api/v1/agent",
            json={
                "messages": [
                    {"role": "user", "content": "something bright"},
                    {"role": "assistant", "content": "Bright photos.", "results": [3, 4]},
                    {"role": "user", "content": "more yellow"},
                ]
            },
        ).json()
        assert body["reply"] == "Yellow photos."
        assert body["results"][0]["filename"] == "yellow.jpg"
        assert body["agent"]["source"] == "agent"
        assert body["agent"]["tool_calls"][0]["name"] == "search_photos"
        assert client.requests[0]["messages"][2]["content"].startswith(
            "(Photos you showed: 1=id 3, 2=id 4)\n"
        )
        bad = api.post("/api/v1/agent", json={"messages": [{"role": "assistant", "content": "hi"}]})
        assert bad.status_code == 400
        assert bad.json()["error"]["code"] == "bad_conversation"


def test_api_agent_setup_failure_is_503(corpus: Corpus) -> None:
    def broken(s: Settings, svc: Any) -> SearchAgent:
        raise RuntimeError("no key")

    settings = Settings(data_dir=corpus.paths.root, agent_model="claude-haiku-5-5")
    app = create_app(settings, service_factory=lambda _: corpus.service(), agent_factory=broken)
    with TestClient(app) as api:
        r = api.post("/api/v1/agent", json={"messages": [{"role": "user", "content": "red"}]})
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "agent_unavailable"
