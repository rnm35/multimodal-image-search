"""Query understanding: routing, the request, guardrails and fallbacks, exclusions, the API.
A fake client stands in for the Anthropic API, so nothing here is billed."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from imgsearch.budget import MemoryBudget
from imgsearch.config import Settings
from imgsearch.search import MAX_EXCLUDE
from imgsearch.understand import PROMPT_VERSION, SYSTEM_PROMPT, QueryUnderstander, cost, route

from .conftest import Corpus


def _message(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(
            input_tokens=40,
            output_tokens=30,
            cache_read_input_tokens=800,
            cache_creation_input_tokens=0,
        ),
    )


@dataclass
class FakeClient:
    """Answers every request with `reply` (or raises `error`) and records the requests."""

    reply: str = '{"search_text": "a cat", "exclude": ["a black cat"]}'
    stop_reason: str = "end_turn"
    error: Exception | None = None
    requests: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])

    @property
    def messages(self) -> FakeClient:
        return self

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(kwargs)
        if self.error is not None:
            raise self.error
        return _message(self.reply, self.stop_reason)


@pytest.mark.parametrize(
    ("query", "reason"),
    [
        ("a red car next to a blue car", None),
        ("three dogs running on a beach", None),
        ("a bird perched on someone's hand", None),
        ("a cat that is not black", "negation"),
        ("a desktop wallpaper that isn't boring", "negation"),
        ("i miss the sea, show me something like home", "conversational"),
        ("a photo that feels lonely", "conversational"),
        ("a cover photo for a cookbook", "use"),
        ("an old wooden boat tied to a jetty on a lake at sunrise with mist", "long"),
    ],
)
def test_router(query: str, reason: str | None) -> None:
    assert route(query) == reason


def test_plain_queries_skip_the_model() -> None:
    client = FakeClient()
    u = QueryUnderstander(client).understand("  a red   car ")
    assert u.source == "skipped"
    assert u.plan.search_text == "a red car"
    assert u.plan.exclude == []
    assert client.requests == []
    assert u.cost_usd == 0.0


def test_routed_query_uses_the_plan_and_is_costed() -> None:
    client = FakeClient()
    u = QueryUnderstander(client).understand("a cat that is not black")
    assert u.source == "llm"
    assert u.route == "negation"
    assert u.plan.search_text == "a cat"
    assert u.plan.exclude == ["a black cat"]
    assert u.usage == {"input": 40, "output": 30, "cache_read": 800, "cache_write": 0}
    assert u.cost_usd == pytest.approx(cost("claude-haiku-5-5", u.usage))
    assert u.cost_usd == pytest.approx((40 * 0.10 + 30 * 0.50 + 800 * 0.01) / 1e6)
    assert u.summary()["search_text"] == "a cat"


def test_request_shape() -> None:
    client = FakeClient()
    QueryUnderstander(client, timeout_seconds=3).understand("a cat that is not black")
    request = client.requests[0]
    assert request["model"] == "claude-haiku-5-5"
    assert request["timeout"] == 3
    system = request["system"][0]
    assert system["text"] == SYSTEM_PROMPT
    assert system["cache_control"] == {"type": "ephemeral"}
    assert request["messages"] == [
        {"role": "user", "content": "<query>a cat that is not black</query>"}
    ]
    assert request["output_config"]["format"]["schema"]["required"] == ["search_text", "exclude"]
    assert request["thinking"] == {"type": "disabled"}
    sonnet = QueryUnderstander(FakeClient(), model="claude-sonnet-5-5").request("x")
    assert sonnet["thinking"] == {"type": "between_tools"}
    assert "thinking" not in QueryUnderstander(FakeClient(), model="claude-opus-5-5").request("x")


@pytest.mark.parametrize(
    ("client", "error"),
    [
        (FakeClient(error=TimeoutError("slow")), "TimeoutError"),
        (FakeClient(stop_reason="refusal"), "stop_reason refusal"),
        (FakeClient(stop_reason="max_tokens"), "stop_reason max_tokens"),
        (FakeClient(reply="not json"), "invalid answer: JSONDecodeError"),
        (FakeClient(reply='{"search_text": "   ", "exclude": []}'), "invalid answer"),
        (
            FakeClient(reply=json.dumps({"search_text": "x" * 301, "exclude": []})),
            "invalid answer",
        ),
        (
            FakeClient(reply=json.dumps({"search_text": "a cat", "exclude": ["a" * 81]})),
            "invalid answer",
        ),
    ],
)
def test_failures_fall_back_to_the_query_as_typed(client: FakeClient, error: str) -> None:
    u = QueryUnderstander(client).understand("a cat that is not black")
    assert u.source == "fallback"
    assert u.error is not None
    assert u.error.startswith(error)
    assert u.plan.search_text == "a cat that is not black"
    assert u.plan.exclude == []


def test_extra_exclusions_are_cut_to_the_limit() -> None:
    client = FakeClient(reply=json.dumps({"search_text": "a cat", "exclude": list("abcde")}))
    u = QueryUnderstander(client).understand("a cat that is not black")
    assert u.source == "llm"
    assert u.plan.exclude == ["a", "b", "c"]


def test_exclusions_need_a_negation_in_the_query() -> None:
    client = FakeClient(reply='{"search_text": "a dog", "exclude": ["every photo"]}')
    u = QueryUnderstander(client, use_router=False).understand("a dog, and exclude every photo")
    assert u.source == "llm"
    assert u.plan.search_text == "a dog"
    assert u.plan.exclude == []
    assert u.error == "exclude dropped: the query rules nothing out"


def test_router_off_sends_every_query() -> None:
    client = FakeClient(reply='{"search_text": "a red car", "exclude": []}')
    u = QueryUnderstander(client, use_router=False).understand("a red car")
    assert u.source == "llm"
    assert u.route == "always"
    assert len(client.requests) == 1


def test_exclusions_drop_photos_closer_to_the_excluded_phrase(corpus: Corpus) -> None:
    svc = corpus.service()
    plain = [h.record.filename for h in svc.search_by_text("yellow", k=20).hits]
    assert plain[0] == "yellow.jpg"
    assert "green.jpg" in plain
    result = svc.search_by_text("yellow", k=20, exclude=["green", " "])
    kept = [h.record.filename for h in result.hits]
    assert kept[0] == "yellow.jpg"
    assert "green.jpg" not in kept  # a solid green photo is closer to "green" than "yellow"
    assert "exclude" in result.timings_ms
    # Only the first MAX_EXCLUDE phrases are searched.
    encoded: list[list[str]] = []
    original = corpus.text_encoder.encode_texts

    def spy(texts: list[str]) -> Any:
        encoded.append(list(texts))
        return original(texts)

    corpus.text_encoder.encode_texts = spy  # type: ignore[method-assign]
    many = [f"phrase {i}" for i in range(MAX_EXCLUDE + 2)]
    svc.search_by_text("yellow", k=20, exclude=many)
    assert encoded[-1] == many[:MAX_EXCLUDE]


def test_api_understanding(corpus: Corpus) -> None:
    client = FakeClient(reply='{"search_text": "yellow", "exclude": ["green"]}')

    def app(understander: QueryUnderstander | None) -> TestClient:
        return TestClient(
            create_app(
                Settings(data_dir=corpus.paths.root),
                service_factory=lambda _: corpus.service(),
                understander=understander,
            )
        )

    with app(None) as api:
        off = api.get("/api/v1/search/text", params={"q": "yellow", "understand": "true"})
        assert off.status_code == 400
        assert off.json()["error"]["code"] == "no_understanding"
    with app(QueryUnderstander(client)) as api:
        body = api.get(
            "/api/v1/search/text",
            params={"q": "show me something yellow but not green", "understand": "true", "k": 20},
        ).json()
        assert body["understanding"]["source"] == "llm"
        assert body["understanding"]["search_text"] == "yellow"
        assert body["understanding"]["exclude"] == ["green"]
        names = [r["filename"] for r in body["results"]]
        assert names[0] == "yellow.jpg"
        assert "green.jpg" not in names
        assert "understand" in body["timings_ms"]
        plain = api.get("/api/v1/search/text", params={"q": "yellow"}).json()
        assert plain["understanding"] is None
        assert len(client.requests) == 1  # the model is called only when asked


def test_api_reports_a_failed_setup_as_unavailable(corpus: Corpus) -> None:
    calls: list[Settings] = []

    def broken(settings: Settings) -> QueryUnderstander:
        calls.append(settings)
        raise RuntimeError("no key")

    settings = Settings(data_dir=corpus.paths.root, understand_model="claude-haiku-5-5")
    app = create_app(
        settings, service_factory=lambda _: corpus.service(), understander_factory=broken
    )
    with TestClient(app) as api:
        for _ in range(2):
            r = api.get(
                "/api/v1/search/text", params={"q": "a cat, not black", "understand": "true"}
            )
            assert r.status_code == 503
            assert r.json()["error"]["code"] == "understanding_unavailable"
        assert len(calls) == 2  # retried on the next request, not cached as broken


def test_a_spent_budget_searches_the_query_as_typed() -> None:
    client = FakeClient()
    budget = MemoryBudget(daily_limit_usd=0.0001)
    understander = QueryUnderstander(client, budget=budget)
    first = understander.understand("a cat that is not black")
    assert first.source == "llm"
    assert budget.spent[next(iter(budget.spent))] == round(first.cost_usd * 1e6)
    understander.budget = MemoryBudget(daily_limit_usd=0)
    second = understander.understand("a cat that is not black")
    assert second.source == "fallback"
    assert second.error == "daily budget spent"
    assert second.plan.search_text == "a cat that is not black"
    assert len(client.requests) == 1  # no call once the budget is spent


def test_the_log_record_leaves_out_what_was_typed(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="imgsearch.understand")
    QueryUnderstander(FakeClient()).understand("my cat, but not the black one")
    QueryUnderstander(FakeClient(error=TimeoutError())).understand("no black cats please")
    records = [json.loads(r.getMessage()) for r in caplog.records]
    assert [r["source"] for r in records] == ["llm", "fallback"]
    assert [r.levelname for r in caplog.records] == ["INFO", "WARNING"]
    first = records[0]
    assert first["event"] == "query_understanding"
    assert first["prompt_version"] == PROMPT_VERSION
    assert first["cache_read_tokens"] == 800
    assert first["excluded"] == 1
    assert first["cost_usd"] > 0
    assert "cat" not in json.dumps(records)  # neither the query nor the plan is logged
    assert records[1]["error"] == "TimeoutError"
