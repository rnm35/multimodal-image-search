"""Questions about the collection: retrieval, the request (photos, labels, question), the
validated answer and its citations, fallbacks, the spend cap and the API. A fake client
stands in for the Anthropic API, so nothing here is billed."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from imgsearch.budget import MemoryBudget
from imgsearch.config import Settings
from imgsearch.rag import CollectionQA, local_photos, url_photos
from imgsearch.search import SearchHit
from imgsearch.understand import SCHEMA as PLAN_SCHEMA

from .conftest import Corpus


def _message(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=80,
            cache_read_input_tokens=600,
            cache_creation_input_tokens=0,
        ),
    )


@dataclass
class FakeClient:
    """Plans the search with `plan`, then answers with `answer` (or raises `error`)."""

    answer: dict[str, Any] | str
    plan: dict[str, Any] = field(default_factory=lambda: {"search_text": "yellow", "exclude": []})
    error: Exception | None = None
    stop_reason: str = "end_turn"
    requests: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])

    @property
    def messages(self) -> FakeClient:
        return self

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(kwargs)
        if kwargs["output_config"]["format"]["schema"] == PLAN_SCHEMA:
            return _message(json.dumps(self.plan))
        if self.error is not None:
            raise self.error
        body = self.answer if isinstance(self.answer, str) else json.dumps(self.answer)
        return _message(body, self.stop_reason)


def fake_photo(hit: SearchHit) -> dict[str, Any]:
    return {"type": "image", "source": {"type": "url", "url": f"https://x/{hit.id}.webp"}}


def qa(corpus: Corpus, client: FakeClient, **kwargs: Any) -> CollectionQA:
    return CollectionQA(client, corpus.service(), fake_photo, **kwargs)


def yellow_id(corpus: Corpus) -> int:
    return next(
        h.id
        for h in corpus.service().search_by_text("yellow", k=10).hits
        if h.record.filename == "yellow.jpg"
    )


def test_an_answer_cites_the_photos_shown(corpus: Corpus) -> None:
    shown = yellow_id(corpus)
    client = FakeClient(
        {
            "answer": "The photos are plain yellow.",
            "answerable": True,
            "claims": [{"text": "One photo is plain yellow", "photos": [1, 1, 13]}],
        }
    )
    budget = MemoryBudget(1.0)
    answer = qa(corpus, client, budget=budget).ask("  what colour are the  photos? ")
    assert answer.source == "llm"
    assert answer.question == "what colour are the photos?"
    assert answer.search_text == "yellow"
    assert answer.hits[0].id == shown
    assert answer.answerable
    assert [c.image_ids for c in answer.claims] == [
        [shown]
    ]  # photo 1 is its id; repeat and photo 13 dropped
    assert answer.dropped_citations == 1
    assert answer.cost_usd > 0
    # Both calls (the search plan and the answer) were charged, each rounded to a micro-dollar.
    assert abs(sum(budget.spent.values()) - answer.cost_usd * 1e6) <= 1
    # The request: every photo as an image with its id and labels, then the question.
    content = client.requests[1]["messages"][0]["content"]
    assert content[0]["type"] == "image"
    assert content[1]["text"].startswith(f"Photo 1: id {shown}; labels:")
    assert content[-1]["text"] == "<question>what colour are the photos?</question>"
    assert client.requests[1]["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_claims_without_valid_citations_make_it_unanswerable(corpus: Corpus) -> None:
    client = FakeClient(
        {
            "answer": "Penguins.",
            "answerable": True,
            "claims": [{"text": "x", "photos": [0, 13]}],
        }
    )
    answer = qa(corpus, client).ask("what penguins are there?")
    assert not answer.answerable
    assert answer.claims == []


def test_an_unanswerable_question_keeps_no_claims(corpus: Corpus) -> None:
    client = FakeClient(
        {
            "answer": "These photos cannot show who this is.",
            "answerable": False,
            "claims": [{"text": "x", "photos": [1]}],
        }
    )
    answer = qa(corpus, client).ask("who is in the yellow photo?")
    assert answer.source == "llm"
    assert not answer.answerable
    assert answer.claims == []


@pytest.mark.parametrize(
    ("client", "error"),
    [
        (FakeClient({}, error=TimeoutError()), "TimeoutError"),
        (FakeClient("not json"), "invalid answer: JSONDecodeError"),
        (
            FakeClient({"answer": "", "answerable": True, "claims": []}),
            "invalid answer: ValidationError",
        ),
        (
            FakeClient({"answer": "x", "answerable": True, "claims": []}, stop_reason="max_tokens"),
            "stop_reason max_tokens",
        ),
    ],
)
def test_failures_return_the_photos_without_an_answer(
    corpus: Corpus, client: FakeClient, error: str
) -> None:
    answer = qa(corpus, client).ask("what is yellow?")
    assert answer.source == "fallback"
    assert answer.error == error
    assert answer.hits
    assert not answer.answerable
    assert answer.claims == []


def test_a_spent_budget_makes_no_calls(corpus: Corpus) -> None:
    client = FakeClient({"answer": "x", "answerable": True, "claims": []})
    answer = qa(corpus, client, budget=MemoryBudget(0)).ask("yellow")
    assert client.requests == []
    assert answer.error == "daily budget spent"
    assert answer.search_text == "yellow"  # searched as typed


def test_questions_are_limited() -> None:
    with pytest.raises(ValueError, match="1 to 300"):
        CollectionQA(FakeClient({}), None, fake_photo).ask("x" * 301)  # type: ignore[arg-type]


def test_photo_blocks(corpus: Corpus) -> None:
    hit = corpus.service().search_by_text("yellow", k=1).hits[0]
    assert url_photos("https://cdn.example/thumbs/")(hit)["source"] == {
        "type": "url",
        "url": f"https://cdn.example/thumbs/{hit.id}.webp",
    }
    local = local_photos(corpus.paths.thumbs)(hit)
    assert local["source"]["media_type"] == "image/webp"
    assert local["source"]["data"]


def test_api_ask(corpus: Corpus) -> None:
    shown = yellow_id(corpus)
    client = FakeClient(
        {
            "answer": "Yellow.",
            "answerable": True,
            "claims": [{"text": "It is yellow", "photos": [1]}],
        }
    )

    def app(model: str) -> TestClient:
        return TestClient(
            create_app(
                Settings(data_dir=corpus.paths.root, ask_model=model),
                service_factory=lambda _: corpus.service(),
                qa_factory=lambda s, svc: CollectionQA(client, svc, fake_photo, model=s.ask_model),
            )
        )

    with app("") as api:
        off = api.get("/api/v1/ask", params={"q": "what is yellow?"})
        assert off.status_code == 400
        assert off.json()["error"]["code"] == "no_ask"
    with app("claude-haiku-5-5") as api:
        body = api.get("/api/v1/ask", params={"q": "what is yellow?"}).json()
        assert body["answer"] == "Yellow."
        assert body["answerable"] is True
        assert body["claims"] == [{"text": "It is yellow", "image_ids": [shown]}]
        assert body["results"][0]["id"] == shown
        assert body["info"]["search_text"] == "yellow"
        assert api.get("/api/v1/ask", params={"q": "x" * 301}).status_code in (400, 422)
