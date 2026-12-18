"""Record real Claude conversations once, replay them in CI with no key and no index.

A cassette holds, for one agent conversation or one question, every request the code sent
to Claude, every raw response, every call it made to the search service with its result,
and the outcome. Replaying feeds the saved responses and search results back through the
real SearchAgent / CollectionQA and checks that

- each request the code builds is the request that was recorded (so a change to the
  messages, tools, schemas or tool results is caught), and
- the outcome (reply, photos, tool calls, claims, cost) is the same.

The recording also stores the prompts' versions; tests/test_cassettes.py fails when a
prompt changes until the cassettes are recorded again (scripts/record_cassettes.py).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any, cast

from anthropic.types import Message
from pydantic import BaseModel

from imgsearch.metadata import ImageRecord
from imgsearch.search import SearchHit, SearchResult


def plain(value: Any) -> Any:
    """`value` as plain JSON data: SDK objects dumped, tuples as lists, keys as strings."""
    if isinstance(value, BaseModel):
        return plain(value.model_dump(mode="json", exclude_none=True))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in cast("dict[Any, Any]", value).items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in cast("list[Any]", value)]
    return value


def version(*parts: object) -> str:
    """A short hash of prompts and schemas: changes whenever any of them does."""
    text = json.dumps([plain(p) for p in parts], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def prompt_versions() -> dict[str, str]:
    from imgsearch import agent, rag, understand

    return {
        "agent": version(agent.SYSTEM_PROMPT, agent.TOOLS),
        "ask": version(rag.SYSTEM_PROMPT, rag.SCHEMA),
        "understand": understand.PROMPT_VERSION,
    }


# Claude -------------------------------------------------------------------------------


class RecordingClient:
    """Wraps anthropic.Anthropic: passes each call through and keeps request and response."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self.calls: list[dict[str, Any]] = []

    @property
    def messages(self) -> RecordingClient:
        return self

    def create(self, **params: Any) -> Any:
        params.pop("timeout", None)
        request = plain(params)  # now: the code appends to `messages` after the call
        message = self.client.messages.create(**params)
        self.calls.append({"request": request, "response": plain(message)})
        return message


class ReplayMismatchError(AssertionError):
    pass


class ReplayClient:
    """Answers with the recorded responses, in order, and checks each request matches.
    The code under test treats any client error as an API failure and falls back, so the
    first mismatch is also kept in `mismatch` for replay() to raise afterwards."""

    def __init__(self, calls: Sequence[dict[str, Any]]) -> None:
        self.calls = list(calls)
        self.used = 0
        self.mismatch: ReplayMismatchError | None = None

    def _fail(self, message: str) -> ReplayMismatchError:
        error = ReplayMismatchError(message)
        self.mismatch = self.mismatch or error
        return error

    @property
    def messages(self) -> ReplayClient:
        return self

    def create(self, **params: Any) -> Message:
        params.pop("timeout", None)
        if self.used >= len(self.calls):
            raise self._fail(f"an extra call to Claude (call {self.used + 1})")
        call = self.calls[self.used]
        self.used += 1
        sent = plain(params)
        if sent != call["request"]:
            raise self._fail(
                f"call {self.used} differs: {_first_difference(call['request'], sent)}"
            )
        return Message.model_validate(call["response"])


def _first_difference(recorded: Any, sent: Any, path: str = "") -> str:
    """Where two JSON values first differ, for the failure message."""
    if isinstance(recorded, dict) and isinstance(sent, dict):
        a, b = cast("dict[str, Any]", recorded), cast("dict[str, Any]", sent)
        for key in sorted(set(a) | set(b)):
            if a.get(key) != b.get(key):
                return _first_difference(a.get(key), b.get(key), f"{path}.{key}")
    if isinstance(recorded, list) and isinstance(sent, list):
        a_list, b_list = cast("list[Any]", recorded), cast("list[Any]", sent)
        if len(a_list) == len(b_list):
            for i, (x, y) in enumerate(zip(a_list, b_list, strict=True)):
                if x != y:
                    return _first_difference(x, y, f"{path}[{i}]")
    shown = (json.dumps(recorded)[:200], json.dumps(sent)[:200])
    return f"{path or 'request'}: recorded {shown[0]}, sent {shown[1]}"


# The search service -------------------------------------------------------------------


def _hit(data: dict[str, Any]) -> SearchHit:
    return SearchHit(id=data["id"], score=data["score"], record=ImageRecord(**data["record"]))


def _encode(method: str, result: Any) -> Any:
    if isinstance(result, SearchResult):
        return {"hits": [asdict(h) for h in result.hits]}  # timings are not replayed
    if method == "get_many":
        return [asdict(r) if r is not None else None for r in result]
    return plain(result)


def _decode(method: str, data: Any) -> Any:
    if method in {"search_by_text", "search_similar"}:
        return SearchResult(hits=[_hit(h) for h in data["hits"]])
    if method == "get_many":
        return [ImageRecord(**r) if r is not None else None for r in data]
    if method in {"labels_of", "categories_of"}:
        return {int(k): v for k, v in data.items()}
    return data


SERVICE_METHODS = ("search_by_text", "search_similar", "labels_of", "categories_of")


class RecordingService:
    """Wraps a SearchService: passes the calls the agent and the Q&A make through and
    keeps each one's arguments and result."""

    def __init__(self, service: Any) -> None:
        self.service = service
        self.calls: list[dict[str, Any]] = []
        self.store = SimpleNamespace(get_many=self._method("get_many", service.store.get_many))
        for name in SERVICE_METHODS:
            setattr(self, name, self._method(name, getattr(service, name)))

    def _method(self, name: str, function: Any) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            result = function(*args, **kwargs)
            self.calls.append(
                {
                    "method": name,
                    "args": plain(list(args)),
                    "kwargs": plain(kwargs),
                    "result": _encode(name, result),
                }
            )
            return result

        return call


class ReplayService:
    """Gives back the recorded results, in order, and checks the arguments match."""

    def __init__(self, calls: Sequence[dict[str, Any]]) -> None:
        self.calls = list(calls)
        self.used = 0
        self.mismatch: ReplayMismatchError | None = None
        self.store = SimpleNamespace(get_many=self._method("get_many"))
        for name in SERVICE_METHODS:
            setattr(self, name, self._method(name))

    def _method(self, name: str) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            if self.used >= len(self.calls):
                self.mismatch = self.mismatch or ReplayMismatchError(
                    f"an extra search call: {name}{args}"
                )
                raise self.mismatch
            call = self.calls[self.used]
            self.used += 1
            got = {"method": name, "args": plain(list(args)), "kwargs": plain(kwargs)}
            want = {k: call[k] for k in got}
            if got != want:
                error = ReplayMismatchError(
                    f"search call {self.used} differs: recorded {want}, made {got}"
                )
                self.mismatch = self.mismatch or error
                raise error
            return _decode(name, call["result"])

        return call


# Running a case -----------------------------------------------------------------------

# Thumbnails as the deployed site sends them to Claude (by URL), so requests are the same
# wherever the cassettes are recorded or replayed.
PHOTO_BASE = "https://dap1wv4o20mbb.cloudfront.net/thumbs"


def run_case(case: dict[str, Any], client: Any, service: Any, model: str) -> dict[str, Any]:
    """Run one cassette case (an agent conversation or a question) and return its outcome.
    An agent case is a list of the person's messages; each reply, with the photos it
    showed, goes back with the next message, as the web app sends it."""
    from imgsearch.agent import SearchAgent, Turn
    from imgsearch.rag import CollectionQA, url_photos

    if case["kind"] == "ask":
        qa = CollectionQA(client, service, url_photos(PHOTO_BASE), model=model)
        answer = qa.ask(case["question"])
        return {
            "search_text": answer.search_text,
            "exclude": answer.exclude,
            "photos": [h.id for h in answer.hits],
            "answer": answer.answer,
            "answerable": answer.answerable,
            "claims": [c.model_dump() for c in answer.claims],
            "source": answer.source,
            "error": answer.error,
            "dropped_citations": answer.dropped_citations,
            "usage": answer.usage,
            "cost_usd": round(answer.cost_usd, 8),
        }
    agent = SearchAgent(client, service, model=model)
    turns: list[Turn] = []
    replies: list[dict[str, Any]] = []
    for text in case["messages"]:
        turns.append(Turn("user", text))
        reply = agent.reply(turns)
        turns.append(Turn("assistant", reply.text, [h.id for h in reply.hits]))
        replies.append(
            {
                "text": reply.text,
                "photos": [h.id for h in reply.hits],
                "tool_calls": [asdict(c) for c in reply.tool_calls],
                "source": reply.source,
                "error": reply.error,
                "model_calls": reply.model_calls,
                "usage": reply.usage,
                "cost_usd": round(reply.cost_usd, 8),
            }
        )
    return {"replies": replies}


def replay(cassette: dict[str, Any]) -> dict[str, Any]:
    """Run a recorded case on its saved responses; raises ReplayMismatchError if the code
    sends a different request or makes a different search, or uses fewer calls."""
    client = ReplayClient(cassette["claude"])
    service = ReplayService(cassette["search"])
    outcome = run_case(cassette["case"], client, service, cassette["model"])
    for mismatch in (client.mismatch, service.mismatch):
        if mismatch is not None:
            raise mismatch
    if client.used != len(client.calls):
        raise ReplayMismatchError(
            f"{len(client.calls) - client.used} recorded Claude call(s) unused"
        )
    if service.used != len(service.calls):
        raise ReplayMismatchError(
            f"{len(service.calls) - service.used} recorded search call(s) unused"
        )
    return outcome
