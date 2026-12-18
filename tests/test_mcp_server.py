"""The MCP server: tools listed by scope, results matching the search service, errors as tool
errors, and bearer tokens limited to their scopes. Clients connect in process (the SDK's
in-memory transport); the API is the real app over a test client. Skipped unless the
`integrations` group is installed."""

from __future__ import annotations

import json
from collections.abc import Callable, Coroutine, Iterator
from typing import Any, cast

import anyio
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("mcp")

from integrations.mcp_server import (
    Api,
    ScopeError,
    StaticTokenVerifier,
    build_server,
    hash_token,
    main,
    new_token,
    require,
    transport_security,
)
from mcp.client import Client
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken

from apps.api.main import create_app
from imgsearch.config import Settings

from .conftest import Corpus

BASE = "http://testserver"


@pytest.fixture
def api(corpus: Corpus) -> Iterator[Api]:
    app = create_app(
        Settings(data_dir=corpus.paths.root), service_factory=lambda _: corpus.service()
    )
    with TestClient(app, base_url=BASE) as client:
        yield Api(BASE, client)


def run[T](fn: Callable[[], Coroutine[Any, Any, T]]) -> T:
    return anyio.run(fn)


def structured(result: Any) -> Any:
    """A tool's return value: structured content when present, else its JSON text."""
    content: Any = result.structured_content
    if content is None:
        return json.loads(result.content[0].text)
    wrapped = cast(dict[str, Any], content)
    return wrapped.get("result", wrapped)  # a list comes back as {"result": [...]}


def tool_names(api: Api, scopes: tuple[str, ...]) -> set[str]:
    async def go() -> set[str]:
        async with Client(build_server(api, scopes)) as client:
            return {t.name for t in (await client.list_tools()).tools}

    return run(go)


def test_tools_follow_the_scopes(api: Api) -> None:
    assert tool_names(api, ("search",)) == {"search_photos", "get_photo"}
    assert tool_names(api, ("search", "ask")) == {"search_photos", "get_photo", "ask_collection"}
    assert tool_names(api, ("ask",)) == {"ask_collection"}
    with pytest.raises(ValueError, match="unknown scopes"):
        build_server(api, ("search", "admin"))


def test_tools_are_marked_read_only(api: Api) -> None:
    async def go() -> list[Any]:
        async with Client(build_server(api, ("search", "ask"))) as client:
            return [t.annotations for t in (await client.list_tools()).tools]

    for hints in run(go):
        assert hints.read_only_hint is True
        assert hints.destructive_hint is False


def test_search_photos_matches_the_search_service(api: Api, corpus: Corpus) -> None:
    async def go() -> Any:
        async with Client(build_server(api)) as client:
            return await client.call_tool("search_photos", {"query": "a red square", "k": 3})

    result = run(go)
    assert not result.is_error
    photos = structured(result)
    expected = [h.id for h in corpus.service().search_by_text("a red square", k=3).hits]
    assert [p["id"] for p in photos] == expected
    first = photos[0]
    assert first["thumbnail_url"].startswith(BASE + "/thumbs/")  # absolute, for the client
    assert {"labels", "categories", "author", "licence", "score"} <= first.keys()


def test_get_photo_and_errors_come_back_as_tool_errors(api: Api, corpus: Corpus) -> None:
    some_id = corpus.service().search_by_text("a red square", k=1).hits[0].id

    async def go() -> tuple[Any, Any, Any]:
        async with Client(build_server(api)) as client:
            found = await client.call_tool("get_photo", {"image_id": some_id})
            missing = await client.call_tool("get_photo", {"image_id": 999_999})
            empty = await client.call_tool("search_photos", {"query": "   "})
            return found, missing, empty

    found, missing, empty = run(go)
    assert structured(found)["id"] == some_id
    assert missing.is_error
    assert "404" in missing.content[0].text
    assert empty.is_error


def test_ask_collection_reshapes_the_answer() -> None:
    hit = {"id": 7, "score": 0.5, "thumbnail_url": "/thumbs/7.webp", "labels": ["Sled", "Sled"]}
    answer = {
        "answer": "People ride sleds.",
        "answerable": True,
        "claims": [{"text": "People ride sleds.", "image_ids": [7]}],
        "results": [hit],
        "info": {"source": "llm", "model": "claude-haiku-5-5"},
    }

    class Response:
        status_code = 200
        text = ""

        def json(self) -> Any:
            return answer

    class Fake:
        def get(self, url: str, *, params: dict[str, Any]) -> Response:
            assert url == "https://example.test/api/v1/ask"
            assert params == {"q": "what do people ride in the snow?"}
            return Response()

    async def go() -> Any:
        server = build_server(Api("https://example.test", Fake()), ("ask",))
        async with Client(server) as client:
            question = "  what do people ride in the snow? "
            return await client.call_tool("ask_collection", {"question": question})

    out = structured(run(go))
    assert out["claims"] == [{"text": "People ride sleds.", "photo_ids": [7]}]
    assert out["photos"][0]["thumbnail_url"] == "https://example.test/thumbs/7.webp"
    assert out["photos"][0]["labels"] == ["Sled"]  # repeats dropped
    assert out["answered_by"] == "claude-haiku-5-5"


def test_tokens_are_checked_against_their_hashes() -> None:
    token, entry = new_token("desktop", ["search"])
    assert token not in json.dumps(entry)  # only the hash is stored
    verifier = StaticTokenVerifier([entry, {"client": "x", "scopes": ["admin"], "sha256": "0"}])
    assert verifier.scopes() == {"search"}  # unknown scopes are dropped
    found = run(lambda: verifier.verify_token(token))
    assert found is not None
    assert found.client_id == "desktop"
    assert found.scopes == ["search"]
    assert run(lambda: verifier.verify_token(token + "x")) is None
    assert hash_token(token) == entry["sha256"]


def test_a_token_may_only_use_its_scopes() -> None:
    token = AccessToken(token="t", client_id="c", scopes=["search"])  # noqa: S106
    user = AuthenticatedUser(token)
    reset = auth_context_var.set(user)
    try:
        require("search")
        with pytest.raises(ScopeError, match="'ask'"):
            require("ask")
    finally:
        auth_context_var.reset(reset)
    require("ask")  # no token (stdio): the registered tools are the server's scopes


def test_http_requests_need_a_valid_token(api: Api) -> None:
    token, entry = new_token("test", ["search"])
    verifier = StaticTokenVerifier([entry])
    url = "http://127.0.0.1:8765"
    server = build_server(api, verifier.scopes(), token_verifier=verifier, public_url=url)
    app = server.streamable_http_app(transport_security=transport_security(url, "127.0.0.1", 8765))
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "t", "version": "0"},
        },
    }
    headers = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
    with TestClient(app, base_url=url) as client:
        assert client.post("/mcp", json=body, headers=headers).status_code == 401
        bad = {**headers, "authorization": "Bearer nope"}
        assert client.post("/mcp", json=body, headers=bad).status_code == 401
        good = {**headers, "authorization": f"Bearer {token}"}
        assert client.post("/mcp", json=body, headers=good).status_code == 200
        other_host = {**good, "host": "evil.example"}  # DNS rebinding: refused
        assert client.post("/mcp", json=body, headers=other_host).status_code == 421


def test_new_token_command_prints_a_token_and_its_entry(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["new-token", "--client", "laptop", "--scopes", "search,ask"]) == 0
    token, entry_line = capsys.readouterr().out.strip().splitlines()
    entry = json.loads(entry_line)
    assert entry["client"] == "laptop"
    assert entry["scopes"] == ["search", "ask"]
    assert entry["sha256"] == hash_token(token)
