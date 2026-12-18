"""HTTP API tests, including regression tests for MSc bugs 4, 6 and 7."""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.main import create_app
from imgsearch.config import Settings
from imgsearch.search import SearchService

from .conftest import Corpus, image_bytes, solid, split


def app_for(corpus: Corpus, service: SearchService | None = None, **settings: Any) -> FastAPI:
    svc = service or corpus.service()
    return create_app(
        Settings(data_dir=corpus.paths.root, **settings), service_factory=lambda _: svc
    )


def client_for(corpus: Corpus, **settings: Any) -> TestClient:
    return TestClient(app_for(corpus, **settings), raise_server_exceptions=False)


@pytest.fixture
def client(corpus: Corpus) -> Iterator[TestClient]:
    with client_for(corpus) as c:
        yield c


def upload(client: TestClient, data: bytes, **form: str):  # return type: TestClient's response
    return client.post(
        "/api/v1/search/image", files={"image": ("q.jpg", data, "image/jpeg")}, data=form
    )


def test_health_and_ready(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    ready = client.get("/readyz").json()
    versions = ready.pop("index_versions")
    assert ready == {
        "status": "ready",
        "images": 10,
        "image_encoder": "fake-image",
        "text_encoder": "fake-text",
    }
    assert set(versions) == {"fake-image", "fake-text"}
    assert all(v.endswith("-flat-10") for v in versions.values())


def test_text_search(client: TestClient) -> None:
    body = client.get("/api/v1/search/text", params={"q": "yellow", "k": 2}).json()
    assert body["results"][0]["filename"] == "yellow.jpg"
    assert set(body["timings_ms"]) == {"encode", "search", "metadata"}
    first = body["results"][0]
    assert first["thumbnail_url"] == f"/thumbs/{first['id']}.webp"


def test_image_search_returns_metadata(client: TestClient) -> None:
    """MSc bug 4: captions fetched from the database were blanked before responding."""
    res = upload(client, image_bytes(solid("red")), k="3")
    assert res.status_code == 200
    top = res.json()["results"][0]
    assert top["filename"] == "red.jpg"
    assert top["caption"] == "a red square"
    assert top["colours"] == {"red": 1.0}


def test_image_search_with_colour_filter(client: TestClient) -> None:
    res = upload(client, image_bytes(split("green", "yellow")), k="10", colour="red")
    names = [r["filename"] for r in res.json()["results"]]
    assert sorted(names) == ["red.jpg", "red_blue.png"]


def _snapshot(*roots: Path) -> set[str]:
    return {str(p) for root in roots for p in root.rglob("*")}


def test_uploads_are_never_written_to_disk(corpus: Corpus, client: TestClient) -> None:
    """MSc bug 6: query images were saved into the publicly served processed/ folder under
    the uploaded file name, so concurrent uploads with the same name collided."""
    tmp = Path(tempfile.gettempdir())
    before_data, before_tmp = _snapshot(corpus.paths.root), set(tmp.iterdir())
    for _ in range(3):
        assert upload(client, image_bytes(solid("blue"))).status_code == 200
    assert _snapshot(corpus.paths.root) == before_data
    assert set(tmp.iterdir()) - before_tmp == set()


@pytest.mark.parametrize(
    ("data", "status", "code"),
    [
        (b"not an image", 400, "invalid_image"),
        (b"", 400, "empty"),
        (image_bytes(solid("red"), "GIF"), 400, "unsupported_format"),
    ],
)
def test_bad_uploads(client: TestClient, data: bytes, status: int, code: str) -> None:
    res = upload(client, data)
    assert res.status_code == status
    assert res.json() == {"error": {"code": code, "message": res.json()["error"]["message"]}}


def test_upload_limits(corpus: Corpus) -> None:
    big = image_bytes(solid("red", (300, 300)))
    with client_for(corpus, max_upload_bytes=len(big) - 1, max_image_pixels=10_000) as c:
        res = upload(c, big)
        assert res.status_code == 413
        assert res.json()["error"]["code"] == "too_large"
        res = upload(c, image_bytes(solid("red", (200, 200))))
        assert res.status_code == 400
        assert res.json()["error"]["code"] == "too_many_pixels"


def test_validation_and_not_found_use_the_error_shape(client: TestClient) -> None:
    res = client.get("/api/v1/search/text", params={"q": "x", "k": 0})
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "validation_error"
    assert res.json()["error"]["message"].startswith("query.k")
    res = client.get("/api/v1/search/text", params={"q": "x", "colour": "mauve"})
    assert res.status_code == 422
    res = client.get("/api/v1/search/text")
    assert res.status_code == 422
    res = client.get("/no/such/route")
    assert res.status_code == 404
    assert res.json() == {"error": {"code": "not_found", "message": "Not Found"}}
    assert client.get("/api/v1/images/99999").json()["error"]["code"] == "not_found"


def test_unexpected_errors_do_not_leak(corpus: Corpus, monkeypatch: pytest.MonkeyPatch) -> None:
    """MSc bug 7: exception strings were returned to clients, and Flask ran with debug=True."""
    service = corpus.service()
    app = app_for(corpus, service)
    with TestClient(app, raise_server_exceptions=False) as c:

        def boom(*_: object, **__: object) -> None:
            raise RuntimeError("secret internal detail")

        monkeypatch.setattr(service, "search_by_text", boom)
        res = c.get("/api/v1/search/text", params={"q": "x"})
        assert res.status_code == 500
        assert res.json() == {
            "error": {"code": "internal_error", "message": "internal server error"}
        }
        assert "secret" not in res.text
        assert app.debug is False


def test_cors_is_off_by_default_and_allowlisted_when_set(
    corpus: Corpus, client: TestClient
) -> None:
    origin = {"Origin": "https://evil.example"}
    assert "access-control-allow-origin" not in client.get("/healthz", headers=origin).headers
    with client_for(corpus, cors_origins=["https://demo.example"]) as c:
        ok = c.get("/healthz", headers={"Origin": "https://demo.example"})
        assert ok.headers["access-control-allow-origin"] == "https://demo.example"
        assert "access-control-allow-origin" not in c.get("/healthz", headers=origin).headers


def test_request_id(client: TestClient) -> None:
    assert (
        client.get("/healthz", headers={"x-request-id": "abc-123"}).headers["x-request-id"]
        == "abc-123"
    )
    generated = client.get("/healthz", headers={"x-request-id": "bad id\n<script>"}).headers[
        "x-request-id"
    ]
    assert len(generated) == 32
    assert generated.isalnum()


def test_thumbnails_and_image_lookup(client: TestClient) -> None:
    hit = client.get("/api/v1/search/text", params={"q": "red", "k": 1}).json()["results"][0]
    thumb = client.get(hit["thumbnail_url"])
    assert thumb.status_code == 200
    assert thumb.headers["content-type"] == "image/webp"
    assert client.get("/thumbs/99999.webp").status_code == 404
    assert client.get("/thumbs/..%2Fmetadata.sqlite.webp").status_code in {404, 422}
    assert client.get(f"/api/v1/images/{hit['id']}").json()["filename"] == hit["filename"]


def test_fallback_page_is_served_without_a_web_build(corpus: Corpus, tmp_path: Path) -> None:
    with client_for(corpus, web_dir=tmp_path / "missing") as c:
        res = c.get("/")
        assert res.status_code == 200
        assert "Image search" in res.text
        assert c.get("/assets/index.js").status_code == 404


def test_web_app_and_its_assets_are_served(corpus: Corpus, tmp_path: Path) -> None:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text('<div id="root"></div>', encoding="utf-8")
    (tmp_path / "assets" / "index-abc123.js").write_text("console.log(1)", encoding="utf-8")
    with client_for(corpus, web_dir=tmp_path) as c:
        page = c.get("/")
        assert page.text == '<div id="root"></div>'
        assert page.headers["cache-control"] == "no-cache"
        asset = c.get("/assets/index-abc123.js")
        assert asset.status_code == 200
        assert "immutable" in asset.headers["cache-control"]
        assert asset.headers["content-type"].startswith("text/javascript")
        assert c.get("/assets/../index.html").status_code == 404


def test_service_is_built_once_per_app(corpus: Corpus) -> None:
    built: list[int] = []

    def factory(_: Settings) -> SearchService:
        built.append(1)
        return corpus.service()

    make: Callable[..., object] = create_app
    with TestClient(make(Settings(data_dir=corpus.paths.root), service_factory=factory)) as c:  # type: ignore[arg-type]
        for _ in range(3):
            c.get("/api/v1/search/text", params={"q": "red"})
    assert built == [1]


def test_thumbnails_can_come_from_a_cdn(corpus: Corpus) -> None:
    with client_for(corpus, thumbnail_base_url="https://cdn.example/thumbs/") as c:
        hits = c.get("/api/v1/search/text", params={"q": "red", "k": 2}).json()["results"]
        assert all(h["thumbnail_url"] == f"https://cdn.example/thumbs/{h['id']}.webp" for h in hits)
        one = c.get(f"/api/v1/images/{hits[0]['id']}").json()
        assert one["thumbnail_url"].startswith("https://cdn.example/thumbs/")


def _request_records(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    records = [json.loads(r.getMessage()) for r in caplog.records if r.name == "imgsearch.api"]
    return [r for r in records if r.get("event") == "request"]


def test_each_api_request_logs_its_stage_timings(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    """One JSON line per API request with the stage timings, for p50/p99 per stage from
    the logs; it holds neither the query nor the upload."""
    caplog.set_level(logging.INFO, logger="imgsearch.api")
    client.get("/api/v1/search/text", params={"q": "a very secret query", "k": "3"})
    upload(client, image_bytes(solid("red")), k="3")
    client.get("/api/v1/search/text", params={"q": ""})  # invalid: logged, no stages
    client.get("/healthz")  # not an API request: not logged
    text, image, invalid = _request_records(caplog)
    assert (text["method"], text["path"], text["status"]) == ("GET", "/api/v1/search/text", 200)
    assert set(text["stages"]) == {"encode", "search", "metadata"}
    assert text["ms"] >= sum(text["stages"].values())
    assert set(image["stages"]) == {"decode", "encode", "search", "metadata"}
    assert (invalid["status"], invalid["stages"]) == (422, {})
    assert all(len(r["id"]) == 32 for r in (text, image, invalid))
    assert "secret" not in caplog.text


def test_security_headers(corpus: Corpus, tmp_path: Path) -> None:
    web = tmp_path / "web"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><title>t</title>", encoding="utf-8")
    (web / "assets" / "app-1.js").write_text("export {};", encoding="utf-8")
    thumbs = "https://cdn.example.net/thumbs"
    with client_for(corpus, web_dir=web, thumbnail_base_url=thumbs) as c:
        page = c.get("/")
        api = c.get("/api/v1/search/text", params={"q": "red"})
        asset = c.get("/assets/app-1.js")
        docs = c.get("/docs")
        secure = c.get("/healthz", headers={"x-forwarded-proto": "https"})
    for res in (page, api, asset, docs):
        assert res.headers["x-content-type-options"] == "nosniff"
        assert res.headers["x-frame-options"] == "DENY"
        assert res.headers["referrer-policy"] == "strict-origin-when-cross-origin"
        assert "camera=()" in res.headers["permissions-policy"]
        assert "strict-transport-security" not in res.headers  # plain http here
    policy = dict(
        part.split(" ", 1) for part in page.headers["content-security-policy"].split("; ")
    )
    assert policy["script-src"] == "'self'"  # no inline or remote script
    assert policy["img-src"] == "'self' blob: data: https://cdn.example.net"
    assert policy["frame-ancestors"] == "'none'"
    assert api.headers["content-security-policy"] == "default-src 'none'; frame-ancestors 'none'"
    assert asset.headers["content-security-policy"] == "default-src 'none'; frame-ancestors 'none'"
    assert "content-security-policy" not in docs.headers  # Swagger UI loads from a CDN
    assert secure.headers["strict-transport-security"] == "max-age=31536000"


def test_fallback_page_policy_allows_its_inline_code(corpus: Corpus, tmp_path: Path) -> None:
    with client_for(corpus, web_dir=tmp_path / "missing") as c:
        policy = c.get("/").headers["content-security-policy"]
    assert "script-src 'self' 'unsafe-inline'" in policy
    assert "frame-ancestors 'none'" in policy


def test_browser_tests_use_the_same_page_policy() -> None:
    """web/vite.config.ts serves the Playwright tests with the API's page policy."""
    import re

    from apps.api.main import page_csp

    config = (Path(__file__).resolve().parent.parent / "web" / "vite.config.ts").read_text(
        encoding="utf-8"
    )
    block = config[config.index("const CSP =") : config.index(";\n", config.index("const CSP ="))]
    assert "".join(re.findall(r'"([^"]*)"', block)) == page_csp("/thumbs")


def test_oversized_requests_are_refused_before_reading(corpus: Corpus) -> None:
    with client_for(corpus, max_upload_bytes=1000) as c:
        res = c.post(
            "/api/v1/search/image",
            content=b"x" * 10,  # what is sent does not matter: the declared size does
            headers={"content-length": str(1000 + 64 * 1024 + 1), "content-type": "image/jpeg"},
        )
    assert res.status_code == 413
    assert res.json()["error"]["code"] == "too_large"
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-request-id"]


def test_origin_secret_refuses_requests_that_skip_the_edge(corpus: Corpus) -> None:
    with client_for(corpus, origin_secret="s3cret-value") as c:  # noqa: S106 (a test value)
        assert c.get("/healthz").status_code == 200  # the adapter's readiness check
        for headers in ({}, {"x-origin-auth": "wrong"}, {"x-origin-auth": ""}):
            res = c.get("/api/v1/search/text", params={"q": "red"}, headers=headers)
            assert res.status_code == 403, headers
            assert res.json()["error"]["code"] == "forbidden"
            assert res.headers["x-content-type-options"] == "nosniff"
        assert c.get("/", headers={}).status_code == 403
        ok = c.get(
            "/api/v1/search/text", params={"q": "red"}, headers={"x-origin-auth": "s3cret-value"}
        )
        assert ok.status_code == 200
    with client_for(corpus) as c:  # no secret configured: no check
        assert c.get("/api/v1/search/text", params={"q": "red"}).status_code == 200


def test_origin_secret_is_read_once_and_fails_closed() -> None:
    from apps.api.main import OriginGate

    calls: list[str] = []

    def load(name: str) -> str:
        calls.append(name)
        return "from-ssm"

    gate = OriginGate("", "/imgsearch/origin-secret", load=load)
    assert gate.enabled
    assert not gate.allows("/api/v1/stats", None)
    assert gate.allows("/api/v1/stats", "from-ssm")
    assert not gate.allows("/api/v1/stats", "from-ssm-not")
    assert calls == ["/imgsearch/origin-secret"]

    def broken(name: str) -> str:
        raise RuntimeError("no access")

    failing = OriginGate("", "/imgsearch/origin-secret", load=broken)
    assert not failing.allows("/api/v1/stats", "anything")
    assert failing.allows("/healthz", None)
    assert not OriginGate("", "").enabled


def test_agent_requests_are_bounded_while_parsing(corpus: Corpus) -> None:
    with client_for(corpus) as c:
        many = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}] * 11
        long_reply = [{"role": "assistant", "content": "y" * 3000}]
        many_ids = [{"role": "assistant", "content": "y", "results": list(range(1000))}]
        for messages in (many, long_reply, many_ids):
            res = c.post("/api/v1/agent", json={"messages": messages})
            assert res.status_code == 422, messages[0]
            assert res.json()["error"]["code"] == "validation_error"


def test_structured_records_are_logged_as_json_lines() -> None:
    from apps.api.main import LogFormatter

    def line(message: str) -> str:
        record = logging.LogRecord("imgsearch.api", logging.INFO, __file__, 1, message, None, None)
        return LogFormatter().format(record)

    record = json.loads(line('{"event": "search_agent", "cost_usd": 0.0004}'))
    assert record == {
        "level": "INFO",
        "logger": "imgsearch.api",
        "event": "search_agent",
        "cost_usd": 0.0004,
    }
    assert line("loaded 5 images") == "INFO imgsearch.api: loaded 5 images"
    assert line("{not json") == "INFO imgsearch.api: {not json"
