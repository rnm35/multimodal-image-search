"""A split index searched through shards returns what the whole index returns."""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from imgsearch.cli import main
from imgsearch.colour_index import ColourIndex
from imgsearch.config import Settings
from imgsearch.search import MAX_K, SHARD_MAX_K, CorpusInconsistentError, SearchService
from imgsearch.shards import (
    MANIFEST_FILE,
    ShardError,
    ShardService,
    Transport,
    lambda_transport,
    merge,
    pack_vector,
    shard_root,
    split_corpus,
    unwrap_lambda_reply,
)

from .conftest import Corpus, solid, split

QUERIES = ["red", "blue", "a yellow thing", "white", "something else entirely"]


def shard_services(corpus: Corpus, shards: int) -> list[ShardService]:
    split_corpus(corpus.paths, shards)
    return [ShardService(shard_root(corpus.paths.root, n), SHARD_MAX_K) for n in range(shards)]


def router(corpus: Corpus, transports: list[Transport]) -> SearchService:
    return SearchService(corpus.paths, corpus.image_encoder, corpus.text_encoder, shards=transports)


def hits(result: Any) -> list[tuple[int, float]]:
    return [(h.id, round(h.score, 5)) for h in result.hits]


@pytest.mark.parametrize("shards", [1, 2, 3])
def test_sharded_search_matches_the_whole_index(corpus: Corpus, shards: int) -> None:
    whole = corpus.service()
    sharded = router(corpus, [s.handle for s in shard_services(corpus, shards)])
    assert len(sharded) == len(whole) == 10
    for q in QUERIES:
        assert hits(sharded.search_by_text(q, k=4)) == hits(whole.search_by_text(q, k=4))
        for colour in ("red", "blue", "white", "purple"):
            assert hits(sharded.search_by_text(q, k=4, colour=colour)) == hits(
                whole.search_by_text(q, k=4, colour=colour)
            )
    query = split("red", "blue")
    assert hits(sharded.search_by_image(query, k=10)) == hits(whole.search_by_image(query, k=10))
    assert hits(sharded.search_combined(query, "green", k=5)) == hits(
        whole.search_combined(query, "green", k=5)
    )
    assert hits(sharded.browse_colour("red")) == hits(whole.browse_colour("red"))


def test_exclusions_work_through_shards(corpus: Corpus) -> None:
    # Exclusions search EXCLUDE_DEPTH deep, past the public k limit: shards must accept it.
    whole = corpus.service()
    sharded = router(corpus, [s.handle for s in shard_services(corpus, 2)])
    for q, exclude in [("yellow", ["green"]), ("a red thing", ["blue", "white"])]:
        expected = hits(whole.search_by_text(q, k=8, exclude=exclude))
        assert hits(sharded.search_by_text(q, k=8, exclude=exclude)) == expected


def test_shards_split_the_ids_and_the_colours(corpus: Corpus) -> None:
    services = shard_services(corpus, 2)
    manifest = json.loads((corpus.paths.root / MANIFEST_FILE).read_text("utf-8"))
    held = [set(s.indexes["fake-text"].ids().tolist()) for s in services]
    assert held[0].isdisjoint(held[1])
    assert held[0] | held[1] == set(range(1, 11))
    assert [len(h) for h in held] == [5, 5]
    assert manifest["shards"][0]["ids"] == [1, 5]
    whole = ColourIndex.load(corpus.paths.colours)
    for service, ids in zip(services, held, strict=True):
        red = set(service.colours.allowed("red").ids().tolist())
        assert red == set(whole.allowed("red").ids().tolist()) & ids


def test_timings_include_each_shard(corpus: Corpus) -> None:
    sharded = router(corpus, [s.handle for s in shard_services(corpus, 2)])
    timings = sharded.search_by_text("red").timings_ms
    assert {"encode", "search", "metadata", "shard0_search", "shard1_call"} <= set(timings)


def test_merge_keeps_the_best_and_skips_padding() -> None:
    scores, ids = merge(
        [
            (np.array([[0.9, 0.5, -np.inf]]), np.array([[4, 2, -1]])),
            (np.array([[0.7, 0.5]]), np.array([[9, 1]])),
        ],
        k=3,
    )
    assert ids.tolist() == [[4, 9, 1]]  # equal scores: lower id first
    assert scores.tolist()[0][:2] == pytest.approx([0.9, 0.7])
    assert merge([(np.array([[0.1]]), np.array([[3]]))], k=5)[1].tolist() == [[3]]


def test_counts_that_do_not_match_the_metadata_are_refused(corpus: Corpus) -> None:
    services = shard_services(corpus, 2)
    path = corpus.paths.root / MANIFEST_FILE
    manifest = json.loads(path.read_text("utf-8"))
    manifest["shards"][1]["indexes"]["fake-text"]["count"] = 4
    path.write_text(json.dumps(manifest), "utf-8")
    with pytest.raises(CorpusInconsistentError):
        router(corpus, [s.handle for s in services])


def test_a_shard_holding_another_version_is_found(corpus: Corpus) -> None:
    services = shard_services(corpus, 2)
    sharded = router(corpus, [s.handle for s in services])
    assert len(sharded.check_shards()) == 2
    services[1].versions["fake-text"] = "something-else"
    with pytest.raises(ShardError, match="shard 1"):
        sharded.check_shards()


def test_shard_requests_are_validated(corpus: Corpus) -> None:
    service = shard_services(corpus, 1)[0]
    vector = pack_vector(np.ones(192, dtype=np.float32))
    good = {"op": "search", "encoder": "fake-text", "vector": vector, "k": 3}
    assert len(service.handle(good)["ids"]) == 3
    for bad in (
        {**good, "op": "delete"},
        {**good, "encoder": "nope"},
        {**good, "k": 0},
        {**good, "k": SHARD_MAX_K + 1},
        {**good, "colour": "plaid"},
        {**good, "vector": pack_vector(np.ones(5, dtype=np.float32))},
        {**good, "vector": "not base64!"},
    ):
        assert "error" in service.handle(bad), bad


def test_a_failing_shard_is_a_503_not_a_crash(corpus: Corpus) -> None:
    services = shard_services(corpus, 2)

    def broken(_: dict[str, Any]) -> dict[str, Any]:
        raise TimeoutError("read timed out")

    svc = router(corpus, [services[0].handle, broken])
    app = create_app(Settings(data_dir=corpus.paths.root), service_factory=lambda _: svc)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/v1/search/text", params={"q": "red"})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "shard_unavailable"
        assert client.get("/readyz").status_code == 503


def test_router_and_shard_apps_over_http(corpus: Corpus) -> None:
    split_corpus(corpus.paths, 2)
    shard_clients = [
        TestClient(create_app(Settings(role="shard", data_dir=shard_root(corpus.paths.root, n))))
        for n in range(2)
    ]
    for c in shard_clients:
        c.__enter__()

    def over_http(client: TestClient, path: str) -> Transport:
        def call(request: dict[str, Any]) -> dict[str, Any]:
            response = client.post(path, json=request)
            response.raise_for_status()
            return response.json()

        return call

    # One shard over the router's endpoint, the other the way the Lambda Web Adapter
    # delivers a direct invocation.
    transports = [
        over_http(shard_clients[0], "/internal/v1/shard"),
        over_http(shard_clients[1], "/events"),
    ]
    svc = router(corpus, transports)
    app = create_app(Settings(data_dir=corpus.paths.root), service_factory=lambda _: svc)
    with TestClient(app) as client:
        ready = client.get("/readyz").json()
        assert ready["images"] == 10
        assert len(ready["shards"]) == 2
        body = client.get("/api/v1/search/text", params={"q": "yellow", "k": 2}).json()
        assert body["results"][0]["filename"] == "yellow.jpg"
        assert client.get("/api/v1/search/text", params={"q": "red", "colour": "blue"}).json()[
            "results"
        ][0]["filename"] in {"red_blue.png", "blue.jpg"}
    shard_ready = shard_clients[0].get("/readyz").json()
    assert shard_ready["indexes"]["fake-text"]["count"] == 5
    assert shard_clients[0].get("/api/v1/search/text", params={"q": "red"}).status_code == 404
    for c in shard_clients:
        c.__exit__(None, None, None)


def test_a_plain_corpus_is_unchanged_by_sharding_code(corpus: Corpus) -> None:
    service = corpus.service()
    assert not service.sharded
    assert service.check_shards() == []
    assert service.search_by_image(solid("red"), k=1).hits[0].record.filename == "red.jpg"


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"ids": [1]}, {"ids": [1]}),
        ({"statusCode": 200, "body": '{"ids": [2]}'}, {"ids": [2]}),
        (
            {
                "statusCode": 200,
                "body": base64.b64encode(b'{"ids": [3]}').decode(),
                "isBase64Encoded": True,
            },
            {"ids": [3]},
        ),
    ],
)
def test_lambda_replies_are_unwrapped(payload: Any, expected: dict[str, Any]) -> None:
    assert unwrap_lambda_reply(payload) == expected


def test_lambda_errors_become_shard_errors() -> None:
    assert "error" in unwrap_lambda_reply({"statusCode": 500, "body": "boom"})
    with pytest.raises(ShardError):
        unwrap_lambda_reply("not a dict")

    class FakeLambda:
        def __init__(self, reply: Any, error: str | None = None) -> None:
            self.reply, self.error = reply, error
            self.calls: list[dict[str, Any]] = []

        def invoke(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(kwargs)
            response: dict[str, Any] = {"Payload": io.BytesIO(json.dumps(self.reply).encode())}
            if self.error:
                response["FunctionError"] = self.error
            return response

    ok = FakeLambda({"ids": [7]})
    assert lambda_transport("imgsearch-shard-0", ok)({"op": "info"}) == {"ids": [7]}
    assert ok.calls[0]["FunctionName"] == "imgsearch-shard-0"
    assert json.loads(ok.calls[0]["Payload"]) == {"op": "info"}
    failed = FakeLambda({"errorMessage": "out of memory"}, error="Unhandled")
    assert "Unhandled" in lambda_transport("imgsearch-shard-1", failed)({"op": "info"})["error"]


def test_split_command(corpus: Corpus, capsys: pytest.CaptureFixture[str]) -> None:
    data = str(corpus.paths.root)
    assert main(["index", "build", "--data-dir", data, "--kind", "hnsw", "--sq8"]) == 0
    # 8-bit vectors are not split back into full-size ones...
    assert main(["index", "split", "--data-dir", data, "--shards", "2", "--kind", "hnsw"]) == 1
    # ...but can be split as 8-bit.
    args = ["index", "split", "--data-dir", data, "--shards", "2", "--kind", "hnsw", "--sq8"]
    assert main(args) == 0
    assert "shard 1: ids [6, 10]" in capsys.readouterr().out
    services = [ShardService(shard_root(corpus.paths.root, n), MAX_K) for n in range(2)]
    assert services[0].indexes["fake-text"].params["sq8"] is True
    sharded = router(corpus, [s.handle for s in services])
    assert sharded.search_by_text("yellow", k=1).hits[0].record.filename == "yellow.jpg"


def test_cold_start_wakes_the_shards_before_loading_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cold router used to load its model and only then reach the shards, so a cold start
    paid for both in turn. The shards must be called before the encoders are built."""
    import threading

    import apps.api.main as api

    events: list[str] = []
    called = threading.Event()

    def transport(request: dict[str, Any]) -> dict[str, Any]:
        events.append(f"shard {request['op']}")
        called.set()
        return {}

    def encoders(_: Settings) -> Any:
        assert called.wait(5), "no shard was woken before the model loaded"
        events.append("encoders")
        raise RuntimeError("stop here")  # the rest of start-up is not under test

    def transports(targets: list[str], timeout: float) -> list[Any]:
        return [transport]

    monkeypatch.setattr(api, "make_transports", transports)
    monkeypatch.setattr(api, "make_encoders", encoders)
    with pytest.raises(RuntimeError, match="stop here"):
        api.default_service_factory(Settings(shards=["lambda:x"]))
    assert events == ["shard info", "encoders"]


def test_start_up_loads_the_rest_of_the_model_in_the_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ONNX encoder loads only its text graph at once; start-up must set the image graph
    loading in the background, once even when one encoder serves both roles."""
    import apps.api.main as api

    class Encoder:
        background_loads = 0

        def load_rest_in_background(self) -> None:
            self.background_loads += 1

    encoder = Encoder()

    def service(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("stop here")  # the rest of start-up is not under test

    def transports(targets: list[str], timeout: float) -> list[Any]:
        return []

    def encoders(_: Settings) -> tuple[Any, Any]:
        return encoder, encoder

    monkeypatch.setattr(api, "make_transports", transports)
    monkeypatch.setattr(api, "make_encoders", encoders)
    monkeypatch.setattr(api, "SearchService", service)
    with pytest.raises(RuntimeError, match="stop here"):
        api.default_service_factory(Settings())
    assert encoder.background_loads == 1
