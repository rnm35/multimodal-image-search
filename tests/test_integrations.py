"""The LangChain and LlamaIndex retrievers, against the real API app over a test client:
same photos and order as the search service, absolute thumbnail URLs, filters passed
through, and API errors raised. Skipped unless the `integrations` group is installed."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from imgsearch.config import Settings

from .conftest import Corpus

pytest.importorskip("langchain_core")
pytest.importorskip("llama_index.core")

from integrations import langchain_retriever, llamaindex_retriever
from integrations.client import SearchClient, SearchError

BASE = "http://testserver"


@pytest.fixture
def api(corpus: Corpus) -> Iterator[TestClient]:
    app = create_app(
        Settings(data_dir=corpus.paths.root), service_factory=lambda _: corpus.service()
    )
    with TestClient(app, base_url=BASE) as client:
        yield client


def expected(corpus: Corpus, query: str, k: int) -> list[int]:
    return [h.id for h in corpus.service().search_by_text(query, k=k).hits]


def test_langchain_retriever_returns_the_search_results(corpus: Corpus, api: TestClient) -> None:
    retriever = langchain_retriever.ImageSearchRetriever(base_url=BASE, k=3, http_client=api)
    docs = retriever.invoke("yellow")
    assert [int(d.id or 0) for d in docs] == expected(corpus, "yellow", 3)
    top = docs[0]
    assert top.metadata["filename"] == "yellow.jpg"
    assert top.metadata["thumbnail_url"] == f"{BASE}/thumbs/{top.id}.webp"
    assert top.page_content  # caption, labels or filename: never empty
    assert api.get(top.metadata["thumbnail_url"]).status_code == 200
    scores = [d.metadata["score"] for d in docs]
    assert scores == sorted(scores, reverse=True)


def test_llamaindex_retriever_returns_image_nodes(corpus: Corpus, api: TestClient) -> None:
    retriever = llamaindex_retriever.ImageSearchRetriever(BASE, k=3, http_client=api)
    nodes = retriever.retrieve("yellow")
    assert [int(n.node.node_id) for n in nodes] == expected(corpus, "yellow", 3)
    first = nodes[0]
    assert first.node.metadata["filename"] == "yellow.jpg"
    assert first.node.image_url == f"{BASE}/thumbs/{first.node.node_id}.webp"  # type: ignore[attr-defined]
    assert first.score == first.node.metadata["score"]


def test_filters_are_passed_through(corpus: Corpus, api: TestClient) -> None:
    client = SearchClient(BASE, client=api)
    wanted = [h.id for h in corpus.service().search_by_text("a colour", k=5, colour="red").hits]
    assert [p.id for p in client.search("a colour", k=5, colour="red")] == wanted
    retriever = langchain_retriever.ImageSearchRetriever(
        base_url=BASE, k=5, colour="red", http_client=api
    )
    assert [int(d.id or 0) for d in retriever.invoke("a colour")] == wanted


def test_api_errors_are_raised(api: TestClient) -> None:
    with pytest.raises(SearchError, match="400"):
        SearchClient(BASE, client=api).search("dogs", understand=True)  # not configured here
    with pytest.raises(ValueError, match="k must be"):
        llamaindex_retriever.ImageSearchRetriever(BASE, k=0, http_client=api)
