"""Property-based tests (Hypothesis): the metrics, the index and the API's input handling
hold for generated inputs, not only for the hand-picked examples elsewhere."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from apps.api.main import create_app
from imgsearch.agent import SearchAgent
from imgsearch.config import Settings
from imgsearch.eval.metrics import average_precision, ndcg_at_k, precision_at_k, recall_at_k
from imgsearch.index import FlatIndex, HnswIndex, IdFilter, IndexSpec

from .conftest import Corpus, image_bytes, solid
from .test_api import client_for

# Rankings: distinct ids, and a set of relevant ids drawn from a small range.
rankings = st.lists(st.integers(0, 40), unique=True, max_size=30)
relevant_sets = st.sets(st.integers(0, 40), min_size=1, max_size=15)


# Metrics ------------------------------------------------------------------------------


@given(rankings, relevant_sets)
def test_average_precision_is_a_fraction(ranked: list[int], relevant: set[int]) -> None:
    # Summing many small steps can land a hair above 1 in floating point.
    assert 0.0 <= average_precision(ranked, relevant) <= 1.0 + 1e-9


@given(relevant_sets, rankings)
def test_ranking_every_positive_first_scores_one(relevant: set[int], rest: list[int]) -> None:
    ranked = sorted(relevant) + [i for i in rest if i not in relevant]
    assert average_precision(ranked, relevant) == pytest.approx(1.0)
    assert ndcg_at_k(ranked, relevant, len(relevant)) == pytest.approx(1.0)


@given(rankings, relevant_sets, st.integers(1, 30))
def test_cutoff_metrics_are_bounded_and_recall_never_falls_with_k(
    ranked: list[int], relevant: set[int], k: int
) -> None:
    assert recall_at_k(ranked, relevant, k) <= recall_at_k(ranked, relevant, k + 1)
    assert 0.0 <= precision_at_k(ranked, relevant, k) <= 1.0
    ndcg = ndcg_at_k(ranked, relevant, k)
    assert 0.0 <= ndcg <= 1.0 + 1e-9


@st.composite
def misplaced_rankings(draw: st.DrawFn) -> tuple[list[int], set[int]]:
    """A ranking with at least one miss above a hit, built directly (filtering random
    rankings for one rejects so many that Hypothesis's health check sometimes gives up)."""
    ranked = draw(st.lists(st.integers(0, 40), unique=True, min_size=2, max_size=30))
    flags = draw(st.lists(st.booleans(), min_size=len(ranked), max_size=len(ranked)))
    miss = draw(st.integers(0, len(ranked) - 2))
    hit = draw(st.integers(miss + 1, len(ranked) - 1))
    flags[miss], flags[hit] = False, True
    return ranked, {item for item, flag in zip(ranked, flags, strict=True) if flag}


@given(misplaced_rankings())
def test_moving_a_positive_up_never_lowers_average_precision(
    case: tuple[list[int], set[int]],
) -> None:
    ranked, relevant = case
    hits = [i for i, item in enumerate(ranked) if item in relevant]
    misses = [i for i, item in enumerate(ranked) if item not in relevant]
    better = list(ranked)
    swap_hit = hits[-1]
    swap_miss = max(i for i in misses if i < swap_hit)
    better[swap_hit], better[swap_miss] = better[swap_miss], better[swap_hit]
    assert average_precision(better, relevant) >= average_precision(ranked, relevant) - 1e-12


def test_metrics_without_positives_are_left_out() -> None:
    assert math.isnan(average_precision([1, 2], set()))


# The index ----------------------------------------------------------------------------


@st.composite
def corpora(draw: st.DrawFn, max_n: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ids, unit vectors, unit queries) with distinct ids and no near-ties to sort."""
    dim = draw(st.integers(2, 16))
    n = draw(st.integers(1, max_n))
    ids = np.array(draw(st.lists(st.integers(1, 10_000), min_size=n, max_size=n, unique=True)))
    floats = st.floats(-1, 1, allow_nan=False, width=32)
    vectors = draw(arrays(np.float32, (n, dim), elements=floats))
    queries = draw(arrays(np.float32, (3, dim), elements=floats))
    norms = np.linalg.norm(vectors, axis=1)
    assume(norms.min() > 1e-2 and np.linalg.norm(queries, axis=1).min() > 1e-2)
    return (
        ids.astype(np.int64),
        vectors / norms[:, None],
        queries / np.linalg.norm(queries, axis=1, keepdims=True),
    )


def _brute_force(ids: np.ndarray, vectors: np.ndarray, query: np.ndarray, k: int) -> list[float]:
    return sorted((vectors @ query).tolist(), reverse=True)[:k]


@settings(max_examples=60, deadline=None)
@given(corpora(), st.integers(1, 20))
def test_exact_search_returns_the_true_top_k(
    data: tuple[np.ndarray, np.ndarray, np.ndarray], k: int
) -> None:
    ids, vectors, queries = data
    index = FlatIndex("t", vectors.shape[1])
    index.add(ids, vectors)
    scores, found = index.search(queries, k)
    for row, query in enumerate(queries):
        # Compare scores, not ids: equal scores may come back in either order.
        assert scores[row].tolist() == pytest.approx(_brute_force(ids, vectors, query, k), abs=1e-5)
        assert set(found[row].tolist()) <= set(ids.tolist())
        assert len(set(found[row].tolist())) == len(found[row])


@settings(max_examples=60, deadline=None)
@given(corpora(), st.data())
def test_filtered_search_only_returns_allowed_ids(
    data: tuple[np.ndarray, np.ndarray, np.ndarray], draw: st.DataObject
) -> None:
    ids, vectors, queries = data
    allowed = draw.draw(st.sets(st.sampled_from(ids.tolist())), label="allowed")
    for index in (FlatIndex("t", vectors.shape[1]), HnswIndex("t", vectors.shape[1])):
        index.add(ids, vectors)
        _, found = index.search(
            queries, 10, IdFilter.from_ids(np.array(sorted(allowed), dtype=np.int64))
        )
        assert set(found[found >= 0].tolist()) <= allowed


@settings(max_examples=40, deadline=None)
@given(corpora(), st.data())
def test_removed_ids_are_never_found(
    data: tuple[np.ndarray, np.ndarray, np.ndarray], draw: st.DataObject
) -> None:
    ids, vectors, queries = data
    removed = draw.draw(st.sets(st.sampled_from(ids.tolist())), label="removed")
    for index in (FlatIndex("t", vectors.shape[1]), HnswIndex("t", vectors.shape[1])):
        index.add(ids, vectors)
        index.remove(np.array(sorted(removed), dtype=np.int64))
        assert len(index) == len(ids) - len(removed)
        _, found = index.search(queries, len(ids))
        assert not set(found[found >= 0].tolist()) & removed


@st.composite
def random_corpora(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian unit vectors of a drawn size and dimension: distinct, unlike drawn floats."""
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    n, dim = draw(st.integers(1, 200)), draw(st.integers(2, 32))
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    queries = rng.standard_normal((3, dim)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return np.arange(1, n + 1, dtype=np.int64), vectors, queries


@settings(max_examples=40, deadline=None)
@given(random_corpora())
def test_hnsw_matches_exact_search_on_small_corpora(
    data: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """With efSearch above the corpus size HNSW visits everything, so it must be exact.

    Hypothesis found the limit of this: with dozens of identical vectors the neighbour lists
    fill with copies and can cut a distinct vector off from the graph, a known property of
    HNSW. Ingest drops duplicate photos, so the property is checked on distinct vectors."""
    ids, vectors, queries = data
    hnsw = HnswIndex("t", vectors.shape[1], IndexSpec(kind="hnsw", ef_search=256))
    hnsw.add(ids, vectors)
    scores, _ = hnsw.search(queries, 5)
    for row, query in enumerate(queries):
        assert scores[row].tolist() == pytest.approx(_brute_force(ids, vectors, query, 5), abs=1e-5)


# The API's input handling (fuzzing) ---------------------------------------------------

FUZZ = settings(
    max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
CLIENT_ERRORS = {400, 404, 413, 415, 422}


@pytest.fixture
def client(corpus: Corpus) -> Iterator[TestClient]:
    with client_for(corpus) as c:
        yield c


def _is_handled(res: Any) -> bool:
    """A success, or a client error in the API's error shape; never a server error."""
    if res.status_code == 200:
        return True
    body = res.json()
    return res.status_code in CLIENT_ERRORS and set(body) == {"error"} and body["error"]["code"]


VALID_JPEG = image_bytes(solid("red", (64, 48)))


@st.composite
def damaged_images(draw: st.DrawFn) -> bytes:
    """A real JPEG with bytes flipped, cut short, or junk added: what fuzzers find bugs with."""
    data = bytearray(VALID_JPEG)
    for _ in range(draw(st.integers(0, 8))):
        data[draw(st.integers(0, len(data) - 1))] = draw(st.integers(0, 255))
    data = data[: draw(st.integers(0, len(data)))]
    return bytes(data) + draw(st.binary(max_size=64))


@FUZZ
@given(st.one_of(st.binary(max_size=2048), damaged_images()))
def test_any_upload_gets_an_answer_not_a_crash(client: TestClient, data: bytes) -> None:
    res = client.post("/api/v1/search/image", files={"image": ("q.jpg", data, "image/jpeg")})
    assert _is_handled(res), (res.status_code, res.text[:200])


query_params = st.fixed_dictionaries(
    {"q": st.text(max_size=400)},
    optional={
        "k": st.one_of(st.integers(-5, 500), st.text(max_size=5)),
        "colour": st.one_of(st.sampled_from(["red", "blue", "any"]), st.text(max_size=12)),
        "category": st.text(max_size=12),
        "hybrid": st.sampled_from(["true", "false", "yes", "2"]),
        "after": st.one_of(st.integers(-3, 10**12), st.text(max_size=5)),
    },
)


@FUZZ
@given(query_params)
def test_any_text_query_gets_an_answer_not_a_crash(
    client: TestClient, params: dict[str, Any]
) -> None:
    res = client.get("/api/v1/search/text", params=params)
    assert _is_handled(res), (params, res.status_code, res.text[:200])
    res = client.get("/api/v1/gallery", params=params)
    assert _is_handled(res), (params, res.status_code, res.text[:200])


json_values: st.SearchStrategy[Any] = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=20),
    lambda inner: (
        st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=8), inner, max_size=4)
    ),
    max_leaves=12,
)
conversations: st.SearchStrategy[dict[str, Any]] = st.fixed_dictionaries(
    {
        "messages": st.lists(
            st.fixed_dictionaries(
                {
                    "role": st.sampled_from(["user", "assistant", "system", 3]),  # pyright: ignore[reportUnknownArgumentType]
                    "content": json_values,
                },
                optional={"results": json_values},
            ),
            max_size=12,
        )
    }
)


class _DownClient:
    """Claude unreachable: valid conversations fall back to a plain search."""

    @property
    def messages(self) -> _DownClient:
        return self

    def create(self, **_: Any) -> Any:
        raise RuntimeError("the API is down")


@FUZZ
@given(st.one_of(conversations, json_values))
def test_any_agent_request_gets_an_answer_not_a_crash(corpus: Corpus, body: Any) -> None:
    app = create_app(
        Settings(data_dir=corpus.paths.root, agent_model="claude-haiku-5-5"),
        service_factory=lambda _: corpus.service(),
        agent_factory=lambda s, svc: SearchAgent(_DownClient(), svc, model=s.agent_model),
    )
    with TestClient(app, raise_server_exceptions=False) as c:
        res = c.post("/api/v1/agent", json=body)
    assert _is_handled(res), (body, res.status_code, res.text[:200])
