"""Combined image + text queries."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from imgsearch.config import Settings
from imgsearch.eval.composed import ComposedVectors, composed_queries, evaluate_composed
from imgsearch.eval.datasets import CaptionSet
from imgsearch.search import combine

from .conftest import Corpus, image_bytes, solid


@pytest.fixture
def client(corpus: Corpus) -> Iterator[TestClient]:
    service = corpus.service()
    app = create_app(Settings(data_dir=corpus.paths.root), service_factory=lambda _: service)
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def post(client: TestClient, data: bytes, **form: str):
    return client.post(
        "/api/v1/search/combined", files={"image": ("q.jpg", data, "image/jpeg")}, data=form
    )


def test_combine_mixes_and_normalises() -> None:
    image = np.array([[1.0, 0.0]], dtype=np.float32)
    text = np.array([[0.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(combine(image, text, 0.0), image)
    np.testing.assert_allclose(combine(image, text, 1.0), text)
    np.testing.assert_allclose(combine(image, text, 0.5), [[0.5**0.5, 0.5**0.5]], rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(combine(image, text)), 1.0, rtol=1e-6)


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan")])
def test_combine_rejects_bad_weights(weight: float) -> None:
    v = np.ones((1, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="text_weight"):
        combine(v, v, weight)


def test_weight_moves_results_from_photo_to_text(client: TestClient) -> None:
    def top(weight: str) -> str:
        body = post(client, image_bytes(solid("red")), q="blue", text_weight=weight, k="1").json()
        return body["results"][0]["filename"]

    assert top("0") == "red.jpg"
    assert top("1") == "blue.jpg"


def test_combined_search_uses_one_shared_space(corpus: Corpus) -> None:
    """Image-only encoders have their own space: mixing it with text would be meaningless."""
    service = corpus.service()
    before = corpus.image_encoder.image_calls
    hits = service.search_combined(solid("red"), "red", k=1).hits
    assert hits[0].record.filename == "red.jpg"
    assert corpus.image_encoder.image_calls == before


def test_combined_search_applies_the_colour_filter(client: TestClient) -> None:
    body = post(client, image_bytes(solid("green")), q="green", colour="red", k="10").json()
    assert sorted(r["filename"] for r in body["results"]) == ["red.jpg", "red_blue.png"]


@pytest.mark.parametrize(
    "form",
    [{}, {"q": ""}, {"q": "x" * 301}, {"q": "a", "text_weight": "2"}, {"q": "a", "colour": "puce"}],
)
def test_combined_search_validates_input(client: TestClient, form: dict[str, str]) -> None:
    res = post(client, image_bytes(solid("red")), **form)
    assert res.status_code in {400, 422}
    assert set(res.json()) == {"error"}


def test_combined_search_rejects_bad_images(client: TestClient) -> None:
    assert post(client, b"not an image", q="a dog").status_code == 400


def _dogs(n_beach: int = 6, n_plain: int = 14) -> CaptionSet:
    texts = ["a dog on a beach"] * n_beach + ["a dog"] * n_plain
    return CaptionSet(
        name="toy",
        images=[Path(f"{i}.jpg") for i in range(len(texts))],
        captions=[t for t in texts for _ in range(5)],
        caption_image=[i for i in range(len(texts)) for _ in range(5)],
    )


def test_composed_queries_start_from_photos_without_the_setting() -> None:
    queries = composed_queries(_dogs())
    assert len(queries) == 5
    assert queries == composed_queries(_dogs())  # reproducible
    for q in queries:
        assert (q.subject, q.setting, q.described) == ("dog", "on a beach", "a dog on a beach")
        assert q.relevant == frozenset(range(6))
        assert q.image >= 6


def test_rare_and_usual_settings_are_skipped() -> None:
    assert composed_queries(_dogs(n_beach=4)) == []
    assert composed_queries(_dogs(n_beach=10)) == []


def test_weight_is_chosen_on_dev_and_scored_on_test() -> None:
    queries = composed_queries(_dogs())
    half = [type(q)(q.subject, q.setting, q.image, q.relevant, "dev") for q in queries[:2]]
    queries = half + [type(q)(q.subject, q.setting, q.image, q.relevant, "test") for q in queries]
    # Beach photos point along the text, plain ones along the query photos.
    images = np.array([[0.0, 1.0]] * 6 + [[1.0, 0.0]] * 14, dtype=np.float32)
    text = np.array([0.0, 1.0], dtype=np.float32)
    vectors = ComposedVectors(images, {"on a beach": text}, {"a dog on a beach": text})
    scores, weight, sweep = evaluate_composed(queries, vectors)
    assert weight >= 0.5
    assert scores["combined"]["mAP"] == scores["all in words"]["mAP"] == 100.0
    assert scores["photo only"]["mAP"] < 50.0
    assert sweep["1.00"] == 100.0
