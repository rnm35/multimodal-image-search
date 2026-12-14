"""Label search (BM25 over Open Images labels) and hybrid text search."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from imgsearch import labels as labels_module
from imgsearch.config import Settings
from imgsearch.index import IdFilter
from imgsearch.labels import LabelIndex, photo_ids, query_terms, read_class_names
from imgsearch.labels import read_present_labels as read_labels
from imgsearch.search import LabelsUnavailableError, SearchService, fuse

from .conftest import Corpus

CLASSES = """LabelName,DisplayName
/m/truck,Fire truck
/m/vehicle,Vehicle
/m/ocean,Ocean
/m/dachshund,Dachshund
/m/dog,Dog
"""
# Image ids are the corpus filenames without their extension.
LABELS = """ImageID,Source,LabelName,Confidence
red,verification,/m/truck,1.0
red,verification,/m/vehicle,1
blue,crowdsource-verification,/m/ocean,1.0
139,verification,/m/dachshund,1.0
139,verification,/m/dog,1.0
000000000139,verification,/m/dog,1
green,verification,/m/dog,0.0
not-in-corpus,verification,/m/dog,1.0
"""


def join_labels(corpus: Corpus, tmp_path: Path) -> LabelIndex:
    from imgsearch import cli

    (tmp_path / "classes.csv").write_text(CLASSES, encoding="utf-8")
    (tmp_path / "labels.csv").write_text(LABELS, encoding="utf-8")
    argv = ["labels", "join", "--data-dir", str(corpus.paths.root)]
    argv += ["--labels", str(tmp_path / "labels.csv"), "--classes", str(tmp_path / "classes.csv")]
    assert cli.main(argv) == 0
    return LabelIndex(corpus.paths.labels)


def ids_by_name(service: SearchService) -> dict[str, int]:
    return {Path(f).stem: i for i, f in service.store.filenames()}


def test_query_terms_drop_stopwords_repeats_and_operators() -> None:
    assert query_terms("The DOGS, on a beach!! beach AND near* x") == ["dogs", "beach", "near"]
    assert query_terms("the and of") == []


def test_fuse_adds_reciprocal_ranks() -> None:
    ids, scores = fuse([np.array([1, 2, 3, -1]), np.array([3, 4])], [1.0, 1.0], k=10, rrf_k=60)
    assert ids.tolist() == [3, 1, 2, 4]  # 2 and 4 tie: the first list's order wins
    assert scores[0] == pytest.approx(1 / 63 + 1 / 61)
    ids, _ = fuse([np.array([1, 2]), np.array([2])], [1.0, 0.0], k=1)
    assert ids.tolist() == [1]  # a zero weight ignores the second list
    with pytest.raises(ValueError, match="one weight per list"):
        fuse([np.array([1])], [1.0, 1.0], k=1)


def test_id_filter_contains() -> None:
    allowed = IdFilter.from_ids(np.array([2, 9]))
    assert allowed.contains(np.array([2, 3, 9, 10, 1000, -1])).tolist() == [
        True,
        False,
        True,
        False,
        False,
        False,
    ]


def test_read_present_labels_keeps_only_present_corpus_photos(tmp_path: Path) -> None:
    (tmp_path / "c.csv").write_text(CLASSES, encoding="utf-8")
    (tmp_path / "l.csv").write_text(LABELS, encoding="utf-8")
    labels = read_labels(
        tmp_path / "l.csv", {"red": 1, "green": 2, "139": 3}, read_class_names(tmp_path / "c.csv")
    )
    assert labels == {1: {"Fire truck", "Vehicle"}, 3: {"Dachshund", "Dog"}}


def test_label_join_and_search(corpus: Corpus, tmp_path: Path) -> None:
    index = join_labels(corpus, tmp_path)
    ids = ids_by_name(corpus.service())
    assert photo_ids(corpus.service().store)["139"] == ids["139"]
    assert index.photos == 4
    assert index.search("a dachshund", 10).ids.tolist() == [ids["139"]]
    dogs = index.search("dogs", 10)  # stemmed: "dogs" finds "Dog"
    assert set(dogs.ids.tolist()) == {ids["139"], ids["000000000139"]}  # not "green": absent
    assert (np.diff(dogs.scores) <= 0).all()
    only = IdFilter.from_ids(np.array([ids["000000000139"]]))
    assert index.search("dog", 10, allowed=only).ids.tolist() == [ids["000000000139"]]
    assert index.search("fire", 10).ids.tolist() == [ids["red"]]
    assert index.search("the of", 10).ids.tolist() == []
    assert index.labels_of([ids["red"], ids["white"]]) == {ids["red"]: ["Fire truck", "Vehicle"]}


def test_label_search_skips_words_that_label_too_many_photos(
    corpus: Corpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = join_labels(corpus, tmp_path)
    assert index.postings(["dog", "dachshund", "zebra"]) == {"dog": 2, "dachshund": 1, "zebra": 0}
    monkeypatch.setattr(labels_module, "MAX_POSTINGS", 1)
    assert index.usable_terms("dog") == []
    assert index.usable_terms("dog dachshund zebra") == ["dachshund"]


def test_hybrid_search_fuses_labels_with_vectors(corpus: Corpus, tmp_path: Path) -> None:
    service = corpus.service()
    with pytest.raises(LabelsUnavailableError):
        service.search_by_text("dachshund", hybrid=True)
    assert service.labels_of([1]) == {}
    join_labels(corpus, tmp_path)
    service = corpus.service()
    ids = ids_by_name(service)
    plain = service.search_by_text("dachshund", k=3)
    hybrid = service.search_by_text("dachshund", k=3, hybrid=True)
    assert hybrid.hits[0].id == ids["139"]
    assert {"labels", "fusion"} <= set(hybrid.timings_ms)
    assert "labels" not in plain.timings_ms
    # Filters apply to both halves: the dachshund is black and white, not red.
    red = service.search_by_text("dachshund", k=10, colour="red", hybrid=True)
    assert red.hits
    assert ids["139"] not in {h.id for h in red.hits}


def test_api_hybrid_search_and_labels(corpus: Corpus, tmp_path: Path) -> None:
    def client_for() -> TestClient:
        return TestClient(
            create_app(
                Settings(data_dir=corpus.paths.root), service_factory=lambda _: corpus.service()
            )
        )

    with client_for() as client:
        bad = client.get("/api/v1/search/text", params={"q": "dachshund", "hybrid": "true"})
        assert bad.status_code == 400
        assert bad.json()["error"]["code"] == "no_labels"
        plain = client.get("/api/v1/search/text", params={"q": "red"}).json()
        assert all(h["labels"] == [] for h in plain["results"])
    join_labels(corpus, tmp_path)
    with client_for() as client:
        body = client.get(
            "/api/v1/search/text", params={"q": "dachshund", "hybrid": "true", "k": 2}
        ).json()
        assert body["results"][0]["filename"] == "139.jpg"
        assert body["results"][0]["labels"] == ["Dachshund", "Dog"]
        assert "labels" in body["timings_ms"]
        image = client.get(f"/api/v1/images/{body['results'][0]['id']}").json()
        assert image["labels"] == ["Dachshund", "Dog"]
        page = client.get("/api/v1/gallery", params={"limit": 100}).json()
        assert sum(1 for r in page["results"] if r["labels"]) == 4
