"""Zero-shot categories, the gallery and the collection stats."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from imgsearch.categories import (
    CATEGORIES,
    THRESHOLDS,
    CategoryIndex,
    UnknownCategoryError,
    batched,
    default_thresholds,
    fingerprint_of,
)
from imgsearch.config import Settings
from imgsearch.corpus import CorpusPaths
from imgsearch.index import IdFilter, live_vectors
from imgsearch.metadata import MetadataStore
from imgsearch.search import MAX_K, SearchService
from imgsearch.shards import ShardService, shard_root, split_corpus
from imgsearch.stats import load_or_build_stats, save_stats

from .conftest import Corpus, FakeTextEncoder, solid

# The fake text encoder maps a colour word to the vector of a solid image of that colour,
# so a "category" here is a colour seen through the text encoder.
TEST_CATEGORIES = {"reddish": "a red photo", "bluish": "a blue photo", "dark": "black"}
TEST_THRESHOLDS = {"reddish": 0.3, "bluish": 0.2, "dark": 0.5}  # red: 4 images, blue: 3


def build_categories(corpus: Corpus) -> CategoryIndex:
    paths = corpus.paths
    store = MetadataStore(paths.metadata, read_only=True)
    ids, vectors = live_vectors(paths.index_store(corpus.text_encoder.name).load())
    categories = CategoryIndex.build(
        batched(ids, vectors, size=3),  # several batches
        store.extent()[1] + 1,
        corpus.text_encoder,
        fingerprint_of(store),
        TEST_CATEGORIES,
        TEST_THRESHOLDS,
    )
    categories.save(paths.categories)
    return categories


def names(service: SearchService, ids: list[int]) -> set[str]:
    return {r.filename for r in service.store.get_many(ids) if r is not None}


def test_categories_follow_the_prompts_and_thresholds(corpus: Corpus) -> None:
    categories = build_categories(corpus)
    service = corpus.service()
    reddish = names(service, categories.allowed("reddish").ids().tolist())
    assert "red.jpg" in reddish
    assert "blue.jpg" not in reddish
    assert "red_blue.png" in reddish & names(service, categories.allowed("bluish").ids().tolist())
    red_id = next(h.id for h in service.search_by_image(solid("red"), k=1).hits)
    assert categories.of(red_id)[0] == "reddish"
    assert categories.of(10_000) == []
    best = categories.best("reddish", 3)
    assert names(service, best[:1]) == {"red.jpg"}
    assert categories.counts()["reddish"] == len(reddish)
    with pytest.raises(UnknownCategoryError):
        categories.allowed("plaid")


def test_categories_round_trip_and_go_stale(corpus: Corpus) -> None:
    built = build_categories(corpus)
    store = MetadataStore(corpus.paths.metadata, read_only=True)
    loaded = CategoryIndex.load_current(corpus.paths.categories, store)
    assert loaded is not None
    assert loaded.names == built.names
    assert np.array_equal(loaded.scores, built.scores)
    assert np.array_equal(loaded.top, built.top)
    assert loaded.source == built.source
    # Another image arrives: the saved categories no longer describe the corpus.
    from imgsearch.corpus import ingest_folder

    extra = corpus.folder.parent / "extra"
    extra.mkdir()
    solid("green", (40, 40)).save(extra / "new_green.png")
    ingest_folder(extra, corpus.paths, [corpus.image_encoder, corpus.text_encoder])
    assert CategoryIndex.load_current(corpus.paths.categories, store) is None
    assert CategoryIndex.load_current(corpus.paths.root / "missing.npz", store) is None


def test_measured_thresholds_cover_every_category() -> None:
    for encoder, thresholds in THRESHOLDS.items():
        assert set(thresholds) == set(CATEGORIES), encoder
        assert default_thresholds(encoder, list(CATEGORIES)) == thresholds
    with pytest.raises(ValueError, match="no measured category thresholds"):
        default_thresholds("fake-text", list(CATEGORIES))


def test_filters_combine() -> None:
    a = IdFilter.from_ids(np.array([1, 2, 3, 20]))
    b = IdFilter(IdFilter.from_ids(np.array([2, 3, 4])).bitmap, {"category": "dog"})
    named = IdFilter(a.bitmap, {"colour": "red"})
    assert (a & b).ids().tolist() == [2, 3]
    assert (a & b).terms is None  # ad hoc ids stay unnamed
    assert (named & b).terms == {"colour": "red", "category": "dog"}


def test_search_and_browse_by_category(corpus: Corpus) -> None:
    categories = build_categories(corpus)
    service = corpus.service()
    reddish = set(categories.allowed("reddish").ids().tolist())
    found = service.search_by_text("blue", k=MAX_K, category="reddish").hits
    assert found
    assert {h.id for h in found} <= reddish
    both = service.search_by_text("yellow", k=MAX_K, colour="blue", category="reddish").hits
    assert names(service, [h.id for h in both]) == {"red_blue.png"}  # red-ish and blue
    browsed = service.browse_category("reddish", k=2).hits
    assert browsed[0].record.filename == "red.jpg"
    assert browsed[0].score >= browsed[1].score
    assert service.categories_of([browsed[0].id])[browsed[0].id][0] == "reddish"
    with pytest.raises(UnknownCategoryError):
        service.search_by_text("red", category="plaid")


def test_a_corpus_without_categories_says_so(corpus: Corpus) -> None:
    service = corpus.service()
    assert service.categories is None
    assert service.categories_of([1]) == {1: []}
    with pytest.raises(UnknownCategoryError, match="no categories"):
        service.browse_category("reddish")


def test_shards_apply_the_category_filter(corpus: Corpus) -> None:
    build_categories(corpus)
    whole = corpus.service()
    split_corpus(corpus.paths, 2)
    shards = [ShardService(shard_root(corpus.paths.root, n), MAX_K) for n in range(2)]
    sharded = SearchService(
        corpus.paths, corpus.image_encoder, corpus.text_encoder, shards=[s.handle for s in shards]
    )
    for q in ("red", "blue", "something else"):
        for colour in (None, "red", "white"):
            for category in (None, "reddish", "dark"):
                got = sharded.search_by_text(q, k=4, colour=colour, category=category).hits
                want = whole.search_by_text(q, k=4, colour=colour, category=category).hits
                assert [(h.id, round(h.score, 5)) for h in got] == [
                    (h.id, round(h.score, 5)) for h in want
                ]
    bad = shards[0].handle({"op": "search", "encoder": "fake-text", "k": 1, "category": "plaid"})
    assert "unknown category" in bad["error"]


def test_gallery_pages_through_everything_once(corpus: Corpus) -> None:
    service = corpus.service()
    seen: list[int] = []
    after, pages = 0, 0
    while True:
        page = service.gallery(after, limit=3)
        assert page.total == 10
        seen += [r.id for r in page.records]
        pages += 1
        if page.next_cursor is None:
            break
        after = page.next_cursor
    assert seen == sorted(service.store.all_ids())
    assert pages == 4


def test_gallery_filters(corpus: Corpus) -> None:
    categories = build_categories(corpus)
    service = corpus.service()
    red = service.gallery(limit=100, colour="red")
    assert red.total == len(red.records) == service._state.colours.allowed("red").count  # pyright: ignore[reportPrivateUsage]
    assert all(r.colours.get("red", 0) > 0 for r in red.records)
    reddish = service.gallery(limit=1, category="reddish")
    assert reddish.total == categories.allowed("reddish").count
    assert reddish.next_cursor is not None
    assert reddish.next_cursor == reddish.records[0].id
    rest = service.gallery(reddish.next_cursor, limit=100, category="reddish")
    assert [r.id for r in reddish.records + rest.records] == sorted(
        categories.allowed("reddish").ids().tolist()
    )
    assert rest.next_cursor is None
    assert service.gallery(limit=5, licence="nope").records == []
    assert service.gallery(limit=5, licence="nope").total == 0
    assert service.gallery(limit=5, colour="red", licence="nope").records == []


def test_stats_are_saved_and_checked(corpus: Corpus) -> None:
    categories = build_categories(corpus)
    service = corpus.service()
    stats = service.stats()
    assert stats["images"] == 10
    assert stats["colours"]["counts"]["red"] == service.gallery(limit=100, colour="red").total
    assert stats["categories"]["counts"] == categories.counts()
    assert stats["licences"] == {"unknown": 10}
    shapes = stats["shapes"]
    assert shapes["landscape"] + shapes["portrait"] + shapes["square"] == 10
    assert shapes["captioned"] == 2
    assert stats["ingest"] is None
    # Saved and current: read back as saved, ingest report included.
    paths = corpus.paths
    paths.ingest_report.write_text(json.dumps({"unsafe": 3}), encoding="utf-8")
    saved: dict[str, Any] = {**stats, "marker": True}
    save_stats(paths, saved)
    store = MetadataStore(paths.metadata, read_only=True)
    colours = service._state.colours  # pyright: ignore[reportPrivateUsage]
    assert load_or_build_stats(paths, store, colours, categories)["marker"] is True
    # Other categories: rebuilt, not trusted.
    fresh = load_or_build_stats(paths, store, colours, None)
    assert "marker" not in fresh
    assert fresh["categories"] is None
    assert fresh["ingest"] == {"unsafe": 3}


def test_api_categories_gallery_and_stats(corpus: Corpus) -> None:
    build_categories(corpus)
    app = create_app(
        Settings(data_dir=corpus.paths.root), service_factory=lambda _: corpus.service()
    )
    with TestClient(app) as client:
        listed = client.get("/api/v1/categories").json()["categories"]
        assert [c["name"] for c in listed] == list(TEST_CATEGORIES)
        assert listed[0]["threshold"] == 0.3
        hit = client.get("/api/v1/search/text", params={"q": "red", "k": 1}).json()["results"][0]
        assert hit["filename"] == "red.jpg"
        assert hit["categories"][0] == "reddish"
        only = client.get(
            "/api/v1/search/text", params={"q": "blue", "k": 20, "category": "reddish"}
        ).json()["results"]
        assert only
        assert all("reddish" in h["categories"] for h in only)
        browse = client.get("/api/v1/search/category", params={"category": "reddish", "k": 1})
        assert browse.json()["results"][0]["filename"] == "red.jpg"
        bad = client.get("/api/v1/search/category", params={"category": "plaid"})
        assert bad.status_code == 400
        assert bad.json()["error"]["code"] == "unknown_category"
        assert client.get("/api/v1/search/category", params={"category": "Bad!"}).status_code == 422
        page = client.get("/api/v1/gallery", params={"limit": 4}).json()
        assert len(page["results"]) == 4
        assert page["total"] == 10
        assert "score" not in page["results"][0]
        nxt = client.get("/api/v1/gallery", params={"after": page["next_cursor"], "limit": 100})
        assert len(nxt.json()["results"]) == 6
        assert nxt.json()["next_cursor"] is None
        assert client.get("/api/v1/gallery", params={"limit": 101}).status_code == 422
        stats = client.get("/api/v1/stats").json()
        assert stats["images"] == 10
        image = client.get(f"/api/v1/images/{hit['id']}").json()
        assert image["categories"] == hit["categories"]
        assert "score" not in image


def test_categories_build_command(corpus: Corpus, monkeypatch: pytest.MonkeyPatch) -> None:
    from imgsearch import cli

    def encoders(_: Settings) -> tuple[Any, Any]:
        return corpus.image_encoder, FakeTextEncoder()

    monkeypatch.setattr(cli, "make_encoders", encoders)
    monkeypatch.setitem(THRESHOLDS, "fake-text", dict.fromkeys(CATEGORIES, 0.0))
    assert cli.main(["categories", "build", "--data-dir", str(corpus.paths.root)]) == 0
    service = corpus.service()
    assert service.categories is not None
    assert service.categories.names == list(CATEGORIES)
    assert CorpusPaths(corpus.paths.root).categories.is_file()


def test_stats_build_command(corpus: Corpus) -> None:
    from imgsearch import cli

    assert cli.main(["stats", "build", "--data-dir", str(corpus.paths.root)]) == 0
    saved = json.loads(corpus.paths.stats.read_text(encoding="utf-8"))
    assert saved["images"] == 10
    assert corpus.service().stats()["created"] == saved["created"]  # read, not rebuilt
