"""Search service behaviour, including regression tests for MSc bugs 1-5
(see README "What was wrong with the MSc version")."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import pytest

from imgsearch.index import VectorIndex
from imgsearch.metadata import MetadataStore, NewImage
from imgsearch.search import CorpusInconsistentError, UnknownColourError

from .conftest import Corpus, solid, split


def test_image_search_finds_itself_with_cosine_scores(corpus: Corpus) -> None:
    """MSc bug 5: scores were 1/sqrt(1+L2) of unnormalised vectors (5.jpg matched itself at
    1.0 and everything else at ~0.086). Scores are now cosine similarities."""
    result = corpus.service().search_by_image(split("red", "blue"), k=5)
    top = result.hits[0]
    assert top.record.filename == "red_blue.png"
    assert top.score == pytest.approx(1.0, abs=1e-4)
    scores = [h.score for h in result.hits]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 + 1e-5 for s in scores)


def test_text_search_uses_the_text_index(corpus: Corpus) -> None:
    hits = corpus.service().search_by_text("something blue", k=3).hits
    assert hits[0].record.filename == "blue.jpg"


def test_results_carry_metadata(corpus: Corpus) -> None:
    """MSc bug 4: the /api/search route overwrote captions and categories with blanks."""
    hit = corpus.service().search_by_image(solid("red"), k=1).hits[0]
    assert hit.record.filename == "red.jpg"
    assert hit.record.caption == "a red square"
    assert hit.record.colours == {"red": 1.0}
    assert (hit.record.width, hit.record.height) == (64, 48)


def test_index_is_loaded_once(corpus: Corpus, monkeypatch: pytest.MonkeyPatch) -> None:
    """MSc bug 1: every image query built a new searcher, re-read the index from disk and
    could rebuild it inside the request."""
    loads: list[Path] = []
    original = VectorIndex.load.__func__  # type: ignore[attr-defined]

    def counting_load(cls: type[VectorIndex], directory: Path) -> VectorIndex:
        loads.append(directory)
        return original(cls, directory)

    monkeypatch.setattr(VectorIndex, "load", classmethod(counting_load))
    service = corpus.service()
    assert len(loads) == 2  # image index + text index, at startup
    for _ in range(5):
        service.search_by_image(solid("green"), k=3)
        service.search_by_text("yellow", k=3)
    assert len(loads) == 2


def test_queries_read_no_vector_files(corpus: Corpus, monkeypatch: pytest.MonkeyPatch) -> None:
    """MSc bugs 1-2: text search np.load-ed every embedding file per query (113 reads for
    113 images); image search re-read the FAISS index."""
    service = corpus.service()

    def forbidden(*_: object, **__: object) -> None:
        raise AssertionError("vector files must not be read during a query")

    monkeypatch.setattr(np, "load", forbidden)
    monkeypatch.setattr(faiss, "read_index", forbidden)
    service.search_by_text("blue", k=5)
    service.search_by_image(solid("white"), k=5)
    service.browse_colour("red", k=5)


def test_colour_filter_is_exact(corpus: Corpus) -> None:
    service = corpus.service()
    hits = service.search_by_text("something green", k=10, colour="blue").hits
    names = {h.record.filename for h in hits}
    # Every image with at least 15% blue, and nothing else, ranked by text similarity.
    assert names == {"blue.jpg", "red_blue.png", "000000000139.jpg"}
    assert all(h.record.colours["blue"] >= 0.15 for h in hits)
    with pytest.raises(UnknownColourError):
        service.search_by_text("x", colour="mauve")


def test_browse_colour_orders_by_share(corpus: Corpus) -> None:
    hits = corpus.service().browse_colour("red", k=5).hits
    assert [h.record.filename for h in hits] == ["red.jpg", "red_blue.png"]
    assert hits[0].score == pytest.approx(1.0)


def test_refuses_to_start_when_index_and_metadata_disagree(corpus: Corpus) -> None:
    """MSc bug 3: 447 embedding files, 443 indexed vectors and 446 database rows went
    unnoticed. The service now checks that every store holds exactly the same ids."""
    MetadataStore(corpus.paths.metadata).add(
        NewImage(sha256="orphan", filename="orphan.jpg", width=1, height=1, colours={})
    )
    with pytest.raises(CorpusInconsistentError, match="re-run ingest"):
        corpus.service()


def test_k_is_capped(corpus: Corpus) -> None:
    assert len(corpus.service().search_by_text("red", k=10_000).hits) == 10
