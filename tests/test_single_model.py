"""One joint model serving both image and text search."""

from __future__ import annotations

from pathlib import Path

import pytest

from imgsearch import config
from imgsearch.config import Settings, make_encoders
from imgsearch.corpus import ingest_folder
from imgsearch.encoders.base import ImageEncoder
from imgsearch.search import SearchService

from .conftest import Corpus, FakeImageEncoder, FakeTextEncoder, solid


def test_one_model_serves_both_searches_from_one_index(corpus: Corpus) -> None:
    encoder = corpus.text_encoder
    service = SearchService(corpus.paths, encoder, encoder)
    assert service.image_index is service.text_index
    assert service.search_by_image(solid("red"), k=1).hits[0].record.filename == "red.jpg"
    assert service.search_by_text("blue", k=1).hits[0].record.filename == "blue.jpg"


def test_switching_models_re_embeds_the_corpus_and_keeps_ids(corpus: Corpus) -> None:
    before = {h.id: h.record.filename for h in corpus.service().search_by_text("red", k=50).hits}
    new = FakeTextEncoder("new-model")
    report = ingest_folder(corpus.folder, corpus.paths, [new])
    assert (report.added, report.reencoded) == (0, len(before))
    service = SearchService(corpus.paths, new, new)
    assert {h.id: h.record.filename for h in service.search_by_text("red", k=50).hits} == before


def test_default_settings_build_one_shared_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[str] = []

    def fake_make(name: str, settings: Settings) -> ImageEncoder:
        built.append(name)
        return FakeTextEncoder(name)

    monkeypatch.setattr(config, "_make", fake_make)
    image, text = make_encoders(Settings(data_dir=Path("unused")))
    assert image is text
    assert built == ["siglip2-vit-b-16-vocab8"]


def test_image_only_model_cannot_serve_text_search(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_make(name: str, settings: Settings) -> ImageEncoder:
        return FakeImageEncoder(name)

    monkeypatch.setattr(config, "_make", fake_make)
    with pytest.raises(ValueError, match="cannot encode text"):
        make_encoders(Settings(image_encoder="a", text_encoder="a"))
