"""Updating a running corpus: new versions are picked up without a restart, half-done
updates are not, and removed images disappear everywhere."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from apps.api.main import _watch_indexes  # pyright: ignore[reportPrivateUsage]
from imgsearch.cli import main
from imgsearch.corpus import ingest_folder, remove_images
from imgsearch.index import HnswIndex
from imgsearch.metadata import MetadataStore, NewImage
from imgsearch.search import CorpusInconsistentError, SearchService

from .conftest import Corpus, image_bytes, solid, split

N_IMAGES = 10


def live_service(corpus: Corpus) -> SearchService:
    return SearchService(corpus.paths, corpus.image_encoder, corpus.text_encoder, live=True)


def add_image(corpus: Corpus, tmp_path: Path) -> None:
    folder = tmp_path / "more"
    folder.mkdir()
    (folder / "white_red.png").write_bytes(image_bytes(split("white", "red"), "PNG"))
    ingest_folder(folder, corpus.paths, [corpus.image_encoder, corpus.text_encoder])


def test_reload_switches_to_new_versions(corpus: Corpus, tmp_path: Path) -> None:
    service = live_service(corpus)
    before = service.versions
    assert service.reload() is False  # nothing new
    add_image(corpus, tmp_path)
    assert service.reload() is True
    assert service.versions != before
    assert len(service) == N_IMAGES + 1
    names = [h.record.filename for h in service.search_by_image(split("white", "red"), k=1).hits]
    assert names == ["white_red.png"]


def test_half_done_update_keeps_the_old_version(corpus: Corpus) -> None:
    service = live_service(corpus)
    before = service.versions
    # Metadata gained an image, then an index version without it was published.
    MetadataStore(corpus.paths.metadata).add(
        NewImage(sha256="pending", filename="pending.jpg", width=1, height=1, colours={})
    )
    store = corpus.paths.index_store("fake-image")
    store.publish(store.load())
    with pytest.raises(CorpusInconsistentError):
        service.reload()
    assert service.versions == before
    assert len(service.search_by_text("red", k=3).hits) == 3


def test_rollback_is_picked_up(corpus: Corpus, tmp_path: Path) -> None:
    service = live_service(corpus)
    add_image(corpus, tmp_path)
    service.reload()
    # Rolling back the index alone would not match the metadata: remove the image instead.
    new_id = max(MetadataStore(corpus.paths.metadata).all_ids())
    assert remove_images(corpus.paths, [new_id]) == 1
    assert service.reload() is True
    assert len(service) == N_IMAGES


def test_remove_images_everywhere(corpus: Corpus) -> None:
    store = MetadataStore(corpus.paths.metadata)
    service = corpus.service()
    red = next(h.id for h in service.search_by_image(solid("red"), k=1).hits)
    assert corpus.paths.thumb(red).exists()
    assert remove_images(corpus.paths, [red, 999_999]) == 1
    assert store.get(red) is None
    assert not corpus.paths.thumb(red).exists()
    after = corpus.service()  # consistent again: starts without complaint
    assert len(after) == N_IMAGES - 1
    assert red not in [h.id for h in after.search_by_image(solid("red"), k=5).hits]
    assert red not in [h.id for h in after.browse_colour("red", k=10).hits]
    # Removed ids are never handed out again.
    new_id, _ = store.add(NewImage(sha256="new", filename="n.jpg", width=1, height=1, colours={}))
    assert new_id > max(red, *store.all_ids()[:-1])


def test_cli_converts_to_hnsw_and_rolls_back(
    corpus: Corpus, capsys: pytest.CaptureFixture[str]
) -> None:
    data = str(corpus.paths.root)
    assert main(["index", "build", "--data-dir", data, "--kind", "hnsw", "--m", "8"]) == 0
    for name in ("fake-image", "fake-text"):
        assert isinstance(corpus.paths.index_store(name).load(), HnswIndex)
    service = corpus.service()
    assert [h.record.filename for h in service.search_by_image(solid("blue"), k=1).hits] == [
        "blue.jpg"
    ]
    # Removing from an HNSW index leaves a tombstone; a rebuild of the same kind drops it.
    red = next(h.id for h in service.search_by_image(solid("red"), k=1).hits)
    assert main(["remove", str(red), "--data-dir", data]) == 0
    hnsw = corpus.paths.index_store("fake-image").load()
    assert isinstance(hnsw, HnswIndex)
    assert hnsw.tombstones == 1
    assert main(["index", "build", "--data-dir", data]) == 0
    rebuilt = corpus.paths.index_store("fake-image").load()
    assert isinstance(rebuilt, HnswIndex)
    assert rebuilt.tombstones == 0
    assert len(rebuilt) == N_IMAGES - 1
    assert main(["index", "list", "--data-dir", data]) == 0
    assert "hnsw-ip" in capsys.readouterr().out
    assert main(["index", "rollback", "--data-dir", data]) == 0
    rolled_back = corpus.paths.index_store("fake-image").load()
    assert isinstance(rolled_back, HnswIndex)
    assert rolled_back.tombstones == 1


def test_watcher_reloads_and_survives_errors() -> None:
    class Service:
        def __init__(self) -> None:
            self.calls = 0
            self.versions: dict[str, str] = {}

        def reload(self) -> bool:
            self.calls += 1
            if self.calls == 1:
                raise CorpusInconsistentError("half done")
            if self.calls == 2:
                raise OSError("disk hiccup")
            return True

    service = Service()

    async def run() -> None:
        task = asyncio.create_task(_watch_indexes(service, 0.01))  # type: ignore[arg-type]
        while service.calls < 3:
            await asyncio.sleep(0.01)
        task.cancel()

    asyncio.run(run())
    assert service.calls >= 3


def test_ingest_publishes_checkpoints(
    corpus: Corpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import imgsearch.corpus as corpus_module

    monkeypatch.setattr(corpus_module, "CHECKPOINT", 2)
    folder = tmp_path / "batch"
    folder.mkdir()
    for i, (a, b) in enumerate([("red", "green"), ("blue", "white"), ("black", "yellow")]):
        (folder / f"{i}.png").write_bytes(image_bytes(split(a, b), "PNG"))
    store = corpus.paths.index_store("fake-image")
    before = len(store.versions())
    ingest_folder(folder, corpus.paths, [corpus.image_encoder, corpus.text_encoder], batch_size=1)
    assert len(store.load()) == N_IMAGES + 3
    assert len(np.unique(store.versions())) <= 3  # pruned to the newest three
    assert store.history()[before:]  # more than one activation during the run


def test_removing_many_from_hnsw_rebuilds(corpus: Corpus) -> None:
    data = str(corpus.paths.root)
    assert main(["index", "build", "--data-dir", data, "--kind", "hnsw", "--m", "8"]) == 0
    ids = MetadataStore(corpus.paths.metadata).all_ids()
    remove_images(corpus.paths, ids[:2])  # 20%: tombstones
    index = corpus.paths.index_store("fake-image").load()
    assert isinstance(index, HnswIndex)
    assert index.tombstones == 2
    remove_images(corpus.paths, ids[2:4])  # 40%: over the threshold, rebuilt
    index = corpus.paths.index_store("fake-image").load()
    assert isinstance(index, HnswIndex)
    assert index.tombstones == 0
    assert len(index) == N_IMAGES - 4
    assert len(corpus.service()) == N_IMAGES - 4
