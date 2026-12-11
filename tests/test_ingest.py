from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from imgsearch.corpus import CorpusPaths, ingest_folder
from imgsearch.metadata import MetadataStore

from .conftest import (
    Corpus,
    FakeImageEncoder,
    FakeTextEncoder,
    image_bytes,
    solid,
    write_default_images,
)

N_IMAGES = 10  # images written by write_default_images


def index_ids(paths: CorpusPaths, encoder: str) -> list[int]:
    store = paths.index_store(encoder)
    if not store.exists():
        return []
    index = store.load()
    ids = np.array(MetadataStore(paths.metadata).all_ids(), dtype=np.int64)
    return ids[index.contains(ids)].tolist()


def test_ingest_builds_consistent_corpus(corpus: Corpus) -> None:
    store = MetadataStore(corpus.paths.metadata)
    ids = store.all_ids()
    assert len(ids) == N_IMAGES
    for encoder in ("fake-image", "fake-text"):
        assert index_ids(corpus.paths, encoder) == ids
        assert len(corpus.paths.index_store(encoder).load()) == N_IMAGES
    assert sorted(p.name for p in corpus.paths.thumbs.iterdir()) == sorted(f"{i}.webp" for i in ids)


def test_colliding_names_are_separate_images(corpus: Corpus) -> None:
    """MSc bug 3: `139.npy` and `000000000139.npy` both sorted as 139, and the metadata
    lookup fell back to a LIKE prefix match. Here ids come from the database, and each
    file keeps its own record and vector."""
    store = MetadataStore(corpus.paths.metadata)
    records = {r.filename: r for r in store.get_many(store.all_ids()) if r}
    a, b = records["139.jpg"], records["000000000139.jpg"]
    assert a.id != b.id
    assert a.caption == "black and white halves"
    assert b.caption is None
    assert set(a.colours) == {"black", "white"}
    assert set(b.colours) == {"yellow", "blue"}
    index = corpus.paths.index_store("fake-image").load()
    assert not np.allclose(index.reconstruct(a.id), index.reconstruct(b.id))


def test_rerun_is_a_no_op(corpus: Corpus) -> None:
    calls = corpus.image_encoder.image_calls
    report = ingest_folder(corpus.folder, corpus.paths, [corpus.image_encoder, corpus.text_encoder])
    assert (report.added, report.already_indexed, report.reencoded) == (0, N_IMAGES, 0)
    assert corpus.image_encoder.image_calls == calls


def test_duplicates_and_rejects(tmp_path: Path) -> None:
    folder = tmp_path / "in"
    write_default_images(folder)
    shutil.copy(folder / "red.jpg", folder / "red_copy.jpg")
    (folder / "fake.jpg").write_bytes(image_bytes(solid("red"), "GIF"))
    (folder / "broken.jpg").write_bytes(b"\xff\xd8 not really a jpeg")
    (folder / "notes.txt").write_text("ignored")
    report = ingest_folder(folder, CorpusPaths(tmp_path / "data"), [FakeImageEncoder()])
    assert report.files_seen == N_IMAGES + 3
    assert report.added == N_IMAGES
    assert report.duplicates == 1
    assert sorted(report.rejected) == [
        ("broken.jpg", "invalid_image"),
        ("fake.jpg", "unsupported_format"),
    ]


def test_resumes_after_crash_mid_run(tmp_path: Path) -> None:
    folder = tmp_path / "in"
    write_default_images(folder)
    paths = CorpusPaths(tmp_path / "data")
    crashing = FakeImageEncoder()
    crashing.fail_after = 4
    with pytest.raises(RuntimeError, match="simulated crash"):
        ingest_folder(folder, paths, [crashing], batch_size=4)
    # Metadata for the failed batch was stored, but its vectors were not.
    assert MetadataStore(paths.metadata).count() > len(index_ids(paths, "fake-image"))

    report = ingest_folder(folder, paths, [FakeImageEncoder()], batch_size=4)
    ids = MetadataStore(paths.metadata).all_ids()
    assert len(ids) == N_IMAGES
    assert index_ids(paths, "fake-image") == ids
    assert report.reencoded > 0


def test_new_encoder_backfills_existing_images(make_corpus: Callable[..., Corpus]) -> None:
    corpus = make_corpus()
    shutil.rmtree(corpus.paths.index_dir("fake-text"))
    text = FakeTextEncoder()
    report = ingest_folder(corpus.folder, corpus.paths, [corpus.image_encoder, text])
    assert report.reencoded == N_IMAGES
    assert report.added == 0
    assert index_ids(corpus.paths, "fake-text") == MetadataStore(corpus.paths.metadata).all_ids()
    # The image index was already complete, so its encoder did not run again.
    assert corpus.image_encoder.images_encoded == N_IMAGES
