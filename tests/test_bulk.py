"""The large-corpus pipeline: manifest, embedding shards, assembly."""

from __future__ import annotations

import csv
import io
import sqlite3
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from apps.api.main import create_app
from imgsearch.bulk import embed, openimages
from imgsearch.bulk.assemble import MAX_HASH_BITS, assemble, duplicates, load_shards
from imgsearch.bulk.embed import Failure, Prepared, difference_hash, prepare, process_shard
from imgsearch.bulk.openimages import (
    ALLOWED_LICENCE,
    Entry,
    FetchError,
    choose,
    fetch,
    read_manifest,
    read_metadata,
    write_manifest,
)
from imgsearch.bulk.safety import SCREENS, unsafe_screen
from imgsearch.config import Settings
from imgsearch.corpus import CorpusPaths
from imgsearch.encoders.base import Vectors, l2_normalise
from imgsearch.metadata import MetadataStore, NewImage
from imgsearch.search import SearchService

from .conftest import COLOURS, FakeTextEncoder, image_bytes, solid, split


def entry(id_: str, rotation: int = 0, title: str = "t") -> Entry:
    return Entry(
        id_, "validation", ALLOWED_LICENCE, "Ana", "https://a", "https://s", title, rotation
    )


def nothing_unsafe(vectors: Vectors) -> Any:
    return np.zeros(len(vectors), dtype=np.bool_)


# ------------------------------------------------------------------ manifest


def test_metadata_keeps_only_allowed_licences(tmp_path: Path) -> None:
    path = tmp_path / "meta.csv"
    columns = "ImageID Subset OriginalLandingURL License AuthorProfileURL Author Title Rotation"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerow(["a", "validation", "s", ALLOWED_LICENCE, "u", "Zoë", "x, y", "270.0"])
        writer.writerow(["b", "validation", "s", "https://all-rights-reserved", "u", "n", "t", ""])
        writer.writerow(["c", "validation", "s", ALLOWED_LICENCE, "u", "n", "t", ""])
    entries = list(read_metadata(path))
    assert [(e.id, e.rotation) for e in entries] == [("a", 270), ("c", 0)]
    assert entries[0].url.endswith("/validation/a.jpg")


def test_smaller_manifest_is_a_prefix_whatever_the_input_order() -> None:
    entries = [entry(f"{i:04x}") for i in range(50)]
    ten = choose(iter(entries), 10)
    assert choose(iter(entries[::-1]), 30)[:10] == ten


def test_manifest_round_trips_awkward_text(tmp_path: Path) -> None:
    entries = [entry("a", 90, 'com,ma "quote"\nnewline'), entry("b", 0, "日本\u2028x")]
    write_manifest(entries, tmp_path / "m.csv")
    assert read_manifest(tmp_path / "m.csv") == entries


# ------------------------------------------------------------------ download


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes, length: int | None = None) -> None:
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if length is None else length)}


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    def sleep(_: float) -> None: ...

    monkeypatch.setattr(openimages.time, "sleep", sleep)


def serve(monkeypatch: pytest.MonkeyPatch, *replies: FakeResponse | Exception) -> list[str]:
    calls: list[str] = []
    queue = list(replies)

    def urlopen(url: str, timeout: float) -> FakeResponse:
        calls.append(url)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(openimages.urllib.request, "urlopen", urlopen)
    return calls


@pytest.mark.usefixtures("no_sleep")
def test_fetch_retries_errors_and_truncated_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = serve(monkeypatch, TimeoutError(), FakeResponse(b"ab", 5), FakeResponse(b"abcde"))
    assert fetch(entry("a"), tmp_path).read_bytes() == b"abcde"
    assert len(calls) == 3
    assert fetch(entry("a"), tmp_path).exists()  # already there: no new request
    assert len(calls) == 3
    assert [p.name for p in tmp_path.iterdir()] == ["a.jpg"]


@pytest.mark.usefixtures("no_sleep")
def test_fetch_gives_up_at_once_when_missing_and_eventually_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = urllib.error.HTTPError("u", 404, "gone", Message(), None)
    calls = serve(monkeypatch, missing)
    with pytest.raises(FetchError, match="404"):
        fetch(entry("a"), tmp_path)
    assert len(calls) == 1
    calls = serve(monkeypatch, *[OSError("down")] * 4)
    with pytest.raises(FetchError, match="down"):
        fetch(entry("a"), tmp_path)
    assert len(calls) == 4


# ------------------------------------------------------------------ preparing images


def test_difference_hash_survives_resizing_and_recompression() -> None:
    noise = np.random.default_rng(0).integers(0, 255, (9, 12, 3), dtype=np.uint8)
    image = Image.fromarray(noise).resize((400, 300), Image.Resampling.BICUBIC)
    copy = Image.open(io.BytesIO(image_bytes(image.resize((200, 150)))))
    other = Image.fromarray(noise[::-1, ::-1].copy()).resize((400, 300), Image.Resampling.BICUBIC)

    def bits_apart(a: Image.Image, b: Image.Image) -> int:
        return (int(difference_hash(a), 16) ^ int(difference_hash(b), 16)).bit_count()

    assert bits_apart(copy, image) <= MAX_HASH_BITS
    assert bits_apart(other, image) > 10


def make_folders(out: Path) -> Path:
    for name in ("raw", "thumbs", "large"):
        (out / name).mkdir()
    return out / "raw"


def test_prepare_turns_sideways_photos_upright(tmp_path: Path) -> None:
    raw = make_folders(tmp_path)
    # Upright: red on the left. Stored a quarter turn clockwise, so 90 counterclockwise fixes it.
    upright = split("red", "blue", (800, 600))
    (raw / "a.jpg").write_bytes(image_bytes(upright.rotate(-90, expand=True)))
    result = prepare(entry("a", 90), raw, tmp_path)
    assert isinstance(result, Prepared)
    assert (result.record["width"], result.record["height"]) == (800, 600)
    assert result.model_input.size == (224, 224)
    left = result.model_input.getpixel((20, 112))
    assert isinstance(left, tuple)
    assert left[0] > 150 > left[2]
    assert Image.open(tmp_path / "thumbs" / "a.webp").size == (256, 192)
    assert Image.open(tmp_path / "large" / "a.webp").size == (512, 384)


def test_prepare_reports_bad_images(tmp_path: Path) -> None:
    raw = make_folders(tmp_path)
    (raw / "bad.jpg").write_bytes(b"nonsense")
    assert prepare(entry("bad"), raw, tmp_path) == Failure("bad", "invalid_image")
    missing = prepare(entry("missing"), raw, tmp_path)
    assert isinstance(missing, Failure)
    assert missing.reason.startswith("unreadable")


# ------------------------------------------------------------------ shards and assembly


@pytest.fixture
def shards_out(tmp_path: Path) -> Path:
    """Six colours, a byte-identical copy of red, and one broken file, in one shard."""
    out = tmp_path / "out"
    raw = out / "raw"
    raw.mkdir(parents=True)
    for name in COLOURS:
        (raw / f"{name}.jpg").write_bytes(image_bytes(solid(name)))
    (raw / "red2.jpg").write_bytes(image_bytes(solid("red")))
    (raw / "broken.jpg").write_bytes(b"nonsense")
    entries = [entry(n) for n in [*COLOURS, "red2", "broken"]]
    with ThreadPoolExecutor(2) as pool:
        stats = process_shard(0, entries, raw, out, FakeTextEncoder(), pool, batch_size=3)
    assert (stats["images"], stats["ok"], stats["failed"]) == (8, 7, 1)
    return out


def test_finished_shards_are_skipped_and_unfinished_ones_redone(shards_out: Path) -> None:
    entries = [entry(n) for n in [*COLOURS, "red2", "broken"]]
    encoder = FakeTextEncoder()
    with ThreadPoolExecutor(1) as pool:
        process_shard(0, entries, shards_out / "raw", shards_out, encoder, pool)
        assert encoder.image_calls == 0
        before = np.load(shards_out / "shards" / "00000.npy")
        (shards_out / "shards" / "00000.json").unlink()  # as if stopped before the end
        process_shard(0, entries, shards_out / "raw", shards_out, encoder, pool)
        assert encoder.image_calls == 1
        np.testing.assert_array_equal(np.load(shards_out / "shards" / "00000.npy"), before)
        with pytest.raises(ValueError, match="not other"):
            process_shard(0, entries, shards_out, shards_out, FakeTextEncoder("other"), pool)


def test_embed_manifest_discards_originals_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched: list[str] = []

    def fake_fetch(e: Any, folder: Path) -> Path:
        path = folder / f"{e.id}.jpg"
        if not path.exists():
            fetched.append(e.id)
            path.write_bytes(image_bytes(solid(e.id)))
        return path

    monkeypatch.setattr(embed, "fetch", fake_fetch)
    monkeypatch.setattr(embed, "ProcessPoolExecutor", ThreadPoolExecutor)
    raw, out = tmp_path / "raw", tmp_path / "out"
    entries = [entry(n) for n in COLOURS]

    def run() -> list[dict[str, Any]]:
        return embed.embed_manifest(
            entries, raw, out, FakeTextEncoder(), workers=2, shard_size=2, discard_originals=True
        )

    first = run()
    assert sum(s["ok"] for s in first) == len(COLOURS)
    assert sorted(fetched) == sorted(COLOURS)
    assert list(raw.iterdir()) == []
    assert run() == first
    assert len(fetched) == len(COLOURS)  # nothing downloaded again


def test_network_outage_does_not_finish_a_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(*_: object) -> Path:
        raise FetchError("offline")

    monkeypatch.setattr(embed, "fetch", offline)
    with ThreadPoolExecutor(1) as pool, pytest.raises(embed.TooManyFailuresError):
        process_shard(0, [entry("a")], tmp_path / "raw", tmp_path, FakeTextEncoder(), pool)
    assert not (tmp_path / "shards" / "00000.json").exists()


def test_unfinished_shards_are_not_loaded(shards_out: Path) -> None:
    (shards_out / "shards" / "00000.json").unlink()
    with pytest.raises(FileNotFoundError, match="no finished shards"):
        load_shards(shards_out)


def test_assembled_corpus_is_searchable(shards_out: Path, tmp_path: Path) -> None:
    encoder = FakeTextEncoder()
    paths = CorpusPaths(tmp_path / "corpus")
    shards = load_shards(shards_out)

    def unsafe(vectors: Vectors) -> Any:
        return np.array([r["id"] == "black" for r in shards.records])

    report = assemble(shards, shards_out, paths, encoder, unsafe)
    assert report == {
        "manifest": 8,
        "failed": {"invalid_image": 1},
        "unsafe": 1,
        "duplicates": 1,
        "indexed": 5,
    }
    service = SearchService(paths, encoder, encoder)
    hit = service.search_by_text("blue", k=1).hits[0].record
    assert (hit.filename, hit.author, hit.source_url) == ("blue.jpg", "Ana", "https://s")
    assert hit.licence == ALLOWED_LICENCE
    assert all(paths.thumb(i).exists() for i in service.store.all_ids())
    with pytest.raises(FileExistsError):
        assemble(shards, shards_out, paths, encoder, nothing_unsafe)


def test_duplicates_need_both_signals() -> None:
    def record(dhash: str, sha: str) -> dict[str, Any]:
        return {"dhash": dhash, "sha256": sha}

    base, near, far = "0000000000000000", "0000000000010101", "0000000000010111"
    records = [
        record(base, "1"),
        record(near, "2"),  # 3 bits away, same picture
        record(near, "3"),  # 3 bits away, another picture
        record(far, "4"),  # 4 bits away, same vector
        record("ffffffffffffffff", "1"),  # the same file again
    ]
    vectors = l2_normalise(np.array([[1, 0], [1, 0.01], [0, 1], [1, 0], [0, 1]], dtype=np.float32))
    assert duplicates(records, vectors).tolist() == [False, True, False, False, True]


def test_add_many_is_all_or_nothing(tmp_path: Path) -> None:
    store = MetadataStore(tmp_path / "m.sqlite")

    def image(sha: str) -> NewImage:
        return NewImage(sha, f"{sha}.jpg", 1, 1, {})

    assert store.add_many([image("a"), image("b")]) == [1, 2]
    with pytest.raises(sqlite3.IntegrityError):
        store.add_many([image("c"), image("a")])
    assert store.add_many([image("d")]) == [3]
    assert store.all_ids() == [1, 2, 3]


def test_unsafe_screen_drops_images_close_to_a_description() -> None:
    encoder = FakeTextEncoder()
    described = encoder.encode_texts(["a dead body"])
    screen = unsafe_screen(encoder)
    assert screen(described).tolist() == [True]
    everything = encoder.encode_texts([text for texts, _ in SCREENS for text in texts])
    opposite = l2_normalise(-everything.sum(axis=0))
    assert screen(opposite).tolist() == [False]


def test_api_returns_attribution(shards_out: Path, tmp_path: Path) -> None:
    encoder = FakeTextEncoder()
    paths = CorpusPaths(tmp_path / "corpus")
    assemble(load_shards(shards_out), shards_out, paths, encoder, nothing_unsafe)
    service = SearchService(paths, encoder, encoder)
    app = create_app(Settings(data_dir=paths.root), service_factory=lambda _: service)
    with TestClient(app) as client:
        hit = client.get("/api/v1/search/text", params={"q": "blue", "k": 1}).json()["results"][0]
    assert (hit["author"], hit["licence"], hit["source_url"]) == (
        "Ana",
        ALLOWED_LICENCE,
        "https://s",
    )
