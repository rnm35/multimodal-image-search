"""Evaluation harness: loaders, safe downloads, the runner and the report, on tiny
generated datasets with the fake encoders (no downloads, no models)."""

from __future__ import annotations

import io
import json
import pickle
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from imgsearch.eval import report
from imgsearch.eval.datasets import load_coco5k, load_holidays, load_plain_pickle, load_revisitop
from imgsearch.eval.download import (
    ChecksumError,
    Lock,
    Source,
    content_digest,
    extract_jpgs,
    prepare,
)
from imgsearch.eval.runner import load_benchmark_image, rank, run_benchmark

from .conftest import FakeTextEncoder, image_bytes, solid, split

# ------------------------------------------------------------------ dataset fixtures


def make_holidays(root: Path) -> None:
    jpg = root / "jpg"
    jpg.mkdir(parents=True)
    groups = {1000: ["red", "red"], 1001: ["blue", "blue", "blue"], 1002: ["green", "yellow"]}
    for group, colours in groups.items():
        for i, colour in enumerate(colours):
            (jpg / f"{group * 100 + i}.jpg").write_bytes(image_bytes(solid(colour)))


def make_revisitop(root: Path, name: str = "roxford5k") -> None:
    jpg = root / "jpg"
    jpg.mkdir(parents=True)
    db = {"a": solid("red"), "b": split("red", "black"), "c": solid("white"), "d": solid("blue")}
    for n, img in db.items():
        (jpg / f"{n}.jpg").write_bytes(image_bytes(img))
    # The query is red on the left only: the crop keeps the red part.
    (jpg / "q1.jpg").write_bytes(image_bytes(split("red", "blue", (64, 64))))
    gnd = {
        "imlist": list(db),
        "qimlist": ["q1"],
        "gnd": [{"bbx": [0.0, 0.0, 31.0, 63.0], "easy": [0], "hard": [1], "junk": [2]}],
    }
    (root / f"gnd_{name}.pkl").write_bytes(pickle.dumps(gnd, protocol=2))


def make_coco(root: Path) -> None:
    (root / "images").mkdir(parents=True)
    entries: list[dict[str, object]] = []
    for i, colour in enumerate(["red", "blue", "green", "yellow"]):
        name = f"COCO_val2014_{i:012d}.jpg"
        (root / "images" / name).write_bytes(image_bytes(solid(colour)))
        sentences = [{"raw": f" a {colour} thing number {j} "} for j in range(6)]
        entries.append(
            {
                "filename": name,
                "split": "val" if colour == "yellow" else "test",
                "sentences": sentences,
            }
        )
    (root / "dataset_coco.json").write_text(json.dumps({"images": entries}))


# ------------------------------------------------------------------ loaders


def test_holidays_loader(tmp_path: Path) -> None:
    make_holidays(tmp_path)
    ds = load_holidays(tmp_path)
    assert [p.name for p in ds.database] == [
        "100000.jpg",
        "100001.jpg",
        "100100.jpg",
        "100101.jpg",
        "100102.jpg",
        "100200.jpg",
        "100201.jpg",
    ]
    assert [q.image.name for q in ds.queries] == ["100000.jpg", "100100.jpg", "100200.jpg"]
    assert ds.queries[1].positives == {3, 4}
    assert ds.queries[1].junk == {2}  # the query itself


def test_revisitop_loader_and_protocols(tmp_path: Path) -> None:
    make_revisitop(tmp_path)
    medium = load_revisitop(tmp_path, "roxford5k", "medium")
    hard = load_revisitop(tmp_path, "roxford5k", "hard")
    assert [p.name for p in medium.database] == ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    assert (medium.queries[0].positives, medium.queries[0].junk) == ({0, 1}, {2})
    assert (hard.queries[0].positives, hard.queries[0].junk) == ({1}, {0, 2})
    assert medium.queries[0].bbox == (0.0, 0.0, 31.0, 63.0)


def test_ground_truth_pickle_cannot_run_code(tmp_path: Path) -> None:
    class Exploit:
        def __reduce__(self) -> tuple[object, tuple[str]]:
            return (print, ("this must never run",))

    path = tmp_path / "gnd_evil.pkl"
    path.write_bytes(pickle.dumps({"imlist": [Exploit()]}))
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        load_plain_pickle(path)


def test_coco_loader_keeps_test_split_and_five_captions(tmp_path: Path) -> None:
    make_coco(tmp_path)
    ds = load_coco5k(tmp_path)
    assert len(ds.images) == 3
    assert len(ds.captions) == 15
    assert ds.captions[0] == "a red thing number 0"
    assert ds.caption_image[:6] == [0, 0, 0, 0, 0, 1]


# ------------------------------------------------------------------ downloads


def make_archive(path: Path) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in [
            ("set/jpg/1.jpg", image_bytes(solid("red"))),
            ("set/jpg/sub/2.JPG", image_bytes(solid("blue"))),
            ("../../escape.jpg", b"evil"),
            ("set/._3.jpg", b"macos resource fork"),
            ("set/readme.txt", b"ignored"),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_extraction_flattens_and_cannot_escape(tmp_path: Path) -> None:
    archive = tmp_path / "a.tgz"
    make_archive(archive)
    dest = tmp_path / "out" / "jpg"
    assert extract_jpgs(archive, dest) == 3
    assert sorted(p.name for p in dest.iterdir()) == ["1.jpg", "2.JPG", "escape.jpg"]
    assert not (tmp_path / "escape.jpg").exists()
    assert not (tmp_path / "out" / "escape.jpg").exists()


def test_prepare_records_then_verifies_checksums(tmp_path: Path) -> None:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    make_archive(upstream / "images.tgz")
    (upstream / "gnd.pkl").write_bytes(pickle.dumps({"x": 1}))
    sources = (
        Source((upstream / "gnd.pkl").as_uri(), "gnd.pkl", "file"),
        Source((upstream / "images.tgz").as_uri(), "images.tgz", "tar"),
    )
    lock_path = tmp_path / "lock.json"
    root = tmp_path / "ds"
    digest = prepare("holidays", root, Lock(lock_path), sources=sources, log=lambda _: None)
    recorded = json.loads(lock_path.read_text())["holidays"]
    assert recorded["content_sha256"] == digest
    assert recorded["content_files"] == 4  # gnd.pkl + 3 images
    assert set(recorded) == {
        "sha256:gnd.pkl",
        "sha256:images.tgz",
        "content_sha256",
        "content_files",
    }
    assert not (root / "archives" / "images.tgz").exists()  # removed after extraction

    # Re-running is a no-op for extracted archives and still verifies the content.
    assert prepare("holidays", root, Lock(lock_path), sources=sources, log=lambda _: None) == digest

    # A changed source fails loudly instead of silently changing the benchmark.
    (root / "jpg" / "1.jpg").write_bytes(image_bytes(solid("green")))
    with pytest.raises(ChecksumError, match="content_sha256"):
        prepare("holidays", root, Lock(lock_path), sources=sources, log=lambda _: None)


def test_content_digest_depends_on_names_and_bytes(tmp_path: Path) -> None:
    (tmp_path / "a.jpg").write_bytes(b"1")
    first = content_digest(tmp_path)
    (tmp_path / "a.jpg").rename(tmp_path / "b.jpg")
    assert content_digest(tmp_path) != first
    (tmp_path / "archives").mkdir()
    (tmp_path / "archives" / "big.tgz").write_bytes(b"ignored")
    assert content_digest(tmp_path)[1] == 1


# ------------------------------------------------------------------ runner and report


def run(
    tmp_path: Path, dataset: str, encoder: FakeTextEncoder, name: str = "fake"
) -> dict[str, object]:
    path = run_benchmark(
        dataset,  # type: ignore[arg-type]
        name,
        data_root=tmp_path / "data",
        results_dir=tmp_path / "results",
        cache_dir=tmp_path / "cache",
        repo=tmp_path,
        encoder=encoder,
        log=lambda _: None,
    )
    return json.loads(path.read_text())


def test_rank_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    db, q = (
        rng.standard_normal((20, 8)).astype(np.float32),
        rng.standard_normal((3, 8)).astype(np.float32),
    )
    np.testing.assert_array_equal(rank(db, q, 20, "ip"), np.argsort(-(q @ db.T), axis=1))
    dist = ((q[:, None, :] - db[None, :, :]) ** 2).sum(axis=2)
    np.testing.assert_array_equal(rank(db, q, 5, "l2"), np.argsort(dist, axis=1)[:, :5])


def test_holidays_end_to_end(tmp_path: Path) -> None:
    make_holidays(tmp_path / "data" / "holidays")
    record = run(tmp_path, "holidays", FakeTextEncoder())
    results = record["results"]["standard"]  # type: ignore[index]
    # Groups 1000 and 1001 are identical colours (AP 1); in 1002 the positive is yellow
    # against a green query, so it is ranked below other images.
    assert 66.0 < results["mAP"] < 100.0
    assert record["sizes"] == {"database": 7, "queries": 3}
    assert record["git"] == {"commit": None, "dirty": None}  # tmp_path is not a repo
    assert {"python", "numpy", "faiss-cpu"} <= set(record["environment"])  # type: ignore[arg-type]


def test_revisitop_end_to_end_uses_crop_and_junk(tmp_path: Path) -> None:
    make_revisitop(tmp_path / "data" / "roxford5k")
    record = run(tmp_path, "roxford5k", FakeTextEncoder())
    results = record["results"]
    # The cropped (red) query ranks the red images first; white junk is ignored.
    assert results["medium"]["mAP"] == pytest.approx(100.0)  # type: ignore[index]
    assert results["hard"]["mP@1"] in (0.0, 100.0)  # type: ignore[index]
    assert set(results["medium"]) == {"mAP", "mP@1", "mP@5", "mP@10"}  # type: ignore[arg-type]


def test_coco_end_to_end_and_cache(tmp_path: Path) -> None:
    make_coco(tmp_path / "data" / "coco5k")
    encoder = FakeTextEncoder()
    record = run(tmp_path, "coco5k", encoder)
    assert record["results"] == {
        "text_to_image": {"R@1": 100.0, "R@5": 100.0, "R@10": 100.0},
        "image_to_text": {"R@1": 100.0, "R@5": 100.0, "R@10": 100.0},
    }
    encoded = (encoder.images_encoded, encoder.text_calls)
    run(tmp_path, "coco5k", encoder)
    assert (encoder.images_encoded, encoder.text_calls) == encoded  # served from the cache


def test_report_and_sanity_check(tmp_path: Path) -> None:
    make_coco(tmp_path / "data" / "coco5k")
    record = run(
        tmp_path, "coco5k", FakeTextEncoder(name="clip-vit-b-32-openai"), "clip-vit-b-32-openai"
    )
    out = tmp_path / "RESULTS.md"
    problems = report.write_report(tmp_path / "results", out)
    text = out.read_text()
    assert "## coco5k" in text
    assert "text_to_image R@1" in text
    assert str(record["run_id"]) in text
    # A perfect score on the toy set is far from the published ~30: flagged.
    assert problems
    assert "Sanity check FAILED" in text


def test_benchmark_images_are_rotated_upright(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[0x0112] = 6
    solid("red", (80, 40)).save(tmp_path / "r.jpg", exif=exif)
    assert load_benchmark_image(tmp_path / "r.jpg").size == (40, 80)
