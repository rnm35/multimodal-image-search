"""Turn a manifest into embeddings and thumbnails, one shard at a time.

A shard is a fixed slice of the manifest. Finishing one writes, under the output folder:

    shards/00042.npy           float16 vectors, one row per image
    shards/00042.jsonl         one record per row: attribution, size, colours, hashes
    shards/00042.failed.jsonl  images that could not be used, with the reason
    shards/00042.json          counts and timings; written last, so it marks completion
    thumbs/<id>.webp           at most 256 px, for the results grid
    large/<id>.webp            at most 512 px, for a single-image view

Re-running skips finished shards and redoes unfinished ones, overwriting the same files,
so a job can be stopped or retried at any point.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..colours import dominant_colours
from ..encoders.base import TextEncoder
from ..images import ImageError, ImageLimits, load_image, make_thumbnail
from .openimages import Entry, FetchError, fetch

SHARD_SIZE = 1000
MAX_FAILED_DOWNLOADS = 0.1  # share of a shard; about 0 is normal
MODEL_SIZE = 224
THUMB_SIZE = 256
LARGE_SIZE = 512
LIMITS = ImageLimits(max_bytes=20 * 1024 * 1024)


@dataclass(frozen=True)
class Prepared:
    record: dict[str, Any]
    model_input: Image.Image


@dataclass(frozen=True)
class Failure:
    id: str
    reason: str


class TooManyFailuresError(RuntimeError):
    pass


def difference_hash(image: Image.Image) -> str:
    """64-bit perceptual hash: nearly equal for resized or recompressed copies."""
    grey = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (grey[:, 1:] > grey[:, :-1]).ravel()
    return np.packbits(bits).tobytes().hex()


def _write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def prepare(entry: Entry, raw: Path, out: Path) -> Prepared | Failure:
    """Decode one image, write its thumbnails and return what the model needs. Runs in a
    worker process."""
    try:
        data = (raw / f"{entry.id}.jpg").read_bytes()
        image = load_image(data, LIMITS)
    except OSError as exc:
        return Failure(entry.id, f"unreadable: {type(exc).__name__}")
    except ImageError as exc:
        return Failure(entry.id, exc.code)
    if entry.rotation:
        image = image.rotate(entry.rotation, expand=True)
    width, height = image.size
    large = image.copy()
    large.thumbnail((LARGE_SIZE, LARGE_SIZE), Image.Resampling.LANCZOS)
    _write(out / "large" / f"{entry.id}.webp", make_thumbnail(large, LARGE_SIZE))
    _write(out / "thumbs" / f"{entry.id}.webp", make_thumbnail(large, THUMB_SIZE))
    record = {
        **asdict(entry),
        "sha256": hashlib.sha256(data).hexdigest(),
        "dhash": difference_hash(image),
        "width": width,
        "height": height,
        "colours": dominant_colours(image),
    }
    # The same resize the encoder would do, so the vectors are unchanged.
    return Prepared(record, image.resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BICUBIC))


def _jsonl(rows: Sequence[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


def fetch_all(entries: Sequence[Entry], raw: Path, fetchers: int = 16) -> list[Failure | None]:
    """Download the images that are not in `raw` yet; a Failure for each that could not be."""
    raw.mkdir(parents=True, exist_ok=True)

    def fetch_one(entry: Entry) -> Failure | None:
        try:
            fetch(entry, raw)
        except FetchError as exc:
            return Failure(entry.id, f"download: {exc}")
        return None

    with ThreadPoolExecutor(fetchers) as threads:
        return list(threads.map(fetch_one, entries))


def process_shard(
    number: int,
    entries: Sequence[Entry],
    raw: Path,
    out: Path,
    encoder: TextEncoder,
    pool: Executor,
    *,
    fetchers: int = 16,
    batch_size: int = 16,
) -> dict[str, Any]:
    stem = out / "shards" / f"{number:05d}"
    done = stem.with_suffix(".json")
    if done.exists():
        stats: dict[str, Any] = json.loads(done.read_text())
        if stats["encoder"] != encoder.name:
            raise ValueError(f"{done} was made with {stats['encoder']}, not {encoder.name}")
        return stats
    for folder in ("shards", "thumbs", "large"):
        (out / folder).mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    fetched = fetch_all(entries, raw, fetchers)
    failures = [f for f in fetched if f is not None]
    if len(failures) > MAX_FAILED_DOWNLOADS * len(entries):
        # A network problem, not missing images: do not record them all as failed.
        raise TooManyFailuresError(f"shard {number}: {len(failures)} downloads failed")
    present = [e for e, f in zip(entries, fetched, strict=True) if f is None]
    fetch_s = time.perf_counter() - start

    start = time.perf_counter()
    futures = [pool.submit(prepare, e, raw, out) for e in present]
    results = [f.result() for f in futures]
    prepare_s = time.perf_counter() - start
    failures += [r for r in results if isinstance(r, Failure)]
    good = [r for r in results if isinstance(r, Prepared)]

    start = time.perf_counter()
    chunks = [
        encoder.encode_images([p.model_input for p in good[i : i + batch_size]])
        for i in range(0, len(good), batch_size)
    ]
    vectors = np.concatenate(chunks) if chunks else np.empty((0, encoder.dim), np.float32)
    encode_s = time.perf_counter() - start

    tmp = stem.with_suffix(".tmp.npy")
    np.save(tmp, vectors.astype(np.float16))
    tmp.replace(stem.with_suffix(".npy"))
    _write(stem.with_suffix(".jsonl"), _jsonl([p.record for p in good]))
    _write(stem.with_suffix(".failed.jsonl"), _jsonl([asdict(f) for f in failures]))
    stats = {
        "shard": number,
        "encoder": encoder.name,
        "images": len(entries),
        "ok": len(good),
        "failed": len(failures),
        "fetch_s": round(fetch_s, 2),
        "prepare_s": round(prepare_s, 2),
        "encode_s": round(encode_s, 2),
    }
    _write(done, json.dumps(stats, indent=2).encode())
    return stats


def embed_manifest(
    entries: Sequence[Entry],
    raw: Path,
    out: Path,
    encoder: TextEncoder,
    *,
    workers: int = 4,
    shard_size: int = SHARD_SIZE,
    discard_originals: bool = False,
    log: Callable[[str], None] = lambda _: None,
) -> list[dict[str, Any]]:
    """Process every shard, downloading the next one meanwhile. `discard_originals` deletes
    each downloaded image once its shard is finished."""
    shards = [entries[i : i + shard_size] for i in range(0, len(entries), shard_size)]
    todo = [n for n in range(len(shards)) if not (out / "shards" / f"{n:05d}.json").exists()]
    following = dict(pairwise(todo))
    downloads: dict[int, Future[Any]] = {}
    stats: list[dict[str, Any]] = []
    with ProcessPoolExecutor(workers) as pool, ThreadPoolExecutor(1) as background:
        for number, shard in enumerate(shards):
            if number in downloads:
                downloads.pop(number).result()
            upcoming = following.get(number)
            if upcoming is not None:
                downloads[upcoming] = background.submit(fetch_all, shards[upcoming], raw)
            stats.append(process_shard(number, shard, raw, out, encoder, pool))
            if discard_originals:
                for entry in shard:
                    (raw / f"{entry.id}.jpg").unlink(missing_ok=True)
            log(json.dumps(stats[-1]))
    return stats
