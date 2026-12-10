"""Open Images V7: choose images, keep their attribution, fetch them from the public copy.

A manifest is a CSV with one row per chosen image. Choice and order depend only on the
image ids (sorted by hash), so a smaller manifest is always a prefix of a larger one, and
shards are the same on every machine.
"""

from __future__ import annotations

import csv
import hashlib
import heapq
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields
from pathlib import Path

ALLOWED_LICENCE = "https://creativecommons.org/licenses/by/2.0/"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"
MAX_BYTES = 20 * 1024 * 1024


@dataclass(frozen=True)
class Entry:
    id: str
    split: str
    licence: str
    author: str
    author_url: str
    source_url: str
    title: str
    rotation: int  # degrees counterclockwise to turn the image upright

    @property
    def url(self) -> str:
        return IMAGE_URL.format(split=self.split, id=self.id)


class FetchError(RuntimeError):
    pass


def read_metadata(path: Path) -> Iterator[Entry]:
    """Entries of an Open Images metadata CSV whose licence allows redistribution."""
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["License"] != ALLOWED_LICENCE:
                continue
            yield Entry(
                id=row["ImageID"],
                split=row["Subset"],
                licence=row["License"],
                author=row["Author"],
                author_url=row["AuthorProfileURL"],
                source_url=row["OriginalLandingURL"],
                title=row["Title"],
                rotation=int(float(row["Rotation"] or 0)) % 360,
            )


def choose(entries: Iterator[Entry], n: int) -> list[Entry]:
    return heapq.nsmallest(n, entries, key=lambda e: hashlib.sha256(e.id.encode()).digest())


def write_manifest(entries: list[Entry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, [field.name for field in fields(Entry)], lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(e) for e in entries)
    tmp.replace(path)


def read_manifest(path: Path) -> list[Entry]:
    with path.open(encoding="utf-8", newline="") as f:
        return [
            Entry(**{**row, "rotation": int(row["rotation"])})  # pyright: ignore[reportArgumentType]
            for row in csv.DictReader(f)
        ]


def fetch(entry: Entry, folder: Path, *, attempts: int = 4) -> Path:
    """Download one image unless it is already in `folder`. Missing images fail at once;
    other errors are retried with a growing delay."""
    path = folder / f"{entry.id}.jpg"
    if path.exists():
        return path
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(entry.url, timeout=30) as response:  # noqa: S310 - https
                data = response.read(MAX_BYTES + 1)
                expected = response.headers.get("Content-Length")
            if len(data) > MAX_BYTES:
                raise FetchError(f"{entry.id}: larger than {MAX_BYTES} bytes")
            if expected is not None and len(data) != int(expected):
                raise OSError(f"got {len(data)} of {expected} bytes")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
            return path
        except urllib.error.HTTPError as exc:
            if exc.code in {403, 404}:
                raise FetchError(f"{entry.id}: HTTP {exc.code}") from exc
            last: Exception = exc
        except OSError as exc:  # URLError and timeouts included
            last = exc
        if attempt + 1 < attempts:
            time.sleep(2**attempt)
    raise FetchError(f"{entry.id}: {last}")  # pyright: ignore[reportPossiblyUnboundVariable]
