"""Image metadata in SQLite, keyed by the same stable integer IDs as the vector index.

Images are deduplicated by the SHA-256 of their bytes, so re-ingesting a folder, or two
files whose names differ only in zero-padding (`139.jpg` vs `000000000139.jpg`), never
creates two records for the same picture or one record for two pictures.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY,
    sha256      TEXT    NOT NULL UNIQUE,
    filename    TEXT    NOT NULL,
    width       INTEGER NOT NULL CHECK (width > 0),
    height      INTEGER NOT NULL CHECK (height > 0),
    colours     TEXT    NOT NULL DEFAULT '{}',
    caption     TEXT,
    licence     TEXT,
    author      TEXT,
    source_url  TEXT,
    created_at  TEXT    NOT NULL
);
-- Ids of removed images. Never handed out again, so a stale index entry or thumbnail can
-- never point at a different picture.
CREATE TABLE IF NOT EXISTS retired_ids (id INTEGER PRIMARY KEY);
"""


@dataclass(frozen=True)
class ImageRecord:
    id: int
    sha256: str
    filename: str
    width: int
    height: int
    colours: dict[str, float] = field(default_factory=dict[str, float])
    caption: str | None = None
    licence: str | None = None
    author: str | None = None
    source_url: str | None = None


@dataclass(frozen=True)
class NewImage:
    sha256: str
    filename: str
    width: int
    height: int
    colours: dict[str, float]
    caption: str | None = None
    licence: str | None = None
    author: str | None = None
    source_url: str | None = None


_COLUMNS = "id, sha256, filename, width, height, colours, caption, licence, author, source_url"


def _row_to_record(row: sqlite3.Row) -> ImageRecord:
    return ImageRecord(
        id=row["id"],
        sha256=row["sha256"],
        filename=row["filename"],
        width=row["width"],
        height=row["height"],
        colours=json.loads(row["colours"]),
        caption=row["caption"],
        licence=row["licence"],
        author=row["author"],
        source_url=row["source_url"],
    )


class MetadataStore:
    def __init__(self, path: Path, *, read_only: bool = False, live: bool = False) -> None:
        """`read_only` opens an existing database without ever writing to it (the API
        runs on a read-only filesystem in Lambda). Read-only stores assume the file never
        changes, unless `live` says another process may write to it."""
        self.path = path
        self.read_only = read_only
        self.live = live
        if read_only:
            if not path.is_file():
                raise FileNotFoundError(f"metadata database not found: {path}")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        # One short-lived connection per operation: safe to call from request threads.
        if self.read_only:
            uri = f"{self.path.resolve().as_uri()}?mode=ro" + ("" if self.live else "&immutable=1")
            conn = sqlite3.connect(uri, uri=True)
        else:
            conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def add(self, image: NewImage) -> tuple[int, bool]:
        """Insert `image`; return (id, created). An image already stored (same SHA-256)
        returns its existing id with created=False."""
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM images WHERE sha256 = ?", (image.sha256,)
            ).fetchone()
            if existing is not None:
                return int(existing["id"]), False
            id_ = _next_id(conn)
            conn.execute(
                "INSERT INTO images (id, sha256, filename, width, height, colours, caption,"
                " licence, author, source_url, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    id_,
                    image.sha256,
                    image.filename,
                    image.width,
                    image.height,
                    json.dumps(image.colours),
                    image.caption,
                    image.licence,
                    image.author,
                    image.source_url,
                    datetime.now(UTC).isoformat(timespec="seconds"),
                ),
            )
            return id_, True

    def add_many(self, images: Iterable[NewImage]) -> list[int]:
        """Insert images in one transaction and return their ids. All or nothing: an image
        that is already stored (same SHA-256) raises sqlite3.IntegrityError."""
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._connect() as conn:
            first = _next_id(conn)
            rows = [
                (
                    id_,
                    i.sha256,
                    i.filename,
                    i.width,
                    i.height,
                    json.dumps(i.colours),
                    i.caption,
                    i.licence,
                    i.author,
                    i.source_url,
                    now,
                )
                for id_, i in enumerate(images, start=first)
            ]
            conn.executemany(
                "INSERT INTO images (id, sha256, filename, width, height, colours, caption,"
                " licence, author, source_url, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        return [r[0] for r in rows]

    def find_by_sha256(self, sha256: str) -> int | None:
        with self._connect() as conn:
            row = conn.execute("SELECT id FROM images WHERE sha256 = ?", (sha256,)).fetchone()
        return None if row is None else int(row["id"])

    def get(self, id_: int) -> ImageRecord | None:
        return self.get_many([id_])[0]

    def get_many(self, ids: Sequence[int]) -> list[ImageRecord | None]:
        """Records in the same order as `ids`; None where an id is unknown."""
        if not ids:
            return []
        wanted = [int(i) for i in ids]
        placeholders = ",".join("?" * len(set(wanted)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM images WHERE id IN ({placeholders})",  # noqa: S608 - placeholders only
                sorted(set(wanted)),
            ).fetchall()
        by_id = {int(r["id"]): _row_to_record(r) for r in rows}
        return [by_id.get(i) for i in wanted]

    def remove(self, ids: Sequence[int]) -> int:
        """Delete these images' records and retire their ids. Returns how many existed."""
        wanted = sorted({int(i) for i in ids})
        with self._connect() as conn:
            removed = 0
            for start in range(0, len(wanted), 500):
                chunk = wanted[start : start + 500]
                marks = ",".join("?" * len(chunk))
                cursor = conn.execute(f"DELETE FROM images WHERE id IN ({marks})", chunk)  # noqa: S608 - placeholders only
                removed += cursor.rowcount
            conn.executemany(
                "INSERT OR IGNORE INTO retired_ids (id) VALUES (?)", [(i,) for i in wanted]
            )
        return removed

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM images").fetchone()[0])

    def all_ids(self) -> list[int]:
        with self._connect() as conn:
            return [int(r[0]) for r in conn.execute("SELECT id FROM images ORDER BY id")]

    def filenames(self) -> list[tuple[int, str]]:
        """(id, filename) of every image, by id."""
        with self._connect() as conn:
            return [
                (r[0], r[1]) for r in conn.execute("SELECT id, filename FROM images ORDER BY id")
            ]

    def extent(self) -> tuple[int, int]:
        """Number of images and highest id."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM images").fetchone()
        return int(row[0]), int(row[1])

    def page(self, after: int, limit: int, licence: str | None = None) -> list[ImageRecord]:
        """Up to `limit` records with ids above `after`, in id order (the gallery's cursor)."""
        where, params = "id > ?", [after]
        if licence is not None:
            where, params = where + " AND licence = ?", [after, licence]
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM images WHERE {where} ORDER BY id LIMIT ?",  # noqa: S608 - fixed text
                [*params, limit],
            ).fetchall()
        return [_row_to_record(r) for r in rows]

    def licences(self) -> dict[str, int]:
        """Images per licence (None as "unknown"), most common first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT COALESCE(licence, 'unknown'), COUNT(*) AS n FROM images"
                " GROUP BY licence ORDER BY n DESC"
            ).fetchall()
        return {str(r[0]): int(r[1]) for r in rows}

    def shapes(self) -> dict[str, Any]:
        """Orientation counts and the median size of the original images."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT SUM(width > height), SUM(width < height), SUM(width = height),"
                " SUM(caption IS NOT NULL AND caption != '') FROM images"
            ).fetchone()
            count = int(conn.execute("SELECT COUNT(*) FROM images").fetchone()[0])
            middle = conn.execute(
                "SELECT width, height FROM images ORDER BY width * height LIMIT 1 OFFSET ?",
                (count // 2,),
            ).fetchone()
        return {
            "landscape": int(row[0] or 0),
            "portrait": int(row[1] or 0),
            "square": int(row[2] or 0),
            "captioned": int(row[3] or 0),
            "median_size": [int(middle[0]), int(middle[1])] if middle else None,
        }

    def iter_colours(self) -> Generator[tuple[int, dict[str, float]]]:
        with self._connect() as conn:
            for row in conn.execute("SELECT id, colours FROM images"):
                yield int(row[0]), json.loads(row[1])


def _next_id(conn: sqlite3.Connection) -> int:
    row = conn.execute(
        "SELECT MAX(COALESCE((SELECT MAX(id) FROM images), 0),"
        " COALESCE((SELECT MAX(id) FROM retired_ids), 0)) + 1"
    ).fetchone()
    return int(row[0])
