from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from imgsearch.metadata import MetadataStore, NewImage


def new(sha: str, colours: dict[str, float] | None = None, **kw: object) -> NewImage:
    base: dict[str, object] = {"sha256": sha, "filename": f"{sha}.jpg", "width": 10, "height": 10}
    base.update(kw)
    return NewImage(colours=colours or {}, **base)  # type: ignore[arg-type]


@pytest.fixture
def store(tmp_path: Path) -> MetadataStore:
    return MetadataStore(tmp_path / "m.sqlite")


def test_add_assigns_ids_and_dedupes_by_hash(store: MetadataStore) -> None:
    a, created_a = store.add(new("aaa"))
    b, created_b = store.add(new("bbb"))
    again, created_again = store.add(new("aaa", filename="renamed.jpg"))
    assert (created_a, created_b, created_again) == (True, True, False)
    assert again == a != b
    assert store.count() == 2
    assert store.find_by_sha256("bbb") == b
    assert store.find_by_sha256("zzz") is None


def test_get_many_keeps_order_and_marks_missing(store: MetadataStore) -> None:
    a, _ = store.add(new("aaa", caption="first"))
    b, _ = store.add(new("bbb"))
    records = store.get_many([b, 999, a, b])
    assert [r.id if r else None for r in records] == [b, None, a, b]
    assert records[2] is not None
    assert records[2].caption == "first"
    assert store.get_many([]) == []


def test_ids_with_colour(store: MetadataStore) -> None:
    a, _ = store.add(new("a", {"red": 0.2, "blue": 0.8}))
    b, _ = store.add(new("b", {"red": 0.9}))
    store.add(new("c", {"red": 0.1}))
    store.add(new("d", {"green": 1.0}))
    assert store.ids_with_colour("red", 0.15, limit=10) == [b, a]
    assert store.ids_with_colour("red", 0.15, limit=1) == [b]
    assert store.ids_with_colour("purple", 0.0, limit=10) == []


def test_schema_rejects_invalid_rows(store: MetadataStore) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        store.add(new("x", width=0))


def test_read_only_store_never_writes(store: MetadataStore, tmp_path: Path) -> None:
    a, _ = store.add(new("aaa", {"red": 1.0}))
    db = tmp_path / "m.sqlite"
    before = db.read_bytes()
    ro = MetadataStore(db, read_only=True)
    assert ro.get(a) is not None
    assert ro.ids_with_colour("red", 0.5, limit=5) == [a]
    with pytest.raises(sqlite3.OperationalError):
        ro.add(new("bbb"))
    assert db.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.sqlite"]
    with pytest.raises(FileNotFoundError):
        MetadataStore(tmp_path / "missing.sqlite", read_only=True)
