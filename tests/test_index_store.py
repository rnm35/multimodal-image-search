"""Versioned index builds: publish, switch, roll back, prune, and the old layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from imgsearch.encoders.base import l2_normalise
from imgsearch.index import FlatIndex
from imgsearch.index_store import LEGACY, IndexStore, NoIndexError


def flat(n: int) -> FlatIndex:
    index = FlatIndex("test", 8)
    vecs = l2_normalise(np.random.default_rng(n).standard_normal((n, 8)))
    index.add(np.arange(1, n + 1, dtype=np.int64), vecs)
    return index


def test_empty_store(tmp_path: Path) -> None:
    store = IndexStore(tmp_path / "enc")
    assert not store.exists()
    assert store.versions() == []
    with pytest.raises(NoIndexError):
        store.load()
    with pytest.raises(NoIndexError):
        store.rollback()


def test_publish_switches_and_rollback_returns(tmp_path: Path) -> None:
    store = IndexStore(tmp_path / "enc")
    first = store.publish(flat(3))
    assert store.current() == first
    second = store.publish(flat(5))
    assert store.current() == second
    assert len(store.load()) == 5
    assert store.versions() == [first, second]
    assert store.rollback() == first
    assert len(store.load()) == 3
    assert store.rollback() == second  # rolling back a rollback goes forward again


def test_publish_without_activating(tmp_path: Path) -> None:
    store = IndexStore(tmp_path / "enc")
    first = store.publish(flat(3))
    staged = store.publish(flat(4), activate=False)
    assert store.current() == first
    assert len(store.load(staged)) == 4
    store.activate(staged)
    assert store.current() == staged
    with pytest.raises(NoIndexError):
        store.activate("no-such-version")


def test_prune_keeps_current_and_rollback_target(tmp_path: Path) -> None:
    store = IndexStore(tmp_path / "enc")
    names = [store.publish(flat(n)) for n in range(1, 6)]
    store.activate(names[0])  # an old version is active; the newest is the rollback target
    deleted = store.prune(keep=2)
    assert set(store.versions()) == {names[0], names[4]}
    assert set(deleted) == set(names[1:4])
    assert store.rollback() == names[4]


def test_unfinished_publish_is_ignored(tmp_path: Path) -> None:
    store = IndexStore(tmp_path / "enc")
    name = store.publish(flat(2))
    (store.versions_dir / "20991231T000000000000Z-flat-9.tmp").mkdir()
    assert store.versions() == [name]


def test_folder_from_before_versioning_still_loads(tmp_path: Path) -> None:
    legacy = flat(4)
    legacy.save(tmp_path / "enc")  # index.faiss directly in the encoder folder
    store = IndexStore(tmp_path / "enc")
    assert store.current() == LEGACY
    assert len(store.load()) == 4
    new = store.publish(flat(6))
    assert store.versions() == [LEGACY, new]
    assert store.rollback() == LEGACY
    assert len(store.load()) == 4
    assert LEGACY not in store.prune(keep=0)
