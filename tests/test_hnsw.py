"""HNSW index: graph search, tombstones and filtered search."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from imgsearch import index as index_module
from imgsearch.encoders.base import l2_normalise
from imgsearch.index import (
    FlatIndex,
    HnswIndex,
    IdFilter,
    IndexSpec,
    VectorIndex,
    build_index,
    filtered_plan,
    live_vectors,
)

DIM = 16
N = 400


def vectors(n: int, seed: int = 0) -> np.ndarray:
    return l2_normalise(np.random.default_rng(seed).standard_normal((n, DIM)))


IDS = np.arange(N, dtype=np.int64) * 3 + 7  # ids are not positions
BASE = vectors(N)


def exact_top(queries: np.ndarray, k: int, ids: np.ndarray = IDS, base: np.ndarray = BASE):
    order = np.argsort(-(queries @ base.T), axis=1)[:, :k]
    return ids[order]


@pytest.fixture(params=[False, True], ids=["flat-vectors", "sq8"])
def hnsw(request: pytest.FixtureRequest) -> HnswIndex:
    index = HnswIndex("test", DIM, IndexSpec(kind="hnsw", m=16, ef_search=64, sq8=request.param))
    index.add(IDS, BASE)
    return index


def test_finds_the_same_neighbours_as_exact_search(hnsw: HnswIndex) -> None:
    queries = vectors(20, seed=1)
    _, ids = hnsw.search(queries, 5)
    expected = exact_top(queries, 5)
    recall = np.mean([len(set(a) & set(b)) / 5 for a, b in zip(ids, expected, strict=True)])
    assert recall >= 0.95


def test_added_vectors_are_found_without_a_rebuild(hnsw: HnswIndex) -> None:
    extra = vectors(10, seed=2)
    new_ids = np.arange(10_000, 10_010, dtype=np.int64)
    hnsw.add(new_ids, extra)
    assert len(hnsw) == N + 10
    _, ids = hnsw.search(extra, 1)
    assert ids[:, 0].tolist() == new_ids.tolist()


def test_removed_ids_are_never_returned(hnsw: HnswIndex) -> None:
    gone = IDS[:100]
    assert hnsw.remove(gone) == 100
    assert hnsw.remove(gone) == 0  # already removed
    assert len(hnsw) == N - 100
    assert hnsw.tombstones == 100
    assert not hnsw.contains(gone).any()
    _, ids = hnsw.search(BASE[:100], 10)
    assert not np.isin(ids, gone).any()
    with pytest.raises(ValueError, match="already"):
        hnsw.add(gone[:1], BASE[:1])  # a removed id stays reserved until a rebuild


def test_tombstones_survive_save_and_load(hnsw: HnswIndex, tmp_path: Path) -> None:
    hnsw.remove(IDS[:5])
    hnsw.save(tmp_path / "v")
    loaded = VectorIndex.load(tmp_path / "v")
    assert isinstance(loaded, HnswIndex)
    assert loaded.info() == hnsw.info()
    assert loaded.spec == hnsw.spec
    assert not loaded.contains(IDS[:5]).any()
    q = vectors(3, seed=4)
    np.testing.assert_array_equal(loaded.search(q, 5)[1], hnsw.search(q, 5)[1])
    # No tombstones: no removed.npy left behind from an earlier save.
    fresh = build_index(hnsw.spec, "test", DIM, *live_vectors(hnsw))
    fresh.save(tmp_path / "v")
    assert not (tmp_path / "v" / "removed.npy").exists()


def test_small_filter_is_searched_exactly(hnsw: HnswIndex) -> None:
    """A tight filter would starve the graph search; it is scanned instead."""
    allowed_ids = IDS[::40]  # 10 ids
    allowed = IdFilter.from_ids(allowed_ids)
    hnsw.remove(allowed_ids[:2])
    queries = vectors(5, seed=5)
    _, ids = hnsw.search(queries, 20, allowed=allowed)
    survivors = allowed_ids[2:]
    keep = np.isin(IDS, survivors)
    expected = exact_top(queries, len(survivors), IDS[keep], BASE[keep])
    if not hnsw.spec.sq8:  # 8-bit scores may swap near-ties
        np.testing.assert_array_equal(ids, expected)
    assert all(set(row) == set(survivors) for row in ids.tolist())


def test_wide_filter_uses_the_graph(hnsw: HnswIndex, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index_module, "SCAN_PER_EF", 0)
    allowed_ids = IDS[::2]
    hnsw.remove(allowed_ids[:3])
    _, ids = hnsw.search(vectors(10, seed=6), 10, allowed=IdFilter.from_ids(allowed_ids))
    assert ids.shape == (10, 10)
    assert np.isin(ids, allowed_ids[3:]).all()


def test_live_vectors_and_rebuild_drop_tombstones(hnsw: HnswIndex) -> None:
    hnsw.remove(IDS[:50])
    ids, vecs = live_vectors(hnsw)
    assert sorted(ids.tolist()) == sorted(IDS[50:].tolist())
    rebuilt = build_index(IndexSpec(), "test", DIM, ids, vecs)
    assert isinstance(rebuilt, FlatIndex)
    assert len(rebuilt) == N - 50
    rebuilt_hnsw = build_index(hnsw.spec, "test", DIM, ids, vecs)
    assert isinstance(rebuilt_hnsw, HnswIndex)
    assert rebuilt_hnsw.tombstones == 0


def test_kind_mismatch_is_refused(hnsw: HnswIndex, tmp_path: Path) -> None:
    hnsw.save(tmp_path / "v")
    with pytest.raises(ValueError, match="unsupported index kind"):
        FlatIndex.load(tmp_path / "v")
    assert isinstance(HnswIndex.load(tmp_path / "v"), HnswIndex)


def test_empty_hnsw_index() -> None:
    empty = HnswIndex("test", DIM)
    scores, ids = empty.search(vectors(2), 5)
    assert scores.shape == ids.shape == (2, 0)
    assert empty.remove(IDS[:3]) == 0
    assert not empty.contains(IDS[:3]).any()


def test_filter_plan_scans_small_filters_and_widens_the_graph_for_large_ones() -> None:
    stored = 193_151  # the 200k benchmark corpus, with efSearch 128
    assert filtered_plan(2_204, stored, 128, 10) == ("scan", 0)  # purple
    assert filtered_plan(10_606, stored, 128, 10) == ("scan", 0)  # red: scan 3.5 ms < graph
    path, ef = filtered_plan(45_093, stored, 128, 10)  # orange
    assert path == "graph"
    assert 500 < ef < 600
    assert filtered_plan(118_333, stored, 128, 10)[0] == "graph"  # grey
    assert filtered_plan(stored, stored, 128, 10) == ("graph", 128)  # allows all: as set
