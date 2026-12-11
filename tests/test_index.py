from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from imgsearch.encoders.base import l2_normalise
from imgsearch.index import FlatIndex, IdFilter


def vectors(n: int, dim: int = 16, seed: int = 0) -> np.ndarray:
    return l2_normalise(np.random.default_rng(seed).standard_normal((n, dim)))


@pytest.fixture
def index() -> FlatIndex:
    idx = FlatIndex("test", 16)
    idx.add(np.array([1000, 7, 42, 3, 99], dtype=np.int64), vectors(5))
    return idx


def test_self_query_returns_own_id_with_cosine_one(index: FlatIndex) -> None:
    vecs = vectors(5)
    scores, ids = index.search(vecs, k=3)
    assert ids[:, 0].tolist() == [1000, 7, 42, 3, 99]
    np.testing.assert_allclose(scores[:, 0], 1.0, atol=1e-5)
    assert (scores <= 1.0 + 1e-5).all()
    assert (scores >= -1.0 - 1e-5).all()
    assert (np.diff(scores, axis=1) <= 1e-6).all()  # highest first


def test_matches_brute_force(index: FlatIndex) -> None:
    corpus = vectors(5)
    query = vectors(1, seed=1)
    scores, ids = index.search(query, k=5)
    expected = np.argsort(-(corpus @ query[0]))
    assert ids[0].tolist() == [[1000, 7, 42, 3, 99][i] for i in expected]
    np.testing.assert_allclose(scores[0], np.sort(corpus @ query[0])[::-1], atol=1e-5)


def test_k_larger_than_index_and_empty_index(index: FlatIndex) -> None:
    assert index.search(vectors(1), k=50)[1].shape == (1, 5)
    empty = FlatIndex("test", 16)
    scores, ids = empty.search(vectors(1), k=5)
    assert scores.shape == ids.shape == (1, 0)


def test_rejects_bad_input(index: FlatIndex) -> None:
    with pytest.raises(ValueError, match="shape"):
        index.add(np.array([1], dtype=np.int64), vectors(1, dim=8))
    with pytest.raises(ValueError, match="length"):
        index.add(np.array([1, 2], dtype=np.int64), vectors(1))
    with pytest.raises(ValueError, match="duplicate"):
        index.add(np.array([5, 5], dtype=np.int64), vectors(2))
    with pytest.raises(ValueError, match="already"):
        index.add(np.array([7], dtype=np.int64), vectors(1))
    assert len(index) == 5


def test_filtered_search_is_exact(index: FlatIndex) -> None:
    allowed = IdFilter.from_ids(
        np.array([3, 99, 12345], dtype=np.int64)
    )  # 12345 is not in the index
    _, ids = index.search(vectors(1), k=10, allowed=allowed)
    assert sorted(ids[0].tolist()) == [3, 99]
    _, none = index.search(
        vectors(1), k=10, allowed=IdFilter.from_ids(np.array([], dtype=np.int64))
    )
    assert none.shape == (1, 0)


def test_remove(index: FlatIndex) -> None:
    assert index.remove(np.array([7, 42], dtype=np.int64)) == 2
    assert len(index) == 3
    assert 7 not in index.search(vectors(1), k=10)[1][0]


def test_save_load_round_trip(index: FlatIndex, tmp_path: Path) -> None:
    index.save(tmp_path / "idx")
    assert sorted(p.name for p in (tmp_path / "idx").iterdir()) == ["index.faiss", "index.json"]
    loaded = FlatIndex.load(tmp_path / "idx")
    assert loaded.info() == index.info()
    q = vectors(2, seed=3)
    np.testing.assert_array_equal(loaded.search(q, 5)[1], index.search(q, 5)[1])


def test_load_detects_count_mismatch(index: FlatIndex, tmp_path: Path) -> None:
    index.save(tmp_path / "idx")
    info = tmp_path / "idx" / "index.json"
    info.write_text(info.read_text().replace('"count": 5', '"count": 6'))
    with pytest.raises(ValueError, match="says 6"):
        FlatIndex.load(tmp_path / "idx")
