from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from imgsearch.colour_index import TOP_IMAGES, ColourIndex
from imgsearch.index import FlatIndex
from imgsearch.metadata import MetadataStore, NewImage


def new(sha: str, colours: dict[str, float]) -> NewImage:
    return NewImage(sha256=sha, filename=f"{sha}.jpg", width=10, height=10, colours=colours)


@pytest.fixture
def store(tmp_path: Path) -> MetadataStore:
    return MetadataStore(tmp_path / "m.sqlite")


def search_ids(store: MetadataStore, index: ColourIndex, colour: str) -> set[int]:
    """Ids a filtered vector search can return."""
    n = store.count()
    flat = FlatIndex("test", 4)
    flat.add(np.array(store.all_ids()), np.ones((n, 4), dtype=np.float32))
    ids = flat.search(np.ones((1, 4), dtype=np.float32), n, allowed=index.allowed(colour))[1]
    return {int(i) for i in ids[0]}


def test_threshold_and_order(store: MetadataStore) -> None:
    a, b, c, d, e = store.add_many(
        [
            new("a", {"red": 0.2, "blue": 0.8}),
            new("b", {"red": 0.9}),
            new("c", {"red": 0.1499}),
            new("d", {"red": 0.15}),
            new("e", {"red": 0.2}),
        ]
    )
    index = ColourIndex.build(store)
    assert index.best("red", 10) == [b, a, e, d]  # ties by id
    assert index.best("red", 1) == [b]
    assert index.best("purple", 10) == []
    assert search_ids(store, index, "red") == {a, b, d, e}
    assert search_ids(store, index, "blue") == {a}
    assert search_ids(store, index, "purple") == set()
    assert c not in search_ids(store, index, "red")


def test_filter_matches_the_metadata(store: MetadataStore) -> None:
    rng = np.random.default_rng(0)
    shares = rng.random(300).round(4)
    ids = store.add_many(new(str(i), {"green": float(s)}) for i, s in enumerate(shares))
    index = ColourIndex.build(store)
    expected = {i for i, s in zip(ids, shares, strict=True) if s >= 0.15}
    assert search_ids(store, index, "green") == expected
    ranked = sorted(expected, key=lambda i: (-shares[i - 1], i))
    assert index.best("green", 1000) == ranked[:TOP_IMAGES]


def test_saved_index_is_used_until_out_of_date(
    store: MetadataStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (a,) = store.add_many([new("a", {"red": 1.0})])
    path = tmp_path / "colours.npz"
    ColourIndex.build(store).save(path)
    with monkeypatch.context() as m:
        m.delattr(MetadataStore, "iter_colours")  # reading every row would now fail
        assert ColourIndex.load_or_build(path, store).best("red", 5) == [a]
    (b,) = store.add_many([new("b", {"red": 0.5})])
    assert ColourIndex.load_or_build(path, store).best("red", 5) == [a, b]
    assert ColourIndex.load_or_build(tmp_path / "missing.npz", store).best("red", 5) == [a, b]


def test_empty_store(store: MetadataStore) -> None:
    assert ColourIndex.build(store).best("red", 5) == []
