"""Metric tests on cases worked out by hand."""

from __future__ import annotations

import math

import pytest

from imgsearch.eval.metrics import (
    average_precision,
    mean_average_precision,
    ndcg_at_k,
    positive_positions,
    precision_at_k,
    recall_at_k,
    revisitop_precision_at_k,
    revisitop_split,
)


def test_ap_perfect_and_worst() -> None:
    assert average_precision([1, 2, 9], {1, 2}) == pytest.approx(1.0)
    # Positives at positions 1 and 2 of 3 (0-based):
    #   1st: (0/1 + 1/2) / 2 * 1/2 = 0.125;  2nd: (1/2 + 2/3) / 2 * 1/2 = 0.291667
    assert average_precision([9, 1, 2], {1, 2}) == pytest.approx(0.125 + 0.2916667, abs=1e-6)


def test_ap_trapezoidal_differs_from_plain_ap() -> None:
    # ranked a, x, b with positives {a, b}: positions 0 and 2.
    #   1st: (1 + 1) / 2 * 0.5 = 0.5;  2nd: (1/2 + 2/3) / 2 * 0.5 = 0.291667
    # Plain (non-interpolated) AP would be (1 + 2/3) / 2 = 0.8333.
    assert average_precision([10, 99, 20], {10, 20}) == pytest.approx(0.7916667, abs=1e-6)


def test_ap_missing_positive_counts_as_miss() -> None:
    assert average_precision([1], {1, 2}) == pytest.approx(0.5)


def test_junk_is_removed_before_counting() -> None:
    # Junk 7 sits above the positive: with junk removed the positive is first.
    assert positive_positions([7, 1, 8, 2], {1, 2}, junk={7}) == [0, 2]
    assert average_precision([7, 1], {1}, junk={7}) == pytest.approx(1.0)
    assert average_precision([7, 1], {1}) == pytest.approx(0.25)


def test_holidays_query_is_junk() -> None:
    # Holidays: the query image is in the database and must be ignored, not rewarded.
    ranked = [100, 101, 5, 102]  # query 100, positives 101 and 102
    assert average_precision(ranked, {101, 102}, junk={100}) == pytest.approx(
        0.5 + (1 / 2 + 2 / 3) / 4
    )


def test_map_skips_queries_without_positives() -> None:
    assert math.isnan(average_precision([1, 2], set()))
    assert mean_average_precision([[1, 2], [3, 4]], [{1}, set()]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="one entry per query"):
        mean_average_precision([[1]], [{1}, {2}])


def test_revisitop_protocols() -> None:
    easy, hard, junk = {1, 2}, {3}, {4}
    assert revisitop_split(easy, hard, junk, "easy") == ({1, 2}, {3, 4})
    assert revisitop_split(easy, hard, junk, "medium") == ({1, 2, 3}, {4})
    assert revisitop_split(easy, hard, junk, "hard") == ({3}, {1, 2, 4})


def test_revisitop_precision_at_k() -> None:
    # Positives at 1-based positions 1 and 3: P@1 = 1, P@5 -> k shrinks to 3 -> 2/3.
    ranked = [1, 9, 2, 8, 7]
    assert revisitop_precision_at_k(ranked, {1, 2}, set(), 1) == pytest.approx(1.0)
    assert revisitop_precision_at_k(ranked, {1, 2}, set(), 5) == pytest.approx(2 / 3)
    assert revisitop_precision_at_k(ranked, {1, 2}, {9}, 5) == pytest.approx(1.0)
    assert revisitop_precision_at_k([9, 8], {1}, set(), 5) == 0.0


def test_recall_precision_ndcg() -> None:
    ranked = [5, 3, 8, 1]
    assert recall_at_k(ranked, {8}, 2) == 0.0
    assert recall_at_k(ranked, {8}, 3) == 1.0
    assert precision_at_k(ranked, {3, 1}, 4) == 0.5
    # hits at positions 1 and 3 (0-based): dcg = 1/log2(3) + 1/log2(5); ideal = 1 + 1/log2(3)
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(ranked, {3, 1}, 10) == pytest.approx(expected)
    assert ndcg_at_k([3, 1], {3, 1}, 10) == pytest.approx(1.0)
