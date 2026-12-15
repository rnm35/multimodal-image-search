"""Kappa and graded nDCG on cases worked out by hand."""

from __future__ import annotations

import math

import pytest

from imgsearch.eval.agreement import cohen_kappa
from imgsearch.eval.metrics import graded_ndcg_at_k


def test_kappa_perfect_and_chance() -> None:
    assert cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == pytest.approx(1.0)
    # Rater a: 0,0,1,1; rater b: 0,1,0,1. Observed agreement 0.5, chance 0.5: kappa 0.
    assert cohen_kappa([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(0.0)


def test_kappa_by_hand() -> None:
    # 10 items: a = 2 x8, 1 x2; b agrees on 8 of the 2s, calls one of a's 1s a 2.
    a = [2] * 8 + [1, 1]
    b = [2] * 8 + [2, 1]
    # observed agreement 0.9; chance = 0.8*0.9 + 0.2*0.1 = 0.74; kappa = 0.16/0.26
    assert cohen_kappa(a, b) == pytest.approx(0.16 / 0.26)


def test_weighted_kappa_penalises_far_disagreements_more() -> None:
    truth = [0, 1, 2, 0, 1, 2]
    near = [1, 1, 2, 0, 1, 2]  # one 0 called 1
    far = [2, 1, 2, 0, 1, 2]  # one 0 called 2
    assert cohen_kappa(truth, near) == pytest.approx(cohen_kappa(truth, far))
    assert cohen_kappa(truth, near, weighted=True) > cohen_kappa(truth, far, weighted=True)


def test_kappa_single_grade_throughout_and_bad_input() -> None:
    assert cohen_kappa([2, 2], [2, 2]) == 1.0
    with pytest.raises(ValueError, match="length"):
        cohen_kappa([1], [1, 2])
    with pytest.raises(ValueError, match="no items"):
        cohen_kappa([], [])


def test_graded_ndcg() -> None:
    grades = {1: 2, 2: 1, 3: 0}
    assert graded_ndcg_at_k([1, 2, 3], grades, 3) == pytest.approx(1.0)
    # ranked 2, 1: dcg = 1/1 + 2/log2(3); ideal = 2/1 + 1/log2(3)
    expected = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert graded_ndcg_at_k([2, 1, 3], grades, 2) == pytest.approx(expected)
    assert graded_ndcg_at_k([9, 1], grades, 2) == pytest.approx(
        (2 / math.log2(3)) / (2 + 1 / math.log2(3))
    )  # an ungraded item counts as 0
    assert math.isnan(graded_ndcg_at_k([3], {3: 0}, 1))
