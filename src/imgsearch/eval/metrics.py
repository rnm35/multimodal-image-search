"""Retrieval metrics.

Average precision follows the reference evaluation code of INRIA Holidays
(`holidays_map.py`) and Revisited Oxford/Paris (`revisitop/compute.py`): precision is
interpolated linearly between consecutive positives (trapezoidal rule), and "junk" images
are removed from the ranking before positions are counted. Using the same definition as
the reference code is what makes the numbers comparable with published results.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Literal

Protocol = Literal["easy", "medium", "hard"]


def positive_positions(
    ranked: Iterable[int], positives: Collection[int], junk: Collection[int] = ()
) -> list[int]:
    """0-based positions of the positives in `ranked`, after removing junk items."""
    out: list[int] = []
    position = 0
    for item in ranked:
        if item in junk:
            continue
        if item in positives:
            out.append(position)
        position += 1
    return out


def average_precision(
    ranked: Iterable[int], positives: Collection[int], junk: Collection[int] = ()
) -> float:
    """AP of one ranking. Positives that never appear in `ranked` count as misses.
    Returns NaN when there are no positives (such queries are left out of the mean)."""
    if not positives:
        return math.nan
    step = 1.0 / len(positives)
    ap = 0.0
    for hits_before, position in enumerate(positive_positions(ranked, positives, junk)):
        precision_before = 1.0 if position == 0 else hits_before / position
        precision_at = (hits_before + 1) / (position + 1)
        ap += (precision_before + precision_at) * step / 2.0
    return ap


def mean_ignoring_nan(values: Iterable[float]) -> float:
    kept = [v for v in values if not math.isnan(v)]
    return sum(kept) / len(kept) if kept else math.nan


def mean_average_precision(
    rankings: Sequence[Sequence[int]],
    positives: Sequence[Collection[int]],
    junk: Sequence[Collection[int]] | None = None,
) -> float:
    if len(rankings) != len(positives) or (junk is not None and len(junk) != len(rankings)):
        raise ValueError("rankings, positives and junk must have one entry per query")
    return mean_ignoring_nan(
        average_precision(r, p, junk[i] if junk is not None else ())
        for i, (r, p) in enumerate(zip(rankings, positives, strict=True))
    )


def revisitop_precision_at_k(
    ranked: Iterable[int], positives: Collection[int], junk: Collection[int], k: int
) -> float:
    """mP@k exactly as revisitop computes it: when a query has fewer than k positives and
    all of them are ranked above k, it still scores 1 (k shrinks to the last hit)."""
    positions = [p + 1 for p in positive_positions(ranked, positives, junk)]
    if not positions:
        return 0.0 if positives else math.nan
    kq = min(max(positions), k)
    return sum(1 for p in positions if p <= kq) / kq


def revisitop_split(
    easy: Collection[int], hard: Collection[int], junk: Collection[int], protocol: Protocol
) -> tuple[set[int], set[int]]:
    """(positives, junk) for a Revisited Oxford/Paris protocol."""
    if protocol == "easy":
        return set(easy), set(junk) | set(hard)
    if protocol == "medium":
        return set(easy) | set(hard), set(junk)
    if protocol == "hard":
        return set(hard), set(junk) | set(easy)
    raise ValueError(f"unknown protocol {protocol!r}")


def recall_at_k(ranked: Sequence[int], relevant: Collection[int], k: int) -> float:
    """1.0 if any relevant item is in the top k (the standard cross-modal Recall@K)."""
    return 1.0 if any(item in relevant for item in ranked[:k]) else 0.0


def precision_at_k(ranked: Sequence[int], relevant: Collection[int], k: int) -> float:
    return sum(1 for item in ranked[:k] if item in relevant) / k


def ndcg_at_k(ranked: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Binary-relevance nDCG@k."""
    dcg = sum(1.0 / math.log2(i + 2) for i, item in enumerate(ranked[:k]) if item in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else math.nan


def graded_ndcg_at_k(ranked: Sequence[int], grades: Mapping[int, int], k: int) -> float:
    """nDCG@k with graded relevance, the grade as gain (linear, not 2^grade - 1). Items
    without a grade count as 0; the ideal ranking is the k best grades given."""
    dcg = sum(grades.get(item, 0) / math.log2(i + 2) for i, item in enumerate(ranked[:k]))
    best = sorted(grades.values(), reverse=True)[:k]
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(best))
    return dcg / ideal if ideal else math.nan
