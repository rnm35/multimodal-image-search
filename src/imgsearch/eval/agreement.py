"""Agreement between two raters grading the same items: Cohen's kappa.

Used to check an LLM judge against hand grades. Kappa discounts the agreement two raters
would reach by chance given how often each uses each grade, which matters when one grade
dominates (most search results are relevant, so "always 2" already agrees most of the time).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence


def cohen_kappa(a: Sequence[int], b: Sequence[int], weighted: bool = False) -> float:
    """Cohen's kappa of two equal-length gradings. With `weighted`, disagreements cost the
    squared distance between grades (quadratic weights), so 0 against 2 counts four times
    as much as 0 against 1. 1.0 is perfect agreement, 0.0 chance level; NaN-free: if chance
    agreement is already perfect (both raters give one grade throughout), returns 1.0."""
    if len(a) != len(b):
        raise ValueError("gradings differ in length")
    if not a:
        raise ValueError("no items")
    labels = sorted(set(a) | set(b))

    def cost(x: int, y: int) -> float:
        # Any common scale on the costs cancels out of kappa, so no normalising is needed.
        return float((x - y) ** 2) if weighted else float(x != y)

    n = len(a)
    count_a, count_b = Counter(a), Counter(b)
    observed = sum(cost(x, y) for x, y in zip(a, b, strict=True)) / n
    expected = sum(count_a[x] * count_b[y] * cost(x, y) for x in labels for y in labels) / n**2
    return 1.0 - observed / expected if expected else 1.0
