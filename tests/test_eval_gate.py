"""CI's quality gate: retrieval on the committed COCO fixture must not regress."""

from __future__ import annotations

import json

import numpy as np
import pytest

from imgsearch.eval import gate
from imgsearch.index import FlatIndex


@pytest.fixture(scope="module")
def result() -> dict[str, float]:
    return gate.evaluate()


def baseline() -> dict[str, float]:
    return json.loads(gate.FIXTURE.with_suffix(".json").read_text(encoding="utf-8"))


def test_recall_stays_within_a_point_of_the_baseline(result: dict[str, float]) -> None:
    floor = baseline()["text_to_image_R@10"] - gate.MAX_RECALL_DROP
    assert result["text_to_image_R@10"] >= floor


def test_the_served_index_finds_the_exact_top_ten(result: dict[str, float]) -> None:
    assert result["ann_recall@10"] >= gate.MIN_ANN_RECALL


def test_the_gate_would_catch_a_scoring_bug(monkeypatch: pytest.MonkeyPatch) -> None:
    """If search returned the worst matches first (a sign flip), Recall@10 would collapse."""
    original = FlatIndex._search  # pyright: ignore[reportPrivateUsage]

    def flipped(self: FlatIndex, queries: np.ndarray, k: int, allowed: object) -> object:
        return original(self, -queries, k, allowed)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(FlatIndex, "_search", flipped)
    broken = gate.evaluate()
    assert broken["text_to_image_R@10"] < baseline()["text_to_image_R@10"] - gate.MAX_RECALL_DROP


def test_the_report_marks_a_failure() -> None:
    base = baseline()
    good = {
        key: base[key]
        for key in (
            "images",
            "text_to_image_R@1",
            "text_to_image_R@5",
            "text_to_image_R@10",
            "ann_recall@10",
        )
    }
    passed, table = gate.report(good, base)
    assert passed
    assert "FAIL" not in table
    passed, table = gate.report({**good, "ann_recall@10": 0.9}, base)
    assert not passed
    assert "**FAIL**" in table
