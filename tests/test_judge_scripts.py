"""The relevance-judging scripts: request shape per model, scoring and agreement reports."""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


judge = _load("judge")
query_eval = _load("query_eval")


def test_rubric_is_the_text_below_the_rule() -> None:
    text = judge.rubric()
    assert text.startswith("You are judging an image search engine")
    assert "Version:" not in text  # the header for people is not sent to the judge


@pytest.mark.parametrize("model", list(judge.PRICES))
def test_request_shape(model: str, tmp_path: Path) -> None:
    photo = tmp_path / "p.webp"
    photo.write_bytes(b"RIFF....WEBP")
    params = judge.request_params(model, "a dog on a beach", photo)
    system = params["system"][0]
    assert system["cache_control"] == {"type": "ephemeral"}  # the rubric is cached
    image, text = params["messages"][0]["content"]
    assert image["source"]["media_type"] == "image/webp"
    assert text["text"] == "Query: a dog on a beach"
    fmt = params["output_config"]["format"]
    assert fmt["schema"]["required"] == ["grade", "reason"]
    assert params["output_config"]["effort"] == "low"
    # Thinking off where the model allows: disabled on Haiku, between_tools on Sonnet 5.5;
    # Opus 5.5 cannot turn it off, so it is left at the default.
    expected = {
        "claude-haiku-5-5": {"type": "disabled"},
        "claude-sonnet-5-5": {"type": "between_tools"},
        "claude-opus-5-5": None,
    }[model]
    assert params.get("thinking") == expected


def test_scores_by_hand() -> None:
    grades = dict.fromkeys(range(5), 2) | dict.fromkeys(range(5, 10), 1) | {10: 0}
    ranked = list(range(10, -1, -1))  # 10 (a 0) first, then the 1s, then the 2s
    s = query_eval.scores(ranked, grades)
    assert s["p10_strict"] == pytest.approx(0.4)  # ids 1-4 (2s) are in the top 10; id 0 is 11th
    assert s["p10_lenient"] == pytest.approx(0.9)
    assert s["success1"] == 0.0
    best = query_eval.scores(sorted(grades, key=lambda i: -grades[i]), grades)
    assert best["ndcg10"] == pytest.approx(1.0)
    assert best["success1"] == 1.0
    assert 0 < s["ndcg10"] < best["ndcg10"]


def test_agreement_report() -> None:
    human = [2, 2, 2, 1, 1, 0]
    model = [2, 2, 1, 1, 2, 0]
    report = judge.agreement(human, model, random.Random(0))
    assert report["pairs"] == 6
    assert report["exact"] == pytest.approx(4 / 6, abs=1e-3)
    # rows: what the person gave (0, 1, 2); columns: what the judge gave
    assert report["confusion_human_rows"] == [[1, 0, 0], [0, 1, 1], [0, 1, 2]]
    assert report["mean_grade_diff"] == 0.0
    low, high = report["kappa_weighted_95ci"]
    assert low <= report["kappa_weighted"] <= high
