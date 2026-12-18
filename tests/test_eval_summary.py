"""The web app's Evaluation page data must match the committed results files."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any, cast

ROOT = Path(__file__).resolve().parent.parent


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "eval_summary", ROOT / "scripts" / "eval_summary.py"
    )
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_summary_matches_the_results_files() -> None:
    script = _script()
    committed = (ROOT / "web" / "src" / "eval-summary.json").read_text(encoding="utf-8")
    assert committed == script.render(), "run: uv run python scripts/eval_summary.py"


def test_every_number_names_a_file_that_exists() -> None:
    summary = json.loads(_script().render())
    sources: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in cast(dict[str, Any], node).items():
                if key.endswith("source") and isinstance(value, str):
                    sources.append(value)
                walk(value)
        elif isinstance(node, list):
            for value in cast(list[Any], node):
                walk(value)

    walk(summary)
    assert len(sources) > 20
    missing = [s for s in sources if not (ROOT / s).is_file()]
    assert not missing


def test_headline_numbers() -> None:
    summary = json.loads(_script().render())
    rows = {r["encoder"]: r for r in summary["models"]["rows"]}
    assert rows["resnet50-msc"]["holidays_map"]["value"] == 77.02
    assert rows["siglip2-vit-b-16-vocab8"]["coco_t2i_r10"]["value"] == 84.6
    assert summary["queries"]["rows"][0]["all"]["ndcg10"] == 0.908
    assert summary["ann"]["served"]["recall"] == 0.972
