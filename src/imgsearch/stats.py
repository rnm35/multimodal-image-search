"""Collection statistics for the stats page: what the corpus holds, by category, colour,
licence and shape, and what a bulk build dropped on the way in.

Counting a million rows takes seconds, so the figures are worked out once and saved next
to the corpus (`stats.json`); they are recomputed when the file is missing or was made
for other images.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from .categories import CategoryIndex
from .colour_index import MIN_FRACTION, ColourIndex
from .colours import COLOUR_NAMES
from .corpus import CorpusPaths
from .metadata import MetadataStore

log = logging.getLogger(__name__)


def build_stats(
    paths: CorpusPaths,
    store: MetadataStore,
    colours: ColourIndex,
    categories: CategoryIndex | None,
) -> dict[str, Any]:
    count, max_id = store.extent()
    ingest: dict[str, Any] | None = (
        json.loads(paths.ingest_report.read_text(encoding="utf-8"))
        if paths.ingest_report.is_file()
        else None
    )
    return {
        "images": count,
        "built_for": [count, max_id],
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "colours": {
            "min_fraction": MIN_FRACTION,
            "counts": {c: colours.allowed(c).count for c in COLOUR_NAMES},
        },
        "categories": (
            {"counts": categories.counts(), "source": categories.source}
            if categories is not None
            else None
        ),
        "licences": store.licences(),
        "shapes": store.shapes(),
        "ingest": ingest,
    }


def load_or_build_stats(
    paths: CorpusPaths,
    store: MetadataStore,
    colours: ColourIndex,
    categories: CategoryIndex | None,
) -> dict[str, Any]:
    """The saved stats if they describe these images and categories, else fresh ones
    (not saved: the service may run on a read-only filesystem)."""
    count, max_id = store.extent()
    if paths.stats.is_file():
        saved: dict[str, Any] = json.loads(paths.stats.read_text(encoding="utf-8"))
        saved_categories: dict[str, Any] = saved.get("categories") or {}
        current_source = categories.source if categories is not None else None
        if saved.get("built_for") == [count, max_id] and (
            saved_categories.get("source") == current_source
        ):
            return saved
        log.warning("%s is out of date; run `imgsearch stats build`", paths.stats)
    return build_stats(paths, store, colours, categories)


def save_stats(paths: CorpusPaths, stats: dict[str, Any]) -> None:
    tmp = paths.stats.with_suffix(".tmp")
    tmp.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    tmp.replace(paths.stats)
