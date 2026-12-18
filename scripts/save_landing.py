"""Save one example search for the web app's landing page (web/src/landing/).

The landing page shows these photos before anyone searches. They ship with the app, so they
appear at once even when the search service is cold. Each keeps its author, licence and
source link. Alt texts are written by hand, so a photo without one stops the script.

    uv run python scripts/save_landing.py    # search the live site and rewrite the files
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SITE = "https://imagesearch.manrajsandhu.dev"
QUERY = "an old lighthouse on a rocky coast"
PHOTOS = 12
OUT = Path(__file__).resolve().parent.parent / "web" / "src" / "landing"

ALT = {
    50049: "White lighthouse and its keeper's house on a rocky headland",
    382862: "Red and white lighthouse on a bare rock hill under a deep blue sky",
    114332: "White lighthouse tower above dark rocks beside the sea",
    654171: "Sepia photo of a small square tower on a rocky shore",
    901469: "Tall stone lighthouse beside a house on pale rocks",
    428151: "Red and white striped lighthouse on lichen-covered rock",
    875374: "White lighthouse and its square building against a cloudy sky",
    719156: "Lighthouse at dusk behind boulders and still water",
    75127: "Small red-roofed lighthouse on a rocky lake shore",
    976931: "Distant lighthouse seen across a rocky shoreline",
    428535: "Lighthouse in the distance beyond large brown rocks",
    715486: "White lighthouse on a rocky headland above a blue sea",
}


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"user-agent": "Mozilla/5.0 imgsearch-landing"})  # noqa: S310 (https only)
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        return response.read()


def main() -> None:
    query = urllib.parse.urlencode({"q": QUERY, "k": PHOTOS})
    hits: list[dict[str, Any]] = json.loads(_get(f"{SITE}/api/v1/search/text?{query}"))["results"]
    missing = [h["id"] for h in hits if h["id"] not in ALT]
    if missing:
        raise SystemExit(f"write alt text in ALT for photos {missing}")
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.webp"):
        old.unlink()
    for hit in hits:
        (OUT / f"{hit['id']}.webp").write_bytes(_get(hit["thumbnail_url"]))
    photos = [
        {"id": h["id"], "alt": ALT[h["id"]]}
        | {k: h[k] for k in ("author", "licence", "source_url")}
        for h in hits
    ]
    text = json.dumps({"query": QUERY, "photos": photos}, indent=2, ensure_ascii=False) + "\n"
    (OUT / "photos.json").write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(f"saved {len(photos)} photos to {OUT}\n")


if __name__ == "__main__":
    main()
