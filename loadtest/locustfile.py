"""Load test for the search API: text searches, image uploads, and a mix.

    uv run locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 \
        --headless -u 8 -r 8 -t 60s --csv out/text TextUser

Users wait nothing between requests (closed loop), so throughput is what the server gives at
that many requests in flight. Queries are drawn from a fixed list and image uploads from the
corpus's own thumbnails (IMGSEARCH_LOADTEST_THUMBS, default data/train1m/thumbs), with a
fixed seed per user. Responses must be 200 with results, or they count as failures.
scripts/load_test.py runs the levels and collects the numbers.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

from locust import HttpUser, constant, tag, task  # pyright: ignore[reportUnknownVariableType]

NOUNS = [
    "dog", "cat", "beach", "mountain", "city street", "night sky", "red car", "train",
    "bridge", "forest", "flower", "child", "old man", "boat", "snow", "market", "bird",
    "horse", "bowl of soup", "party", "river", "lighthouse", "bicycle", "church",
]  # fmt: skip
SCENES = ["at dusk", "in the rain", "close up", "from above", "in summer", "at night", ""]
THUMBS = Path(os.environ.get("IMGSEARCH_LOADTEST_THUMBS", "data/train1m/thumbs"))
N_THUMBS = 990_432
K = 24


def query(rng: random.Random) -> str:
    return f"a {rng.choice(NOUNS)} and a {rng.choice(NOUNS)} {rng.choice(SCENES)}".strip()


def thumbnail(rng: random.Random) -> bytes:
    while True:
        path = THUMBS / f"{rng.randint(1, N_THUMBS)}.webp"
        if path.exists():
            return path.read_bytes()


def check(response: Any) -> None:
    if response.status_code != 200:
        response.failure(f"HTTP {response.status_code}")
    elif not response.json().get("results"):
        response.failure("no results")


class _Searcher(HttpUser):
    abstract = True
    wait_time = constant(0)

    def on_start(self) -> None:
        self.rng = random.Random(id(self))  # noqa: S311 - test traffic, not secrets

    def text(self) -> None:
        with self.client.get(
            "/api/v1/search/text",
            params={"q": query(self.rng), "k": K},
            name="text",
            catch_response=True,
        ) as response:
            check(response)

    def image(self) -> None:
        files = {"image": ("q.webp", thumbnail(self.rng), "image/webp")}
        with self.client.post(
            "/api/v1/search/image",
            data={"k": str(K)},
            files=files,
            name="image",
            catch_response=True,
        ) as response:
            check(response)


class TextUser(_Searcher):
    @tag("text")
    @task
    def search(self) -> None:
        self.text()


class ImageUser(_Searcher):
    @tag("image")
    @task
    def search(self) -> None:
        self.image()


class MixedUser(_Searcher):
    """Four text searches to one image upload."""

    @task(4)
    def text_search(self) -> None:
        self.text()

    @task(1)
    def image_search(self) -> None:
        self.image()
