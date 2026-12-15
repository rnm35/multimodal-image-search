"""A small client for the text-search endpoint, shared by the framework adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urljoin

import httpx


@dataclass(frozen=True)
class Photo:
    """One search result, with an absolute thumbnail URL."""

    id: int
    score: float
    text: str  # caption, else labels: what a text-only pipeline reads
    thumbnail_url: str
    metadata: dict[str, Any] = field(default_factory=dict[str, Any])


class HttpResponse(Protocol):
    @property
    def status_code(self) -> int: ...
    @property
    def text(self) -> str: ...
    def json(self) -> Any: ...


class HttpGetter(Protocol):
    """What the client needs from an HTTP client: an httpx.Client, or another client with
    the same `get` (Starlette's test client is built on httpx2, not httpx)."""

    def get(self, url: str, *, params: dict[str, Any]) -> HttpResponse: ...


class SearchError(RuntimeError):
    """The API answered with an error (its code and message are in the text)."""


class SearchClient:
    """GET /api/v1/search/text. Pass `client` to reuse a connection pool, or a test client."""

    def __init__(
        self, base_url: str, client: HttpGetter | None = None, timeout: float = 30.0
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.client: HttpGetter = client or httpx.Client(timeout=timeout)

    def search(
        self,
        query: str,
        k: int = 10,
        colour: str | None = None,
        category: str | None = None,
        hybrid: bool = False,
        understand: bool = False,
    ) -> list[Photo]:
        params: dict[str, Any] = {"q": query, "k": k}
        if colour:
            params["colour"] = colour
        if category:
            params["category"] = category
        if hybrid:
            params["hybrid"] = "true"
        if understand:
            params["understand"] = "true"
        response = self.client.get(urljoin(self.base_url, "api/v1/search/text"), params=params)
        if response.status_code != 200:
            try:
                error = response.json()["error"]
                detail = f"{error['code']}: {error['message']}"
            except (ValueError, KeyError, TypeError):
                detail = response.text[:200]
            raise SearchError(f"search failed ({response.status_code}) {detail}")
        return [self._photo(hit) for hit in response.json()["results"]]

    def _photo(self, hit: dict[str, Any]) -> Photo:
        labels: list[str] = list(dict.fromkeys(hit.get("labels") or []))  # may repeat
        text = hit.get("caption") or ", ".join(labels) or hit["filename"]
        metadata = {
            key: hit.get(key)
            for key in (
                "id",
                "score",
                "filename",
                "width",
                "height",
                "labels",
                "categories",
                "colours",
                "author",
                "licence",
                "source_url",
            )
        }
        thumbnail = urljoin(self.base_url, hit["thumbnail_url"])  # relative on a local API
        metadata["thumbnail_url"] = thumbnail
        return Photo(
            id=hit["id"], score=hit["score"], text=text, thumbnail_url=thumbnail, metadata=metadata
        )
