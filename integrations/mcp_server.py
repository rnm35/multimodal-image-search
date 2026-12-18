"""An MCP server over the image search API, so AI clients (Claude Desktop, Claude Code, any
MCP client) can search the collection as a tool.

Every tool is read-only and goes through the public HTTP API, so the server holds no data,
no model and no Anthropic key: it is a thin, safe adapter. Tools come in two scopes:

- `search`: search_photos and get_photo. Free to run.
- `ask`: ask_collection, which makes the API call Claude (within the site's daily spend
  cap), so it is granted separately.

Over stdio (a local client starting the server) the scopes are fixed when it starts. Over
HTTP each request needs a bearer token, and a token may call only the tools in its scopes.
Tokens are kept as SHA-256 hashes in a JSON file, never in plain text:

    uv run python -m integrations.mcp_server new-token --scopes search   # a token, its entry
    uv run python -m integrations.mcp_server stdio --scopes search,ask
    uv run python -m integrations.mcp_server http --tokens tokens.json --port 8765

Claude Desktop / Claude Code config (stdio):

    {"command": "uv", "args": ["run", "python", "-m", "integrations.mcp_server", "stdio"],
     "cwd": "<repo>"}
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import secrets
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations
from pydantic import AnyHttpUrl

from integrations.client import HttpGetter, SearchClient

DEFAULT_API = "https://imagesearch.manrajsandhu.dev"
SCOPES = ("search", "ask")
MAX_K = 50

READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)

INSTRUCTIONS = """\
Search about a million Open Images photos (Creative Commons, each credited to its author).
search_photos takes a plain visual description ("a red bus in the rain"), not a question;
get_photo gives one photo's labels, categories and credit. If ask_collection is available, it
answers a question about what the photos show, citing the photo ids each claim comes from.
Show thumbnails with their author and licence when you present photos."""


# Failures the client should read are ToolErrors: the SDK passes their message on as an
# error result. Anything else is treated as a crash and its text stays on the server.


class ScopeError(ToolError):
    """The caller's token does not grant the scope a tool needs."""


class ApiError(ToolError):
    """The search API answered with an error."""


class Api:
    """The few API calls the tools need. `client` may be a test client."""

    def __init__(
        self, base_url: str, client: HttpGetter | None = None, timeout: float = 60.0
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.client: HttpGetter = client or httpx.Client(timeout=timeout)
        self.search = SearchClient(self.base_url, self.client)

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        response = self.client.get(urljoin(self.base_url, path), params=params or {})
        if response.status_code != 200:
            try:
                error = response.json()["error"]
                detail = f"{error['code']}: {error['message']}"
            except (ValueError, KeyError, TypeError):
                detail = response.text[:200]
            raise ApiError(f"{path} failed ({response.status_code}) {detail}")
        return response.json()

    def absolute(self, url: str) -> str:
        return urljoin(self.base_url, url)


def photo(hit: dict[str, Any], api: Api) -> dict[str, Any]:
    """What a client needs to describe, show and credit one photo."""
    out: dict[str, Any] = {
        "id": hit["id"],
        "labels": list(dict.fromkeys(hit.get("labels") or []))[:10],
        "categories": hit.get("categories") or [],
        "thumbnail_url": api.absolute(hit["thumbnail_url"]),
        "author": hit.get("author"),
        "licence": hit.get("licence"),
        "source_url": hit.get("source_url"),
    }
    if "score" in hit:
        out["score"] = round(float(hit["score"]), 4)
    if hit.get("caption"):
        out["caption"] = hit["caption"]
    return out


def require(scope: str) -> None:
    """Over HTTP, refuse a call whose token lacks `scope`. Over stdio there is no token, and
    a tool outside the server's scopes was never registered."""
    token = get_access_token()
    if token is not None and scope not in token.scopes:
        raise ScopeError(f"this token does not grant the '{scope}' scope")


def build_server(
    api: Api,
    scopes: Iterable[str] = ("search",),
    *,
    token_verifier: StaticTokenVerifier | None = None,
    public_url: str | None = None,
) -> MCPServer:
    """An MCP server with the tools of `scopes`. With a token verifier (HTTP), each call is
    also checked against its token's scopes."""
    granted = set(scopes)
    unknown = granted - set(SCOPES)
    if unknown:
        raise ValueError(f"unknown scopes: {sorted(unknown)}; choose from {SCOPES}")
    auth = None
    if token_verifier is not None:
        url = public_url or "http://127.0.0.1:8765"
        # Static tokens: no OAuth server issues them, so this server names itself as issuer
        # and checks the tokens itself (validate_token_resource False: the verifier owns it).
        auth = AuthSettings(
            issuer_url=AnyHttpUrl(url),
            resource_server_url=AnyHttpUrl(url),
            validate_token_resource=False,
        )
    server = MCPServer(
        name="image-search",
        title="Image search",
        instructions=INSTRUCTIONS,
        token_verifier=token_verifier,
        auth=auth,
    )

    if "search" in granted:

        @server.tool(annotations=READ_ONLY)
        def search_photos(
            query: str,
            k: int = 10,
            colour: str | None = None,
            category: str | None = None,
        ) -> list[dict[str, Any]]:
            """Find photos matching a plain visual description, best first. `colour` (e.g.
            "red") and `category` (e.g. "animal", "food") narrow the results; k is 1-50."""
            require("search")
            query = query.strip()
            if not query:
                raise ToolError("query must not be empty")
            k = max(1, min(MAX_K, k))
            params: dict[str, Any] = {"q": query, "k": k}
            if colour:
                params["colour"] = colour
            if category:
                params["category"] = category
            body = api.get("api/v1/search/text", params)
            return [photo(hit, api) for hit in body["results"]]

        @server.tool(annotations=READ_ONLY)
        def get_photo(image_id: int) -> dict[str, Any]:
            """One photo's labels, categories, thumbnail and credit, by its id."""
            require("search")
            return photo(api.get(f"api/v1/images/{int(image_id)}"), api)

    if "ask" in granted:

        @server.tool(annotations=READ_ONLY)
        def ask_collection(question: str) -> dict[str, Any]:
            """Answer a question about what the photos show (e.g. "what do people ride in the
            snow?"). The answer is read only from photos a search for the question finds, each
            claim cites the photo ids it comes from, and `answerable` is false when the photos
            do not answer it. Calls Claude, within the site's daily spend cap."""
            require("ask")
            question = question.strip()
            if not question:
                raise ToolError("question must not be empty")
            body = api.get("api/v1/ask", {"q": question})
            return {
                "answer": body["answer"],
                "answerable": body["answerable"],
                "claims": [
                    {"text": c["text"], "photo_ids": c["image_ids"]} for c in body["claims"]
                ],
                "photos": [photo(hit, api) for hit in body["results"]],
                "answered_by": body["info"]["model"] if body["info"]["source"] == "llm" else None,
            }

    return server


# --- Tokens -------------------------------------------------------------------------------


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TokenEntry:
    client: str
    scopes: tuple[str, ...]
    sha256: str


class StaticTokenVerifier:
    """Bearer tokens checked against SHA-256 hashes, each with a client name and scopes."""

    def __init__(self, entries: Iterable[dict[str, Any]]) -> None:
        self.entries = [
            TokenEntry(
                client=str(e["client"]),
                scopes=tuple(s for s in e["scopes"] if s in SCOPES),
                sha256=str(e["sha256"]),
            )
            for e in entries
        ]

    @classmethod
    def from_file(cls, path: Path) -> StaticTokenVerifier:
        return cls(json.loads(path.read_text(encoding="utf-8"))["tokens"])

    def scopes(self) -> set[str]:
        return {s for e in self.entries for s in e.scopes}

    async def verify_token(self, token: str) -> AccessToken | None:
        digest = hash_token(token)
        for entry in self.entries:
            if hmac.compare_digest(digest, entry.sha256):
                return AccessToken(token=token, client_id=entry.client, scopes=list(entry.scopes))
        return None


def new_token(client: str, scopes: list[str]) -> tuple[str, dict[str, Any]]:
    token = secrets.token_urlsafe(32)
    return token, {"client": client, "scopes": scopes, "sha256": hash_token(token)}


# --- Command line -------------------------------------------------------------------------


def _scopes(text: str) -> list[str]:
    return [s.strip() for s in text.split(",") if s.strip()]


def transport_security(public_url: str, host: str, port: int) -> TransportSecuritySettings:
    """Requests must name this server's own host (DNS rebinding protection): the address
    it listens on, and the public URL's host when it sits behind a proxy."""
    public = urlsplit(public_url).netloc
    return TransportSecuritySettings(allowed_hosts=sorted({f"{host}:{port}", public}))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MCP server over the image search API")
    sub = parser.add_subparsers(dest="command", required=True)
    stdio = sub.add_parser("stdio", help="serve one local client over stdin/stdout")
    stdio.add_argument("--api", default=DEFAULT_API)
    stdio.add_argument("--scopes", type=_scopes, default=["search"])
    http = sub.add_parser("http", help="serve over HTTP; every request needs a bearer token")
    http.add_argument("--api", default=DEFAULT_API)
    http.add_argument("--tokens", type=Path, required=True, help="JSON file of hashed tokens")
    http.add_argument("--host", default="127.0.0.1")
    http.add_argument("--port", type=int, default=8765)
    http.add_argument("--public-url", default=None)
    token = sub.add_parser("new-token", help="print a new token and the entry to store for it")
    token.add_argument("--client", default="client")
    token.add_argument("--scopes", type=_scopes, default=["search"])
    args = parser.parse_args(argv)

    if args.command == "new-token":
        value, entry = new_token(args.client, args.scopes)
        sys.stderr.write("Token (give to the client; it is not stored):\n")
        sys.stdout.write(value + "\n")
        sys.stderr.write('Entry for the tokens file\'s "tokens" list:\n')
        sys.stdout.write(json.dumps(entry) + "\n")
        return 0
    if args.command == "stdio":
        build_server(Api(args.api), args.scopes).run("stdio")
        return 0
    verifier = StaticTokenVerifier.from_file(args.tokens)
    public = args.public_url or f"http://{args.host}:{args.port}"
    server = build_server(
        Api(args.api), verifier.scopes(), token_verifier=verifier, public_url=public
    )
    server.run(
        "streamable-http",
        host=args.host,
        port=args.port,
        transport_security=transport_security(public, args.host, args.port),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
