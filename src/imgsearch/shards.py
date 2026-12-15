"""One index split across shard services, searched in parallel and merged.

A corpus too big for one server's memory, or too slow to load on a cold start, is split by
id into contiguous ranges. Each shard holds its part of every encoder's index plus a colour
filter for its own ids, and answers one question: the top k of its part for a query vector.
The service that owns the metadata and the encoders (the router) sends each query vector to
every shard at once and keeps the overall top k. Every image is in exactly one shard, so the
overall top k is always among the shards' top k lists: merging loses nothing.

Layout, written by `split_corpus`:

    <data>/shards.json             what the router expects: per shard, encoder -> version, count
    <data>/shards/<n>/indexes/...  shard n's index versions (same layout as a corpus)
    <data>/shards/<n>/colours.npz  colour bitmaps restricted to shard n's ids
    <data>/shards/<n>/categories.npz  category scores restricted to them (if built)

A shard is the API in shard mode with `IMGSEARCH_DATA_DIR=<data>/shards/<n>`.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

import base64
import json
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .categories import CategoryIndex
from .colour_index import ColourIndex
from .colours import COLOUR_NAMES
from .corpus import CorpusPaths
from .encoders.base import Vectors
from .index import IdArray, IdFilter, IndexSpec, Scores, build_index, live_vectors, spec_of

MANIFEST_FILE = "shards.json"
SHARDS_DIR = "shards"
FILTER_TERMS = ("colour", "category")  # what a router may ask a shard to filter by

# A shard request and its reply are plain JSON dicts, so the same shard code serves HTTP
# (local runs, tests) and direct Lambda invocations.
Transport = Callable[[dict[str, Any]], dict[str, Any]]


class ShardError(RuntimeError):
    """A shard failed, timed out, or does not hold what the manifest says."""


def shard_root(data_dir: Path, n: int) -> Path:
    return data_dir / SHARDS_DIR / str(n)


# --- query and reply encoding -------------------------------------------------------------


def pack_vector(vector: Vectors) -> str:
    return base64.b64encode(np.ascontiguousarray(vector, dtype="<f4").tobytes()).decode("ascii")


def unpack_vector(text: str, dim: int) -> Vectors:
    vector = np.frombuffer(base64.b64decode(text, validate=True), dtype="<f4")
    if vector.shape != (dim,):
        raise ValueError(f"expected a vector of {dim} floats, got {vector.size}")
    return vector.astype(np.float32)[None, :]


def merge(parts: Sequence[tuple[Scores, IdArray]], k: int) -> tuple[Scores, IdArray]:
    """The k best (score, id) pairs over all shards' replies to one query, best first."""
    scores = np.concatenate([np.asarray(s, dtype=np.float32).reshape(-1) for s, _ in parts])
    ids = np.concatenate([np.asarray(i, dtype=np.int64).reshape(-1) for _, i in parts])
    keep = ids >= 0
    scores, ids = scores[keep], ids[keep]
    order = np.lexsort((ids, -scores))[:k]  # ties broken by id, so the order is stable
    return scores[order][None, :], ids[order][None, :]


# --- splitting ----------------------------------------------------------------------------


def split_corpus(
    paths: CorpusPaths,
    shards: int,
    spec: IndexSpec | None = None,
    source_versions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Split every encoder's index into `shards` contiguous id ranges of equal size and
    write the shard folders and the manifest. `spec`: how to build each part (default: as
    the source). `source_versions`: which version to split per encoder (default: active)."""
    if shards < 1:
        raise ValueError("need at least one shard")
    colours = ColourIndex.load(paths.colours)
    categories = CategoryIndex.load(paths.categories) if paths.categories.is_file() else None
    encoders = paths.encoders()
    if not encoders:
        raise ShardError(f"no index in {paths.root}")
    manifest: dict[str, Any] = {"shards": [{"indexes": {}} for _ in range(shards)]}
    bounds: list[IdArray] | None = None
    for name in encoders:
        store = paths.index_store(name)
        source = store.load((source_versions or {}).get(name))
        ids, vectors = live_vectors(source)
        order = np.argsort(ids, kind="stable")
        ids, vectors = ids[order], vectors[order]
        parts = np.array_split(np.arange(len(ids)), shards)
        if bounds is None:
            bounds = [ids[p] for p in parts]
        elif any(not np.array_equal(b, ids[p]) for b, p in zip(bounds, parts, strict=True)):
            raise ShardError(f"index {name!r} holds different ids from {encoders[0]!r}")
        for n, part in enumerate(parts):
            index = build_index(spec or spec_of(source), name, source.dim, ids[part], vectors[part])
            version = CorpusPaths(shard_root(paths.root, n)).index_store(name).publish(index)
            manifest["shards"][n]["indexes"][name] = {"version": version, "count": len(index)}
    for n, part_ids in enumerate(bounds or []):
        part_paths = CorpusPaths(shard_root(paths.root, n))
        colours.restricted_to(part_ids).save(part_paths.colours)
        if categories is not None:
            categories.restricted_to(part_ids).save(part_paths.categories)
        manifest["shards"][n]["ids"] = (
            [int(part_ids[0]), int(part_ids[-1])] if len(part_ids) else []
        )
    tmp = paths.root / (MANIFEST_FILE + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(paths.root / MANIFEST_FILE)
    return manifest


def read_manifest(data_dir: Path) -> dict[str, Any]:
    path = data_dir / MANIFEST_FILE
    if not path.is_file():
        raise ShardError(f"{path} is missing; split the corpus first (imgsearch index split)")
    return json.loads(path.read_text(encoding="utf-8"))


# --- the router's view of a sharded index -------------------------------------------------


@dataclass(frozen=True)
class ShardReply:
    scores: Scores
    ids: IdArray
    timings_ms: dict[str, float]


class ShardedIndex:
    """Looks like a `VectorIndex` to the search service, but searches remote shards.

    Filters must be named (a colour), since each shard applies its own copy of the filter;
    the router never sends id lists."""

    def __init__(
        self,
        encoder: str,
        dim: int,
        transports: Sequence[Transport],
        manifest: dict[str, Any],
        pool: ThreadPoolExecutor,
    ) -> None:
        entries = manifest["shards"]
        if len(entries) != len(transports):
            raise ShardError(f"manifest lists {len(entries)} shards but {len(transports)} are set")
        self.encoder = encoder
        self.dim = dim
        self._transports = list(transports)
        self._expected = [e["indexes"][encoder] for e in entries]
        self._pool = pool

    def __len__(self) -> int:
        return sum(int(e["count"]) for e in self._expected)

    @property
    def versions(self) -> list[str]:
        return [str(e["version"]) for e in self._expected]

    def _call(self, n: int, request: dict[str, Any]) -> dict[str, Any]:
        try:
            reply = self._transports[n](request)
        except Exception as exc:
            raise ShardError(f"shard {n} failed: {exc}") from exc
        if "error" in reply:
            raise ShardError(f"shard {n} failed: {reply['error']}")
        return reply

    def search_shards(
        self, queries: Vectors, k: int, terms: Mapping[str, str] | None = None
    ) -> tuple[Scores, IdArray, dict[str, float]]:
        """`terms`: the filter each shard applies ({"colour": "red", "category": "dog"})."""
        queries = np.ascontiguousarray(queries, dtype=np.float32).reshape(-1, self.dim)
        if queries.shape[0] != 1:
            raise ValueError("sharded search takes one query at a time")
        request = {
            "op": "search",
            "encoder": self.encoder,
            "vector": pack_vector(queries[0]),
            "k": int(k),
            **{key: (terms or {}).get(key) for key in FILTER_TERMS},
        }

        def one(n: int) -> ShardReply:
            start = time.perf_counter()
            reply = self._call(n, request)
            timings = {
                f"shard{n}_search": float(reply.get("timings_ms", {}).get("search", 0.0)),
                f"shard{n}_call": round((time.perf_counter() - start) * 1000, 3),
            }
            scores: list[float] = reply["scores"]
            ids: list[int] = reply["ids"]
            return ShardReply(
                np.asarray(scores, dtype=np.float32), np.asarray(ids, dtype=np.int64), timings
            )

        replies = list(self._pool.map(one, range(len(self._transports))))
        scores, ids = merge([(r.scores, r.ids) for r in replies], k)
        timings = {key: v for r in replies for key, v in r.timings_ms.items()}
        return scores, ids, timings

    def search(
        self, queries: Vectors, k: int, allowed: IdFilter | None = None
    ) -> tuple[Scores, IdArray]:
        if allowed is not None and allowed.terms is None:
            raise ValueError("a sharded index only takes named filters (colour, category)")
        scores, ids, _ = self.search_shards(
            queries, k, allowed.terms if allowed is not None else None
        )
        return scores, ids

    def reconstruct(self, id_: int) -> Vectors:
        """The stored vector of image `id_`, from whichever shard holds it."""
        request = {"op": "vector", "encoder": self.encoder, "id": int(id_)}

        def ask(n: int) -> dict[str, Any]:
            return self._call(n, request)

        replies = list(self._pool.map(ask, range(len(self._transports))))
        for reply in replies:
            if reply.get("vector"):
                return unpack_vector(str(reply["vector"]), self.dim)
        raise KeyError(f"no shard holds image {id_}")

    def check(self) -> list[dict[str, Any]]:
        """Ask every shard what it holds; raise ShardError if it is not what the manifest
        says. Also wakes cold shards, all at once."""

        def info(n: int) -> dict[str, Any]:
            return self._call(n, {"op": "info"})

        replies = list(self._pool.map(info, range(len(self._transports))))
        for n, (reply, expected) in enumerate(zip(replies, self._expected, strict=True)):
            held = reply.get("indexes", {}).get(self.encoder)
            if held != expected:
                raise ShardError(f"shard {n} holds {held} for {self.encoder!r}, not {expected}")
        return replies


# --- transports ---------------------------------------------------------------------------


def http_transport(url: str, timeout: float = 30.0, path: str = "/internal/v1/shard") -> Transport:
    """POST each request as JSON to a shard's (or another internal service's) endpoint."""
    endpoint = url.rstrip("/") + path

    def call(request: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(  # noqa: S310 - the URL comes from settings
            endpoint,
            data=json.dumps(request).encode(),
            headers={"content-type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:  # noqa: S310 - our URL
            return json.load(response)

    return call


def unwrap_lambda_reply(payload: object) -> dict[str, Any]:
    """A Lambda Web Adapter function returns the shard's JSON either as is or wrapped in an
    HTTP-style response ({"statusCode", "body"}); accept both."""
    if not isinstance(payload, dict):
        raise ShardError(f"unexpected shard reply: {str(payload)[:200]}")
    reply: dict[str, Any] = payload  # pyright: ignore[reportUnknownVariableType]
    if "statusCode" not in reply or "body" not in reply:
        return reply
    body: Any = reply["body"]
    if reply.get("isBase64Encoded"):
        body = base64.b64decode(str(body)).decode()
    if int(reply["statusCode"]) >= 400:
        return {"error": f"HTTP {reply['statusCode']}: {str(body)[:200]}"}
    parsed: dict[str, Any] = json.loads(body) if isinstance(body, str) else body
    return parsed


def lambda_transport(function_name: str, client: Any) -> Transport:
    """Invoke a shard function directly (IAM-authorised; the shard has no public URL). The
    Lambda Web Adapter passes a non-HTTP event to the app as a POST to /events."""

    def call(request: dict[str, Any]) -> dict[str, Any]:
        response = client.invoke(FunctionName=function_name, Payload=json.dumps(request).encode())
        payload = json.loads(response["Payload"].read() or b"null")
        if response.get("FunctionError"):
            return {"error": f"{response['FunctionError']}: {str(payload)[:200]}"}
        return unwrap_lambda_reply(payload)

    return call


def make_transports(
    targets: Sequence[str], timeout: float, path: str = "/internal/v1/shard"
) -> list[Transport]:
    """`http://...` or `https://...` for a service over HTTP (requests go to `path`),
    `lambda:<function>` for a Lambda function in this account and region."""
    transports: list[Transport] = []
    client: Any = None
    for target in targets:
        if target.startswith("lambda:"):
            if client is None:
                import boto3  # pyright: ignore[reportMissingTypeStubs]
                from botocore.config import (  # pyright: ignore[reportMissingTypeStubs]
                    Config,
                )

                client = boto3.client(
                    "lambda",
                    config=Config(
                        read_timeout=timeout,
                        connect_timeout=5,
                        # One attempt: a retry after a read timeout would start a second
                        # cold load. ("max_attempts" counts retries: 1 means 2 tries.)
                        retries={"total_max_attempts": 1},
                        max_pool_connections=max(10, len(targets) * 4),
                    ),
                )
            transports.append(lambda_transport(target.removeprefix("lambda:"), client))
        elif target.startswith(("http://", "https://")):
            transports.append(http_transport(target, timeout, path))
        else:
            raise ValueError(f"unknown shard target {target!r}")
    return transports


# --- the shard side -----------------------------------------------------------------------


class ShardService:
    """What a shard runs: its part of each encoder's index, its colour bitmaps and (if
    built) its category scores. No encoders and no metadata, so it starts with only its
    index to read."""

    def __init__(self, data_dir: Path, max_k: int) -> None:
        paths = CorpusPaths(data_dir)
        names = paths.encoders()
        if not names:
            raise ShardError(f"no index in {data_dir}")
        self.max_k = max_k
        self.indexes = {n: paths.index_store(n).load() for n in names}
        self.versions = {n: str(paths.index_store(n).current()) for n in names}
        self.colours = ColourIndex.load(paths.colours)
        self.categories = (
            CategoryIndex.load(paths.categories) if paths.categories.is_file() else None
        )

    def info(self) -> dict[str, Any]:
        return {
            "indexes": {
                n: {"version": self.versions[n], "count": len(i)} for n, i in self.indexes.items()
            }
        }

    def _vector(self, request: dict[str, Any]) -> dict[str, Any]:
        """The stored vector of one image, or {"vector": None} if this shard does not hold it."""
        index = self.indexes.get(str(request.get("encoder")))
        if index is None:
            return {"error": f"no index for encoder {request.get('encoder')!r}"}
        try:
            vector = index.reconstruct(int(request.get("id", -1)))
        except (RuntimeError, KeyError, IndexError, ValueError, TypeError):
            return {"vector": None}
        return {"vector": pack_vector(vector[0])}

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        """Answer one router request; bad requests get {"error": ...}, never an exception."""
        try:
            op = request.get("op")
            if op == "info":
                return self.info()
            if op == "vector":
                return self._vector(request)
            if op != "search":
                return {"error": f"unknown op {op!r}"}
            index = self.indexes.get(str(request.get("encoder")))
            if index is None:
                return {"error": f"no index for encoder {request.get('encoder')!r}"}
            k = int(request.get("k", 10))
            if not 1 <= k <= self.max_k:
                return {"error": f"k must be between 1 and {self.max_k}"}
            colour = request.get("colour")
            if colour is not None and colour not in COLOUR_NAMES:
                return {"error": f"unknown colour {colour!r}"}
            category = request.get("category")
            if category is not None:
                if self.categories is None:
                    return {"error": "this shard has no categories"}
                self.categories.check(str(category))
            query = unpack_vector(str(request.get("vector", "")), index.dim)
        except (ValueError, TypeError) as exc:
            return {"error": str(exc)}
        start = time.perf_counter()
        allowed: IdFilter | None = None
        if colour is not None:
            allowed = self.colours.allowed(colour)
        if category is not None and self.categories is not None:
            by_category = self.categories.allowed(str(category))
            allowed = by_category if allowed is None else allowed & by_category
        scores, ids = index.search(query, k, allowed=allowed)
        return {
            "scores": [float(s) for s in scores[0]],
            "ids": [int(i) for i in ids[0]],
            "timings_ms": {"search": round((time.perf_counter() - start) * 1000, 3)},
        }
