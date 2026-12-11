"""Build a searchable corpus from finished shards: drop unsafe and duplicate images, then
write the metadata store, the index and the thumbnails the service reads.

Everything here works on the saved vectors and records, never on pixels, so thresholds
can be changed without embedding anything again.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..colour_index import ColourIndex
from ..corpus import CorpusPaths
from ..encoders.base import TextEncoder, Vectors, l2_normalise
from ..index import IndexSpec, build_index
from ..metadata import MetadataStore, NewImage

# Two images are duplicates if their perceptual hashes nearly match and their vectors agree.
# Hashes alone would merge unrelated plain pictures (a blank wall, a night sky).
DUPLICATE_COSINE = 0.95
MAX_HASH_BITS = 3  # of 64; at most 3, or `duplicates` would miss pairs

Bools = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Shards:
    records: list[dict[str, Any]]
    vectors: Vectors
    failures: list[dict[str, str]]
    stats: list[dict[str, Any]]


def load_shards(out: Path) -> Shards:
    records: list[dict[str, Any]] = []
    vectors: list[npt.NDArray[np.float16]] = []
    failures: list[dict[str, str]] = []
    stats: list[dict[str, Any]] = []
    for done in sorted((out / "shards").glob("[0-9]*.json")):
        stats.append(json.loads(done.read_text()))
        lines = done.with_suffix(".jsonl").read_text(encoding="utf-8").split("\n")
        rows = [json.loads(line) for line in lines if line]
        part = np.load(done.with_suffix(".npy"))
        if len(rows) != len(part):
            raise ValueError(f"{done}: {len(rows)} records but {len(part)} vectors")
        records += rows
        vectors.append(part)
        failed = done.with_suffix(".failed.jsonl").read_text(encoding="utf-8").split("\n")
        failures += [json.loads(line) for line in failed if line]
    if not vectors:
        raise FileNotFoundError(f"no finished shards in {out}")
    return Shards(records, l2_normalise(np.concatenate(vectors)), failures, stats)


def duplicates(records: list[dict[str, Any]], vectors: Vectors) -> Bools:
    """True for every image that repeats an earlier one.

    Hashes within `MAX_HASH_BITS` of each other must agree exactly on at least one of
    four 16-bit pieces, so only images sharing a piece are compared.
    """
    out = np.zeros(len(records), dtype=np.bool_)
    files: set[str] = set()
    buckets: dict[tuple[int, str], list[int]] = {}
    hashes = [int(r["dhash"], 16) for r in records]
    for i, record in enumerate(records):
        pieces = [(n, record["dhash"][4 * n : 4 * n + 4]) for n in range(4)]
        similar = {
            j
            for piece in pieces
            for j in buckets.get(piece, ())
            if (hashes[i] ^ hashes[j]).bit_count() <= MAX_HASH_BITS
        }
        # The same file can be listed under two ids.
        if record["sha256"] in files or any(
            float(vectors[i] @ vectors[j]) >= DUPLICATE_COSINE for j in similar
        ):
            out[i] = True
            continue
        files.add(record["sha256"])
        for piece in pieces:
            buckets.setdefault(piece, []).append(i)
    return out


def assemble(
    shards: Shards,
    out: Path,
    paths: CorpusPaths,
    encoder: TextEncoder,
    unsafe: Callable[[Vectors], Bools],
    spec: IndexSpec | None = None,
) -> dict[str, Any]:
    """Write a new corpus to `paths`. Ids follow the order of the manifest."""
    if paths.metadata.exists():
        raise FileExistsError(f"{paths.metadata} already exists; choose a new folder")
    made_with = {s["encoder"] for s in shards.stats}
    if made_with != {encoder.name}:
        raise ValueError(f"shards were made with {made_with}, not {encoder.name}")
    dropped_unsafe = unsafe(shards.vectors)
    dropped_duplicate = duplicates(shards.records, shards.vectors) & ~dropped_unsafe
    keep = np.flatnonzero(~(dropped_unsafe | dropped_duplicate))

    store = MetadataStore(paths.metadata)
    ids = store.add_many(
        NewImage(
            sha256=r["sha256"],
            filename=f"{r['id']}.jpg",
            width=r["width"],
            height=r["height"],
            colours=r["colours"],
            licence=r["licence"],
            author=r["author"],
            source_url=r["source_url"],
        )
        for r in (shards.records[i] for i in keep)
    )
    paths.thumbs.mkdir(parents=True, exist_ok=True)
    for id_, i in zip(ids, keep, strict=True):
        source = out / "thumbs" / f"{shards.records[i]['id']}.webp"
        shutil.copyfile(source, paths.thumb(id_))
    index = build_index(
        spec or IndexSpec(),
        encoder.name,
        encoder.dim,
        np.array(ids, dtype=np.int64),
        shards.vectors[keep],
    )
    paths.index_store(encoder.name).publish(index)
    ColourIndex.build(store).save(paths.colours)
    reasons = Counter(f["reason"].split(":")[0] for f in shards.failures)
    return {
        "manifest": sum(s["images"] for s in shards.stats),
        "failed": dict(reasons),
        "unsafe": int(dropped_unsafe.sum()),
        "duplicates": int(dropped_duplicate.sum()),
        "indexed": len(ids),
    }
