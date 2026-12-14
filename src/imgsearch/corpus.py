"""Corpus layout on disk and the (idempotent, resumable) ingest pipeline.

Layout of a data directory:

    metadata.sqlite              image records (stable integer ids)
    colours.npz                 colour filter, derived from the metadata
    categories.npz              zero-shot categories, derived from the index (optional)
    labels.sqlite                Open Images labels for keyword search (optional)
    ingest.json                  what a bulk build kept and dropped (optional)
    stats.json                   collection statistics, derived from the rest (optional)
    thumbs/<id>.webp             256 px thumbnails served to the UI
    indexes/<encoder>/           one vector index per encoder, versioned (see index_store)

Re-running ingest on the same folder adds nothing. If a previous run stopped between
storing metadata and publishing an index, the next run re-encodes exactly the images whose
vectors are missing, so the indexes and the metadata always end up with the same ids.
New images are added to the current index (an HNSW graph grows without a rebuild) and
published as a new version every CHECKPOINT images and at the end.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .colour_index import ColourIndex
from .colours import dominant_colours
from .encoders.base import ImageEncoder
from .images import ImageError, ImageLimits, load_image, make_thumbnail
from .index import FlatIndex, HnswIndex, VectorIndex, build_index, live_vectors, spec_of
from .index_store import IndexStore
from .metadata import MetadataStore, NewImage

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
CHECKPOINT = 2000  # images between published index versions during one ingest
# Rebuild an HNSW index once this share of it is tombstones. Recall holds up (the search
# widens to make up for them) but latency grows: at 200k, 1.12 ms with 5% removed, 1.28 ms
# with 30% and 1.55 ms with 50%, against 0.71-0.95 ms rebuilt (eval/ann/updates-200k.json).
REBUILD_TOMBSTONE_SHARE = 0.3


@dataclass(frozen=True)
class CorpusPaths:
    root: Path

    @property
    def metadata(self) -> Path:
        return self.root / "metadata.sqlite"

    @property
    def thumbs(self) -> Path:
        return self.root / "thumbs"

    @property
    def colours(self) -> Path:
        return self.root / "colours.npz"

    @property
    def categories(self) -> Path:
        return self.root / "categories.npz"

    @property
    def labels(self) -> Path:
        return self.root / "labels.sqlite"

    @property
    def ingest_report(self) -> Path:
        return self.root / "ingest.json"

    @property
    def stats(self) -> Path:
        return self.root / "stats.json"

    def index_dir(self, encoder_name: str) -> Path:
        return self.root / "indexes" / encoder_name

    def index_store(self, encoder_name: str) -> IndexStore:
        return IndexStore(self.index_dir(encoder_name))

    def encoders(self) -> list[str]:
        """Encoders that have an index in this corpus."""
        root = self.root / "indexes"
        if not root.is_dir():
            return []
        return sorted(p.name for p in root.iterdir() if IndexStore(p).exists())

    def thumb(self, id_: int) -> Path:
        return self.thumbs / f"{id_}.webp"


@dataclass
class IngestReport:
    files_seen: int = 0
    added: int = 0
    already_indexed: int = 0
    duplicates: int = 0
    reencoded: int = 0
    rejected: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])


def _load_or_create_index(paths: CorpusPaths, encoder: ImageEncoder) -> VectorIndex:
    store = paths.index_store(encoder.name)
    if store.exists():
        return store.load()
    return FlatIndex(encoder=encoder.name, dim=encoder.dim)


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def ingest_folder(
    folder: Path,
    paths: CorpusPaths,
    encoders: Sequence[ImageEncoder],
    *,
    batch_size: int = 32,
    limits: ImageLimits | None = None,
    captions: dict[str, str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> IngestReport:
    """Add every image under `folder` (sorted, non-recursive) to the corpus."""
    store = MetadataStore(paths.metadata)
    indexes = {enc.name: _load_or_create_index(paths, enc) for enc in encoders}
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    report = IngestReport(files_seen=len(files))
    pending: list[tuple[int, Image.Image]] = []
    seen_this_run: set[int] = set()
    unpublished = {enc.name: not paths.index_store(enc.name).exists() for enc in encoders}
    since_publish = 0

    def flush() -> None:
        nonlocal since_publish
        for enc in encoders:
            index = indexes[enc.name]
            todo = [(i, img) for i, img in pending if not index.contains(np.array([i]))[0]]
            if todo:
                vectors = enc.encode_images([img for _, img in todo])
                index.add(np.array([i for i, _ in todo], dtype=np.int64), vectors)
                unpublished[enc.name] = True
        since_publish += len(pending)
        pending.clear()

    def publish() -> None:
        nonlocal since_publish
        for enc in encoders:
            if unpublished[enc.name]:
                store = paths.index_store(enc.name)
                store.publish(indexes[enc.name])
                store.prune()
                unpublished[enc.name] = False
        since_publish = 0

    for n, path in enumerate(files, start=1):
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        existing = store.find_by_sha256(sha)
        if existing is not None and existing in seen_this_run:
            # Byte-identical copy of a file already handled in this run.
            report.duplicates += 1
            continue
        if existing is not None and all(
            idx.contains(np.array([existing]))[0] for idx in indexes.values()
        ):
            report.already_indexed += 1
            continue
        try:
            image = load_image(data, limits)
        except ImageError as exc:
            report.rejected.append((path.name, exc.code))
            log.warning("skipping %s: %s", path.name, exc)
            continue
        if existing is None:
            id_, _ = store.add(
                NewImage(
                    sha256=sha,
                    filename=path.name,
                    width=image.width,
                    height=image.height,
                    colours=dominant_colours(image),
                    caption=(captions or {}).get(path.name),
                )
            )
            report.added += 1
        else:
            id_ = existing
            report.reencoded += 1
        seen_this_run.add(id_)
        thumb = paths.thumb(id_)
        if not thumb.exists():
            _write_atomic(thumb, make_thumbnail(image))
        pending.append((id_, image))
        if len(pending) >= batch_size:
            flush()
            if since_publish >= CHECKPOINT:
                publish()
        if progress:
            progress(n, len(files))
    flush()
    publish()
    ColourIndex.build(store).save(paths.colours)
    return report


def remove_images(paths: CorpusPaths, ids: Sequence[int]) -> int:
    """Remove images from every index (published as new versions), then from the metadata,
    the thumbnails and the colour filter. Returns how many records were removed.

    Indexes go first: until the metadata catches up, a running service keeps its current
    version (the ids no longer match), and hits whose record is gone are dropped."""
    wanted = np.array(sorted({int(i) for i in ids}), dtype=np.int64)
    for name in paths.encoders():
        store = paths.index_store(name)
        index = store.load()
        if index.remove(wanted):
            if isinstance(index, HnswIndex) and index.tombstones > REBUILD_TOMBSTONE_SHARE * (
                len(index) + index.tombstones
            ):
                index = build_index(spec_of(index), name, index.dim, *live_vectors(index))
            store.publish(index)
            store.prune()
    metadata = MetadataStore(paths.metadata)
    removed = metadata.remove([int(i) for i in wanted])
    for id_ in wanted:
        paths.thumb(int(id_)).unlink(missing_ok=True)
    ColourIndex.build(metadata).save(paths.colours)
    return removed
