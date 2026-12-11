"""Corpus layout on disk and the (idempotent, resumable) ingest pipeline.

Layout of a data directory:

    metadata.sqlite              image records (stable integer ids)
    colours.npz                 colour filter, derived from the metadata
    thumbs/<id>.webp             256 px thumbnails served to the UI
    indexes/<encoder>/           one vector index per encoder (index.faiss + index.json)

Re-running ingest on the same folder adds nothing. If a previous run stopped between
storing metadata and saving an index, the next run re-encodes exactly the images whose
vectors are missing, so the indexes and the metadata always end up with the same ids.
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
from .index import FlatIndex
from .metadata import MetadataStore, NewImage

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})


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

    def index_dir(self, encoder_name: str) -> Path:
        return self.root / "indexes" / encoder_name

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


def _load_or_create_index(paths: CorpusPaths, encoder: ImageEncoder) -> FlatIndex:
    directory = paths.index_dir(encoder.name)
    if (directory / "index.json").exists():
        return FlatIndex.load(directory)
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

    def flush() -> None:
        if not pending:
            return
        for enc in encoders:
            index = indexes[enc.name]
            todo = [(i, img) for i, img in pending if not index.contains(np.array([i]))[0]]
            if todo:
                vectors = enc.encode_images([img for _, img in todo])
                index.add(np.array([i for i, _ in todo], dtype=np.int64), vectors)
            index.save(paths.index_dir(enc.name))
        pending.clear()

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
        if progress:
            progress(n, len(files))
    flush()
    ColourIndex.build(store).save(paths.colours)
    return report
