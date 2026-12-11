"""Versioned index builds with an atomic switch between them.

Layout of one encoder's index folder:

    indexes/<encoder>/
        CURRENT                  name of the version in use (replaced atomically)
        history.jsonl            every activation, oldest first (for rollback)
        versions/<name>/         index.faiss + index.json (+ removed.npy), never changed

A version is written to a temporary folder and renamed into place, then CURRENT is
replaced in one step, so a reader sees either the old version or the new one. Rolling
back re-activates the version that was active before. Folders written before versioning
(index.faiss directly under `indexes/<encoder>/`) still load, as version "legacy".
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

from .index import INFO_FILE, VectorIndex

CURRENT_FILE = "CURRENT"
HISTORY_FILE = "history.jsonl"
LEGACY = "legacy"
KEEP_VERSIONS = 3


class NoIndexError(FileNotFoundError):
    pass


class IndexStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.versions_dir = directory / "versions"

    def exists(self) -> bool:
        return self.current() is not None

    def current(self) -> str | None:
        pointer = self.directory / CURRENT_FILE
        if pointer.is_file():
            return pointer.read_text(encoding="utf-8").strip()
        if (self.directory / INFO_FILE).is_file():
            return LEGACY
        return None

    def version_dir(self, name: str) -> Path:
        return self.directory if name == LEGACY else self.versions_dir / name

    def versions(self) -> list[str]:
        """Published versions, oldest first."""
        names = (
            sorted(p.name for p in self.versions_dir.iterdir() if p.is_dir() and "." not in p.name)
            if self.versions_dir.is_dir()
            else []
        )
        legacy = [LEGACY] if (self.directory / INFO_FILE).is_file() else []
        return legacy + names

    def load(self, name: str | None = None) -> VectorIndex:
        name = name or self.current()
        if name is None:
            raise NoIndexError(f"no index in {self.directory}")
        return VectorIndex.load(self.version_dir(name))

    def publish(self, index: VectorIndex, *, activate: bool = True) -> str:
        """Write `index` as a new version; make it current unless `activate` is False."""
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        name = f"{stamp}-{index.kind.split('-')[0]}-{len(index)}"
        tmp = self.versions_dir / f"{name}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        index.save(tmp)
        tmp.rename(self.versions_dir / name)
        if activate:
            self.activate(name)
        return name

    def activate(self, name: str) -> None:
        if name not in self.versions():
            raise NoIndexError(f"no version {name!r} in {self.directory}")
        pointer = self.directory / CURRENT_FILE
        history = self.directory / HISTORY_FILE
        if not pointer.exists() and self.current() == LEGACY:
            # Leaving the pre-versioning layout: record it, so it can be rolled back to.
            with history.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"version": LEGACY, "at": time.time()}) + "\n")
        tmp = pointer.with_suffix(".tmp")
        tmp.write_text(name + "\n", encoding="utf-8")
        tmp.replace(pointer)
        with history.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"version": name, "at": time.time()}) + "\n")

    def history(self) -> list[str]:
        path = self.directory / HISTORY_FILE
        if not path.is_file():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        return [str(json.loads(line)["version"]) for line in lines if line]

    def previous(self) -> str | None:
        """The version that was active before the current one, if it still exists."""
        current = self.current()
        available = set(self.versions())
        for name in reversed(self.history()):
            if name != current and name in available:
                return name
        return None

    def rollback(self) -> str:
        target = self.previous()
        if target is None:
            raise NoIndexError("no earlier version to roll back to")
        self.activate(target)
        return target

    def prune(self, keep: int = KEEP_VERSIONS) -> list[str]:
        """Delete all but the newest `keep` versions, never the current one or the
        rollback target."""
        protected = {self.current(), self.previous(), LEGACY}
        candidates = [n for n in self.versions() if n not in protected]
        doomed = candidates[: max(0, len(self.versions()) - keep)]
        for name in doomed:
            shutil.rmtree(self.version_dir(name))
        return doomed
