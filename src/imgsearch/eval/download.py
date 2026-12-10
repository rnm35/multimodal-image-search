"""Download and prepare the benchmark datasets.

Integrity: every downloaded file and the final prepared directory are hashed (SHA-256)
and checked against `eval/datasets.lock.json`, which is committed. The first prepare
records the hashes (trust on first use); every later prepare, on any machine, must
reproduce them exactly or it fails. This matters because two of the sources are only
served over plain HTTP/FTP.

Archives are extracted by copying only `.jpg` members to a flat directory under their
base name, so a crafted archive cannot write outside the dataset directory.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .datasets import DatasetName

USER_AGENT = "imgsearch-eval/0.1"
CHUNK = 1 << 20
Log = Callable[[str], None]


class ChecksumError(RuntimeError):
    pass


@dataclass(frozen=True)
class Source:
    url: str
    filename: str
    kind: str  # "tar" (extract .jpg files), "file" (keep as is), "zip-member:<name>"


_REVISITOP = "https://cmp.felk.cvut.cz/revisitop/data/datasets"
_VGG = "https://thor.robots.ox.ac.uk"
SOURCES: dict[DatasetName, tuple[Source, ...]] = {
    "roxford5k": (
        Source(f"{_REVISITOP}/roxford5k/gnd_roxford5k.pkl", "gnd_roxford5k.pkl", "file"),
        Source(f"{_VGG}/oxbuildings/oxbuild_images-v1.tgz", "oxbuild_images-v1.tgz", "tar"),
    ),
    "rparis6k": (
        Source(f"{_REVISITOP}/rparis6k/gnd_rparis6k.pkl", "gnd_rparis6k.pkl", "file"),
        Source(f"{_VGG}/parisbuildings/paris_1-v1.tgz", "paris_1-v1.tgz", "tar"),
        Source(f"{_VGG}/parisbuildings/paris_2-v1.tgz", "paris_2-v1.tgz", "tar"),
    ),
    "holidays": (
        Source("ftp://ftp.inrialpes.fr/pub/lear/douze/data/jpg1.tar.gz", "jpg1.tar.gz", "tar"),
        Source("ftp://ftp.inrialpes.fr/pub/lear/douze/data/jpg2.tar.gz", "jpg2.tar.gz", "tar"),
    ),
    "coco5k": (
        Source(
            "https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip",
            "caption_datasets.zip",
            "zip-member:dataset_coco.json",
        ),
    ),
}
COCO_IMAGE_URL = "http://images.cocodataset.org/val2014/{filename}"  # no HTTPS endpoint


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, log: Log = _stderr) -> None:
    """Stream `url` to `dest` via a `.part` file; resumes a partial HTTP(S) download."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    start = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
    if start and url.startswith(("http://", "https://")):
        request.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - fixed URLs
        resumed = getattr(response, "status", 200) == 206
        total = response.headers.get("Content-Length")
        mode = "ab" if resumed else "wb"
        done = start if resumed else 0
        next_report = done + 256 * CHUNK
        with part.open(mode) as out:
            while chunk := response.read(CHUNK):
                out.write(chunk)
                done += len(chunk)
                if done >= next_report:
                    size = (
                        f" / {(int(total) + (start if resumed else 0)) / 1e6:.0f}" if total else ""
                    )
                    log(f"  {dest.name}: {done / 1e6:.0f}{size} MB")
                    next_report = done + 256 * CHUNK
    part.replace(dest)


def extract_jpgs(archive: Path, dest: Path) -> int:
    """Copy every `.jpg` member of a tar archive to `dest/<basename>`; nothing else."""
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(archive) as tar:
        for member in tar:
            name = PurePosixPath(member.name).name
            if not member.isfile() or not name.lower().endswith(".jpg") or name.startswith("."):
                continue
            source = tar.extractfile(member)
            if source is None:
                continue
            with source, (dest / name).open("wb") as out:
                shutil.copyfileobj(source, out)
            count += 1
    return count


def extract_zip_member(archive: Path, member: str, dest: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        matches = [n for n in zf.namelist() if PurePosixPath(n).name == member]
        if len(matches) != 1:
            raise FileNotFoundError(f"{member} not found exactly once in {archive.name}")
        with zf.open(matches[0]) as source, dest.open("wb") as out:
            shutil.copyfileobj(source, out)


def content_digest(root: Path) -> tuple[str, int]:
    """One SHA-256 over every prepared file (path and content), archives excluded."""
    lines: list[str] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if not path.is_file() or rel.startswith("archives/") or rel.endswith(".part"):
            continue
        lines.append(f"{rel}\t{sha256_file(path)}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest(), len(lines)


class Lock:
    """The committed record of dataset hashes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, dict[str, object]] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )

    def check(self, dataset: str, key: str, value: object) -> bool:
        """Verify `value` against the lock; record it if unseen. Returns True if recorded."""
        entry = self.data.setdefault(dataset, {})
        if key in entry:
            if entry[key] != value:
                raise ChecksumError(
                    f"{dataset}: {key} is {value!r}, expected {entry[key]!r} "
                    f"(source changed or download corrupted)"
                )
            return False
        entry[key] = value
        return True

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.path)


def _coco_images(root: Path, log: Log, workers: int = 8) -> None:
    from .datasets import load_coco5k

    names = [p.name for p in load_coco5k(root).images]
    missing = [n for n in names if not (root / "images" / n).exists()]
    log(f"  coco5k: {len(names) - len(missing)} images present, fetching {len(missing)}")

    def fetch(name: str) -> None:
        download(COCO_IMAGE_URL.format(filename=name), root / "images" / name, log=lambda _: None)

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(fetch, missing), start=1):
            if i % 500 == 0:
                log(f"  coco5k: {i}/{len(missing)} images")


def prepare(
    name: DatasetName,
    root: Path,
    lock: Lock,
    *,
    keep_archives: bool = False,
    sources: tuple[Source, ...] | None = None,
    log: Log = _stderr,
) -> str:
    """Download, verify and extract one dataset into `root`. Returns the content digest."""
    root.mkdir(parents=True, exist_ok=True)
    archives = root / "archives"
    for src in sources if sources is not None else SOURCES[name]:
        marker: Path | None = None
        if src.kind == "file":
            target = root / src.filename
        else:
            target = archives / src.filename
            marker = archives / f".{src.filename}.extracted"
            if marker.exists():  # extracted on an earlier run; the content digest covers it
                continue
        log(f"{name}: {src.filename}")
        download(src.url, target, log)
        lock.check(name, f"sha256:{src.filename}", sha256_file(target))
        lock.save()
        if src.kind == "file":
            continue
        if src.kind == "tar":
            log(f"  extracted {extract_jpgs(target, root / 'jpg')} images")
        else:
            member = src.kind.removeprefix("zip-member:")
            extract_zip_member(target, member, root / member)
        if marker is not None:
            marker.touch()
        if not keep_archives:
            target.unlink()
    if name == "coco5k":
        _coco_images(root, log)
    digest, count = content_digest(root)
    lock.check(name, "content_sha256", digest)
    lock.check(name, "content_files", count)
    lock.save()
    log(f"{name}: {count} files verified")
    return digest
