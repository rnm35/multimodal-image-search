"""Pack a built corpus as an image layer, for `crane append`.

uv run python scripts/corpus_layer.py data/pilot layer.tar
uv run python scripts/corpus_layer.py data/train200k layer.tar --no-thumbs   # thumbs on S3
"""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path


def normalise(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """Root-owned and world-readable, so the unprivileged app user can read it."""
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    info.mode = 0o755 if info.isdir() else 0o644
    return info


def add_directory(tar: tarfile.TarFile, name: str) -> None:
    info = tarfile.TarInfo(name)
    info.type = tarfile.DIRTYPE
    tar.addfile(normalise(info))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--no-thumbs", action="store_true", help="leave thumbnails out (served from S3)"
    )
    args = parser.parse_args()
    with tarfile.open(args.output, "w") as tar:
        # Lambda rejects a layer whose files have no entry for their parent directories.
        for parent in ("app", "app/data", "app/data/indexes"):
            add_directory(tar, parent)
        for name in ("metadata.sqlite", "colours.npz", *(() if args.no_thumbs else ("thumbs",))):
            tar.add(args.corpus / name, arcname=f"app/data/{name}", filter=normalise)
        # Only the active version of each index (older ones are for rollback on this machine).
        for encoder in sorted((args.corpus / "indexes").iterdir()):
            arc = f"app/data/indexes/{encoder.name}"
            add_directory(tar, arc)
            pointer = encoder / "CURRENT"
            version = pointer.read_text(encoding="utf-8").strip() if pointer.is_file() else None
            if version == "legacy":  # the pre-versioning index, switched back to
                tar.add(pointer, arcname=f"{arc}/CURRENT", filter=normalise)
                for name in ("index.faiss", "index.json", "removed.npy"):
                    if (encoder / name).is_file():
                        tar.add(encoder / name, arcname=f"{arc}/{name}", filter=normalise)
            elif version is not None:
                tar.add(pointer, arcname=f"{arc}/CURRENT", filter=normalise)
                add_directory(tar, f"{arc}/versions")
                tar.add(
                    encoder / "versions" / version,
                    arcname=f"{arc}/versions/{version}",
                    filter=normalise,
                )
            else:  # written before versioning
                for file in sorted(encoder.iterdir()):
                    tar.add(file, arcname=f"{arc}/{file.name}", filter=normalise)


if __name__ == "__main__":
    main()
