"""Pack a built corpus as an image layer, for `crane append`.

uv run python scripts/corpus_layer.py data/pilot layer.tar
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tarfile.open(args.output, "w") as tar:
        # Lambda rejects a layer whose files have no entry for their parent directories.
        for parent in ("app", "app/data"):
            info = tarfile.TarInfo(parent)
            info.type = tarfile.DIRTYPE
            tar.addfile(normalise(info))
        for name in ("metadata.sqlite", "colours.npz", "indexes", "thumbs"):
            tar.add(args.corpus / name, arcname=f"app/data/{name}", filter=normalise)


if __name__ == "__main__":
    main()
