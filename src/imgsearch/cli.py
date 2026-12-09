"""Command line: `imgsearch ingest <folder>` and `imgsearch serve`."""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

from .config import Settings, make_encoders
from .corpus import CorpusPaths, ingest_folder
from .encoders.base import ImageEncoder


def _msc_captions(db_path: Path) -> dict[str, str]:
    """Captions from the MSc project's SQLite database, keyed by file name."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT filename, auto_caption FROM images"
            " WHERE auto_caption IS NOT NULL AND auto_caption != ''"
        ).fetchall()
    finally:
        conn.close()
    return {str(name): str(caption) for name, caption in rows}


def _ingest(args: argparse.Namespace) -> int:
    settings = Settings(data_dir=args.data_dir)
    image_encoder, text_encoder = make_encoders(settings)
    encoders: list[ImageEncoder] = [image_encoder]
    if text_encoder is not image_encoder:
        encoders.append(text_encoder)
    captions = _msc_captions(args.msc_db) if args.msc_db else None

    def progress(done: int, total: int) -> None:
        if done % 50 == 0 or done == total:
            print(f"  {done}/{total}", file=sys.stderr)

    report = ingest_folder(
        args.folder, CorpusPaths(settings.data_dir), encoders, captions=captions, progress=progress
    )
    print(
        f"files: {report.files_seen}, added: {report.added}, "
        f"already indexed: {report.already_indexed}, duplicates: {report.duplicates}, "
        f"re-encoded: {report.reencoded}, rejected: {len(report.rejected)}"
    )
    for name, code in report.rejected:
        print(f"  rejected {name}: {code}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("apps.api.main:create_app", factory=True, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="imgsearch")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="add a folder of images to the corpus")
    ingest.add_argument("folder", type=Path)
    ingest.add_argument("--data-dir", type=Path, default=Settings().data_dir)
    ingest.add_argument("--msc-db", type=Path, help="import captions from the MSc SQLite database")
    ingest.set_defaults(func=_ingest)

    serve = sub.add_parser("serve", help="run the API locally")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
