"""Command line: `imgsearch ingest <folder>` and `imgsearch serve`."""

from __future__ import annotations

import argparse
import json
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


SERVING_MODEL = "siglip2-vit-b-16-vocab8"


def _export_onnx(args: argparse.Namespace) -> int:
    from .export import export_siglip2, shrink_vocabulary

    export_siglip2(args.models_dir / "siglip2-vit-b-16")
    shrink_vocabulary(args.models_dir / "siglip2-vit-b-16", args.models_dir / SERVING_MODEL)
    return 0


def _build_manifest(args: argparse.Namespace) -> int:
    from .bulk.openimages import choose, read_metadata, write_manifest

    entries = choose(read_metadata(args.metadata), args.count)
    write_manifest(entries, args.out / "manifest.csv")
    print(f"{len(entries)} images -> {args.out / 'manifest.csv'}")
    return 0


def _build_embed(args: argparse.Namespace) -> int:
    from .bulk.embed import embed_manifest
    from .bulk.openimages import read_manifest

    _, text_encoder = make_encoders(Settings())
    embed_manifest(
        read_manifest(args.out / "manifest.csv"),
        args.out / "raw",
        args.out,
        text_encoder,
        workers=args.workers,
        discard_originals=args.discard_originals,
        log=lambda line: print(line, file=sys.stderr, flush=True),
    )
    return 0


def _build_assemble(args: argparse.Namespace) -> int:
    from .bulk.assemble import assemble, load_shards
    from .bulk.safety import unsafe_screen

    _, encoder = make_encoders(Settings())
    report = assemble(
        load_shards(args.out), args.out, CorpusPaths(args.data_dir), encoder, unsafe_screen(encoder)
    )
    print(json.dumps(report, indent=2))
    return 0


EVAL_DATA = Path("data/eval")
EVAL_DIR = Path("eval")


def _eval_download(args: argparse.Namespace) -> int:
    from .eval.download import Lock, prepare

    lock = Lock(EVAL_DIR / "datasets.lock.json")
    for name in args.datasets:
        prepare(name, args.data_root / name, lock, keep_archives=args.keep_archives)
    return 0


def _eval_run(args: argparse.Namespace) -> int:
    from .eval.runner import run_benchmark

    for dataset in args.datasets:
        for encoder in args.encoders:
            run_benchmark(
                dataset,
                encoder,
                data_root=args.data_root,
                results_dir=EVAL_DIR / "results",
                cache_dir=args.data_root / "cache",
                repo=Path.cwd(),
                device=args.device,
            )
    return 0


def _eval_composed(args: argparse.Namespace) -> int:
    from .eval.runner import run_composed

    run_composed(
        args.encoder,
        data_root=args.data_root,
        results_dir=EVAL_DIR / "results",
        cache_dir=args.data_root / "cache",
        repo=Path.cwd(),
        device=args.device,
    )
    return 0


def _eval_report(_: argparse.Namespace) -> int:
    from .eval.report import write_report

    problems = write_report(EVAL_DIR / "results", EVAL_DIR / "RESULTS.md")
    print(f"wrote {EVAL_DIR / 'RESULTS.md'}")
    for problem in problems:
        print(f"SANITY CHECK FAILED: {problem}", file=sys.stderr)
    return 1 if problems else 0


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

    export = sub.add_parser("export-onnx", help="export SigLIP 2 to ONNX")
    export.add_argument("--models-dir", type=Path, default=Settings().models_dir)
    export.set_defaults(func=_export_onnx)

    build = sub.add_parser("build", help="build a large corpus").add_subparsers(
        dest="build_command", required=True
    )
    manifest = build.add_parser("manifest", help="choose images from Open Images metadata")
    manifest.add_argument("metadata", type=Path, help="Open Images *-images-with-rotation.csv")
    manifest.add_argument("--count", type=int, required=True)
    manifest.add_argument("--out", type=Path, required=True)
    manifest.set_defaults(func=_build_manifest)
    embed = build.add_parser("embed", help="download and embed a manifest (resumable)")
    embed.add_argument("--out", type=Path, required=True)
    embed.add_argument("--workers", type=int, default=4)
    embed.add_argument(
        "--discard-originals", action="store_true", help="delete each image once processed"
    )
    embed.set_defaults(func=_build_embed)
    asm = build.add_parser("assemble", help="build a searchable corpus from the shards")
    asm.add_argument("--out", type=Path, required=True, help="the folder given to `embed`")
    asm.add_argument("--data-dir", type=Path, required=True, help="where to write the corpus")
    asm.set_defaults(func=_build_assemble)

    from .eval.datasets import CAPTION_DATASETS, IMAGE_DATASETS
    from .eval.runner import ENCODERS

    datasets = [*CAPTION_DATASETS, *IMAGE_DATASETS]
    ev = sub.add_parser("eval", help="benchmark datasets and evaluation").add_subparsers(
        dest="eval_command", required=True
    )
    dl = ev.add_parser("download", help="download, verify and prepare datasets")
    dl.add_argument("datasets", nargs="+", choices=datasets)
    dl.add_argument("--data-root", type=Path, default=EVAL_DATA)
    dl.add_argument("--keep-archives", action="store_true")
    dl.set_defaults(func=_eval_download)
    run = ev.add_parser("run", help="evaluate encoders on datasets and record the results")
    run.add_argument("datasets", nargs="+", choices=datasets)
    run.add_argument("--encoders", nargs="+", choices=sorted(ENCODERS), required=True)
    run.add_argument("--data-root", type=Path, default=EVAL_DATA)
    run.add_argument("--device", default="cpu")
    run.set_defaults(func=_eval_run)
    composed = ev.add_parser("composed", help="evaluate combined image + text queries on COCO")
    composed.add_argument("--encoder", choices=sorted(ENCODERS), default=SERVING_MODEL)
    composed.add_argument("--data-root", type=Path, default=EVAL_DATA)
    composed.add_argument("--device", default="cpu")
    composed.set_defaults(func=_eval_composed)
    report = ev.add_parser("report", help="render eval/RESULTS.md and run the sanity check")
    report.set_defaults(func=_eval_report)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
