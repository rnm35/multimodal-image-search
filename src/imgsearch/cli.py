"""Command line: `imgsearch ingest <folder>` and `imgsearch serve`."""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from pathlib import Path

from .config import Settings, make_encoders
from .corpus import CorpusPaths, ingest_folder, remove_images
from .encoders.base import ImageEncoder
from .index import IndexSpec, build_index, live_vectors, spec_of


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


def _spec(args: argparse.Namespace) -> IndexSpec:
    return IndexSpec(
        kind=args.kind,
        m=args.m,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
        sq8=args.sq8,
    )


def _add_spec_arguments(parser: argparse.ArgumentParser, *, kind_default: str | None) -> None:
    default = IndexSpec()
    parser.add_argument("--kind", choices=["flat", "hnsw"], default=kind_default)
    parser.add_argument("--m", type=int, default=default.m, help="HNSW links per node")
    parser.add_argument("--ef-construction", type=int, default=default.ef_construction)
    parser.add_argument("--ef-search", type=int, default=default.ef_search)
    parser.add_argument("--sq8", action="store_true", help="HNSW over 8-bit vectors")


def _index_list(args: argparse.Namespace) -> int:
    paths = CorpusPaths(args.data_dir)
    for name in paths.encoders():
        store = paths.index_store(name)
        current = store.current()
        print(name)
        for version in store.versions():
            info = json.loads((store.version_dir(version) / "index.json").read_text("utf-8"))
            mark = "*" if version == current else " "
            params = info.get("params", {})
            print(f"  {mark} {version}  {info['kind']}  {info['count']} vectors  {params}")
    return 0


def _index_build(args: argparse.Namespace) -> int:
    """Rebuild each encoder's current index, as another kind or (with no --kind) as the same
    kind, which also drops tombstones. The new version is activated unless --no-activate."""
    import time

    paths = CorpusPaths(args.data_dir)
    for name in paths.encoders():
        store = paths.index_store(name)
        current = store.load()
        if spec_of(current).sq8 and not (args.kind == "hnsw" and args.sq8):
            print(
                f"{name}: refusing to rebuild from 8-bit vectors at full precision", file=sys.stderr
            )
            return 1
        spec = _spec(args) if args.kind else spec_of(current)
        ids, vectors = live_vectors(current)
        start = time.perf_counter()
        index = build_index(spec, name, current.dim, ids, vectors)
        seconds = time.perf_counter() - start
        version = store.publish(index, activate=not args.no_activate)
        store.prune()
        state = "active" if not args.no_activate else "not active"
        print(f"{name}: {version} ({len(index)} vectors, built in {seconds:.1f} s, {state})")
    return 0


def _index_split(args: argparse.Namespace) -> int:
    """Split each encoder's index into shards (see imgsearch.shards)."""
    import time

    from .shards import split_corpus

    paths = CorpusPaths(args.data_dir)
    source: str | None = args.source
    sources = dict.fromkeys(paths.encoders(), source) if source else None
    for name in paths.encoders():
        store = paths.index_store(name)
        info_file = store.version_dir(source or str(store.current())) / "index.json"
        sq8 = json.loads(info_file.read_text("utf-8")).get("params", {}).get("sq8", False)
        if sq8 and not (args.kind == "hnsw" and args.sq8):
            print(f"{name}: refusing to split 8-bit vectors at full precision", file=sys.stderr)
            return 1
    start = time.perf_counter()
    manifest = split_corpus(paths, args.shards, _spec(args) if args.kind else None, sources)
    for n, shard in enumerate(manifest["shards"]):
        for name, held in shard["indexes"].items():
            print(f"shard {n}: ids {shard['ids']}, {name} {held['version']} ({held['count']})")
    print(f"split in {time.perf_counter() - start:.1f} s")
    return 0


def _categories_build(args: argparse.Namespace) -> int:
    """Score every image against the category prompts (see imgsearch.categories)."""
    import time

    from .categories import CategoryIndex, batched, fingerprint_of
    from .metadata import MetadataStore

    paths = CorpusPaths(args.data_dir)
    _, text_encoder = make_encoders(Settings())
    start = time.perf_counter()
    index = paths.index_store(text_encoder.name).load(args.version)
    ids, vectors = live_vectors(index)
    store = MetadataStore(paths.metadata, read_only=True)
    size = store.extent()[1] + 1
    categories = CategoryIndex.build(
        batched(ids, vectors), size, text_encoder, fingerprint_of(store)
    )
    categories.save(paths.categories)
    for name, count in sorted(categories.counts().items(), key=lambda c: -c[1]):
        print(f"{name:12s} {count:>9,}")
    print(f"{len(ids):,} images scored in {time.perf_counter() - start:.1f} s")
    return 0


def _stats_build(args: argparse.Namespace) -> int:
    """Work out the collection statistics once and save them (see imgsearch.stats)."""
    import time

    from .categories import CategoryIndex
    from .colour_index import ColourIndex
    from .metadata import MetadataStore
    from .stats import build_stats, save_stats

    paths = CorpusPaths(args.data_dir)
    start = time.perf_counter()
    store = MetadataStore(paths.metadata, read_only=True)
    stats = build_stats(
        paths,
        store,
        ColourIndex.load_or_build(paths.colours, store),
        CategoryIndex.load_current(paths.categories, store),
    )
    save_stats(paths, stats)
    print(json.dumps(stats, indent=2))
    print(f"built in {time.perf_counter() - start:.1f} s", file=sys.stderr)
    return 0


def _labels_join(args: argparse.Namespace) -> int:
    """Index the labels a person marked present on each photo (see imgsearch.labels)."""
    from .labels import build_label_index, photo_ids, read_class_names, read_present_labels
    from .metadata import MetadataStore

    paths = CorpusPaths(args.data_dir)
    store = MetadataStore(paths.metadata, read_only=True)
    labels = read_present_labels(args.labels, photo_ids(store), read_class_names(args.classes))
    report = build_label_index(paths.labels, labels, source=args.labels.name)
    report["corpus_photos"] = store.count()
    print(json.dumps(report, indent=2))
    return 0


def _index_activate(args: argparse.Namespace) -> int:
    paths = CorpusPaths(args.data_dir)
    for name in paths.encoders():
        paths.index_store(name).activate(args.version)
    return 0


def _index_rollback(args: argparse.Namespace) -> int:
    paths = CorpusPaths(args.data_dir)
    for name in paths.encoders():
        print(f"{name}: now {paths.index_store(name).rollback()}")
    return 0


def _remove(args: argparse.Namespace) -> int:
    removed = remove_images(CorpusPaths(args.data_dir), args.ids)
    print(f"removed {removed} of {len(set(args.ids))} images")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("apps.api.main:create_app", factory=True, host=args.host, port=args.port)
    return 0


SERVING_MODEL = "siglip2-vit-b-16-vocab8"


def _export_onnx(args: argparse.Namespace) -> int:
    from .export import export_blip, export_siglip2, shrink_vocabulary

    if args.blip:
        export_blip(args.models_dir / "blip-base")
        return 0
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
    paths = CorpusPaths(args.data_dir)
    report = assemble(
        load_shards(args.out), args.out, paths, encoder, unsafe_screen(encoder), _spec(args)
    )
    # Kept with the corpus for the stats page (what was dropped, and why).
    paths.ingest_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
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

    remove = sub.add_parser("remove", help="remove images from the corpus by id")
    remove.add_argument("ids", type=int, nargs="+")
    remove.add_argument("--data-dir", type=Path, default=Settings().data_dir)
    remove.set_defaults(func=_remove)

    idx = sub.add_parser("index", help="build, list and switch index versions").add_subparsers(
        dest="index_command", required=True
    )
    listing = idx.add_parser("list", help="list versions (* = active)")
    listing.add_argument("--data-dir", type=Path, default=Settings().data_dir)
    listing.set_defaults(func=_index_list)
    rebuild = idx.add_parser("build", help="build a new version from the active one")
    rebuild.add_argument("--data-dir", type=Path, default=Settings().data_dir)
    _add_spec_arguments(rebuild, kind_default=None)
    rebuild.add_argument("--no-activate", action="store_true")
    rebuild.set_defaults(func=_index_build)
    shard = idx.add_parser("split", help="split the index into shards for a router")
    shard.add_argument("--data-dir", type=Path, default=Settings().data_dir)
    shard.add_argument("--shards", type=int, required=True)
    shard.add_argument("--source", help="version to split (default: the active one)")
    _add_spec_arguments(shard, kind_default=None)
    shard.set_defaults(func=_index_split)
    activate = idx.add_parser("activate", help="switch to a version")
    activate.add_argument("version")
    activate.add_argument("--data-dir", type=Path, default=Settings().data_dir)
    activate.set_defaults(func=_index_activate)
    rollback = idx.add_parser("rollback", help="switch back to the previously active version")
    rollback.add_argument("--data-dir", type=Path, default=Settings().data_dir)
    rollback.set_defaults(func=_index_rollback)

    cats = sub.add_parser("categories", help="zero-shot categories").add_subparsers(
        dest="categories_command", required=True
    )
    cat_build = cats.add_parser("build", help="score every image against the categories")
    cat_build.add_argument("--data-dir", type=Path, default=Settings().data_dir)
    cat_build.add_argument(
        "--version", help="index version to read the vectors from (best: full precision)"
    )
    cat_build.set_defaults(func=_categories_build)

    labels = sub.add_parser("labels", help="Open Images labels for keyword search").add_subparsers(
        dest="labels_command", required=True
    )
    join = labels.add_parser("join", help="index the human-verified labels of the corpus photos")
    join.add_argument("--data-dir", type=Path, default=Settings().data_dir)
    join.add_argument(
        "--labels", type=Path, required=True, help="human-verified image labels (Google's CSV)"
    )
    join.add_argument(
        "--classes", type=Path, required=True, help="class descriptions (Google's CSV)"
    )
    join.set_defaults(func=_labels_join)

    stats = sub.add_parser("stats", help="collection statistics").add_subparsers(
        dest="stats_command", required=True
    )
    stats_build = stats.add_parser("build", help="work out and save the statistics")
    stats_build.add_argument("--data-dir", type=Path, default=Settings().data_dir)
    stats_build.set_defaults(func=_stats_build)

    serve = sub.add_parser("serve", help="run the API locally")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=_serve)

    export = sub.add_parser("export-onnx", help="export SigLIP 2 (or BLIP) to ONNX")
    export.add_argument("--models-dir", type=Path, default=Settings().models_dir)
    export.add_argument("--blip", action="store_true", help="export the BLIP caption model")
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
    _add_spec_arguments(asm, kind_default="flat")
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
