"""Run a benchmark and write a self-describing run record.

Each run writes one JSON file to `eval/results/`: dataset, protocol, encoder, index and
similarity metric, every score, timings, git commit (and whether the tree had
uncommitted changes) and package versions. Every number in the README should point to
one of these files.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import faiss
import numpy as np
import numpy.typing as npt
from PIL import Image, ImageOps

from ..encoders.base import ImageEncoder, TextEncoder, Vectors
from .datasets import (
    CAPTION_DATASETS,
    BBox,
    CaptionSet,
    DatasetName,
    ImageRetrievalSet,
    load_coco5k,
    load_holidays,
    load_revisitop,
)
from .metrics import (
    average_precision,
    mean_ignoring_nan,
    ndcg_at_k,
    recall_at_k,
    revisitop_precision_at_k,
)

Metric = Literal["ip", "l2"]
Log = Callable[[str], None]
SCHEMA_VERSION = 1


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


@dataclass(frozen=True)
class EncoderSpec:
    """How an evaluation encoder is built and how its vectors are compared."""

    name: str
    metric: Metric
    description: str


ENCODERS: dict[str, EncoderSpec] = {
    "resnet50": EncoderSpec("resnet50", "ip", "ResNet-50 avgpool, L2-normalised"),
    "resnet50-raw": EncoderSpec(
        "resnet50-raw", "l2", "ResNet-50 avgpool, unnormalised, L2 distance"
    ),
    "resnet50-msc": EncoderSpec(
        "resnet50-msc", "l2", "MSc pipeline: unfiltered resize + JPEG, unnormalised, L2 distance"
    ),
    "clip-vit-b-32-openai": EncoderSpec(
        "clip-vit-b-32-openai", "ip", "CLIP ViT-B/32, OpenAI weights, QuickGELU"
    ),
    "clip-vit-b-32-openai-gelu": EncoderSpec(
        "clip-vit-b-32-openai-gelu", "ip", "CLIP ViT-B/32, OpenAI weights, wrong (GELU) activation"
    ),
    "clip-vit-b-16-openai": EncoderSpec(
        "clip-vit-b-16-openai", "ip", "CLIP ViT-B/16, OpenAI weights, QuickGELU"
    ),
    "siglip2-vit-b-16": EncoderSpec("siglip2-vit-b-16", "ip", "SigLIP 2 ViT-B/16, 224 px"),
    "siglip2-vit-b-16-onnx": EncoderSpec(
        "siglip2-vit-b-16-onnx", "ip", "SigLIP 2 ViT-B/16, 224 px, ONNX Runtime"
    ),
    "siglip2-vit-b-16-vocab8": EncoderSpec(
        "siglip2-vit-b-16-vocab8", "ip", "SigLIP 2 ViT-B/16, 224 px, ONNX Runtime, int8 vocabulary"
    ),
    "dinov2-vit-b-14": EncoderSpec(
        "dinov2-vit-b-14", "ip", "DINOv2 ViT-B/14, CLS token, 224 px (image only)"
    ),
}


def make_encoder(name: str, device: str = "cpu") -> ImageEncoder:
    if name in {"resnet50", "resnet50-raw", "resnet50-msc"}:
        from ..encoders.resnet import ResNet50Encoder

        return ResNet50Encoder(
            device=device, normalise=name == "resnet50", msc_resize=name == "resnet50-msc"
        )
    if name in {"clip-vit-b-32-openai", "clip-vit-b-32-openai-gelu"}:
        from ..encoders.clip import ClipEncoder

        return ClipEncoder(
            "ViT-B-32", "openai", device=device, quick_gelu=not name.endswith("gelu")
        )
    if name == "clip-vit-b-16-openai":
        from ..encoders.clip import CLIP_B16_WEIGHTS, ClipEncoder

        return ClipEncoder("ViT-B-16", "openai", device=device, weights=CLIP_B16_WEIGHTS)
    if name == "siglip2-vit-b-16":
        from ..encoders.siglip import Siglip2Encoder

        return Siglip2Encoder(device=device)
    if name in {"siglip2-vit-b-16-onnx", "siglip2-vit-b-16-vocab8"}:
        from ..encoders.siglip_onnx import Siglip2OnnxEncoder

        return Siglip2OnnxEncoder(Path("data/models") / name.removesuffix("-onnx"), name=name)
    if name == "dinov2-vit-b-14":
        from ..encoders.dinov2 import DinoV2Encoder

        return DinoV2Encoder(device=device)
    raise ValueError(f"unknown encoder {name!r}; choose from {sorted(ENCODERS)}")


# ---------------------------------------------------------------------------- encoding


def load_benchmark_image(path: Path, bbox: BBox | None = None) -> Image.Image:
    """Decode to RGB with EXIF orientation applied, as the service (and the MSc's
    cv2.imread) does, then crop. Only Holidays has rotated images (190 of 1,491)."""
    with Image.open(path) as img:
        img.load()
        rgb = ImageOps.exif_transpose(img).convert("RGB")
    if bbox is not None:
        rgb = rgb.crop(bbox)  # float box, as the revisitop reference code does
    return rgb


def _cache_path(cache_dir: Path, encoder: str, role: str, keys: Sequence[str]) -> Path:
    digest = hashlib.sha256("\n".join([encoder, *keys]).encode()).hexdigest()[:16]
    return cache_dir / f"{encoder}-{role}-{digest}.npy"


def _cached(path: Path) -> tuple[Vectors, float] | None:
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists():
        return np.load(path), float(json.loads(meta.read_text())["seconds"])
    return None


def _store(path: Path, vectors: Vectors, seconds: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, vectors)
    tmp.replace(path)
    path.with_suffix(".json").write_text(json.dumps({"seconds": seconds, "rows": len(vectors)}))


def encode_images(
    encoder: ImageEncoder,
    items: Sequence[tuple[Path, BBox | None]],
    cache_dir: Path,
    role: str,
    *,
    batch_size: int = 32,
    workers: int = 4,
    log: Log = _stderr,
) -> tuple[Vectors, float]:
    """Encode images (decoding in a thread pool), caching the vectors on disk.
    Returns (vectors, encode seconds of the run that produced them)."""
    keys = [f"{p.name}|{b}" for p, b in items]
    path = _cache_path(cache_dir, encoder.name, role, keys)
    if (hit := _cached(path)) is not None:
        log(f"  {role}: {len(items)} vectors from cache")
        return hit
    start = time.perf_counter()
    chunks: list[Vectors] = []
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            images = list(pool.map(load_benchmark_image, *zip(*batch, strict=True)))
            chunks.append(encoder.encode_images(images))
            done = i + len(batch)
            if done % (batch_size * 20) < batch_size or done == len(items):
                rate = done / (time.perf_counter() - start)
                log(f"  {role}: {done}/{len(items)} images ({rate:.1f}/s)")
    vectors = np.concatenate(chunks) if chunks else np.empty((0, encoder.dim), np.float32)
    seconds = time.perf_counter() - start
    _store(path, vectors, seconds)
    return vectors, seconds


def encode_texts(
    encoder: TextEncoder, texts: Sequence[str], cache_dir: Path, role: str, log: Log = _stderr
) -> tuple[Vectors, float]:
    path = _cache_path(cache_dir, encoder.name, role, texts)
    if (hit := _cached(path)) is not None:
        log(f"  {role}: {len(texts)} vectors from cache")
        return hit
    start = time.perf_counter()
    vectors = encoder.encode_texts(list(texts))
    seconds = time.perf_counter() - start
    _store(path, vectors, seconds)
    return vectors, seconds


def rank(database: Vectors, queries: Vectors, k: int, metric: Metric) -> npt.NDArray[np.int64]:
    """Exact top-k with the same FAISS flat indexes the service uses."""
    index = (
        faiss.IndexFlatIP(database.shape[1])
        if metric == "ip"
        else faiss.IndexFlatL2(database.shape[1])
    )
    index.add(np.ascontiguousarray(database, dtype=np.float32))
    _, ids = index.search(np.ascontiguousarray(queries, dtype=np.float32), min(k, len(database)))
    return ids.astype(np.int64)


# ---------------------------------------------------------------------------- scoring


def _pct(value: float) -> float:
    return round(100.0 * value, 2)


def score_image_set(ds: ImageRetrievalSet, ranking: npt.NDArray[np.int64]) -> dict[str, float]:
    rows: list[list[int]] = ranking.tolist()
    aps = [average_precision(r, q.positives, q.junk) for r, q in zip(rows, ds.queries, strict=True)]
    scores = {"mAP": _pct(mean_ignoring_nan(aps))}
    if ds.name == "holidays":
        ndcg = [
            ndcg_at_k([i for i in r if i not in q.junk], q.positives, 10)
            for r, q in zip(rows, ds.queries, strict=True)
        ]
        scores["nDCG@10"] = _pct(mean_ignoring_nan(ndcg))
    else:
        for k in (1, 5, 10):
            mp = [
                revisitop_precision_at_k(r, q.positives, q.junk, k)
                for r, q in zip(rows, ds.queries, strict=True)
            ]
            scores[f"mP@{k}"] = _pct(mean_ignoring_nan(mp))
    return scores


def score_captions(
    ds: CaptionSet, t2i: npt.NDArray[np.int64], i2t: npt.NDArray[np.int64]
) -> dict[str, dict[str, float]]:
    captions_of: list[set[int]] = [set() for _ in ds.images]
    for c, img in enumerate(ds.caption_image):
        captions_of[img].add(c)
    t2i_rows: list[list[int]] = t2i.tolist()
    i2t_rows: list[list[int]] = i2t.tolist()
    out: dict[str, dict[str, float]] = {"text_to_image": {}, "image_to_text": {}}
    for k in (1, 5, 10):
        out["text_to_image"][f"R@{k}"] = _pct(
            float(
                np.mean([recall_at_k(r, {ds.caption_image[c]}, k) for c, r in enumerate(t2i_rows)])
            )
        )
        out["image_to_text"][f"R@{k}"] = _pct(
            float(np.mean([recall_at_k(r, captions_of[i], k) for i, r in enumerate(i2t_rows)]))
        )
    return out


# ---------------------------------------------------------------------------- records


def git_state(repo: Path) -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(  # noqa: S603 - fixed arguments, no shell
            ["git", *args],  # noqa: S607 - git from PATH, as a developer runs it
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def environment() -> dict[str, str]:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor(),
    }
    for pkg in (
        "numpy",
        "faiss-cpu",
        "torch",
        "torchvision",
        "open-clip-torch",
        "onnxruntime",
        "pillow",
    ):
        try:
            env[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return env


def write_record(results_dir: Path, record: dict[str, Any]) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{record['run_id']}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def run_benchmark(
    dataset: DatasetName,
    encoder_name: str,
    *,
    data_root: Path,
    results_dir: Path,
    cache_dir: Path,
    repo: Path,
    device: str = "cpu",
    encoder: ImageEncoder | None = None,
    log: Log = _stderr,
) -> Path:
    """Evaluate one encoder on one dataset (all of its protocols) and write the record."""
    spec = ENCODERS.get(encoder_name) or EncoderSpec(encoder_name, "ip", "custom")
    enc = encoder or make_encoder(encoder_name, device)
    root = data_root / dataset
    cache = cache_dir / dataset
    created = datetime.now(UTC)
    log(f"{dataset} with {enc.name}")
    timings: dict[str, float] = {}
    results: dict[str, dict[str, float]]

    if dataset in CAPTION_DATASETS:
        if not isinstance(enc, TextEncoder):
            raise ValueError(f"{enc.name} cannot encode text; {dataset} needs a text encoder")
        ds = load_coco5k(root)
        img, timings["encode_images_s"] = encode_images(
            enc, [(p, None) for p in ds.images], cache, "images", log=log
        )
        txt, timings["encode_texts_s"] = encode_texts(enc, ds.captions, cache, "captions", log)
        start = time.perf_counter()
        results = score_captions(
            ds, rank(img, txt, 10, spec.metric), rank(txt, img, 10, spec.metric)
        )
        timings["search_and_score_s"] = time.perf_counter() - start
        sizes = {"images": len(ds.images), "captions": len(ds.captions)}
        protocol = "karpathy-test-5k, first 5 captions per image"
    else:
        sets = (
            [load_holidays(root)]
            if dataset == "holidays"
            else [load_revisitop(root, dataset, p) for p in ("medium", "hard")]
        )
        first = sets[0]
        db, timings["encode_database_s"] = encode_images(
            enc, [(p, None) for p in first.database], cache, "database", log=log
        )
        qv, timings["encode_queries_s"] = encode_images(
            enc, [(q.image, q.bbox) for q in first.queries], cache, "queries", log=log
        )
        start = time.perf_counter()
        ranking = rank(db, qv, len(first.database), spec.metric)
        results = {s.protocol: score_image_set(s, ranking) for s in sets}
        timings["search_and_score_s"] = time.perf_counter() - start
        sizes = {"database": len(first.database), "queries": len(first.queries)}
        protocol = "reference protocol" + (
            ", query crops" if dataset != "holidays" else ", query as junk"
        )

    record: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "run_id": f"{created:%Y%m%dT%H%M%SZ}-{dataset}-{enc.name}",
        "created": created.isoformat(timespec="seconds"),
        "dataset": dataset,
        "protocol": protocol,
        "sizes": sizes,
        "encoder": {"name": enc.name, "dim": enc.dim, "description": spec.description},
        "index": {"kind": "faiss-flat", "metric": spec.metric, "exact": True},
        "results": results,
        "timings": {k: round(v, 2) for k, v in timings.items()},
        "git": git_state(repo),
        "environment": environment(),
    }
    path = write_record(results_dir, record)
    log(f"  -> {path.name}: {json.dumps(results)}")
    return path


def run_composed(
    encoder_name: str,
    *,
    data_root: Path,
    results_dir: Path,
    cache_dir: Path,
    repo: Path,
    device: str = "cpu",
    log: Log = _stderr,
) -> Path:
    """Evaluate combined image + text queries (see `composed.py`) and write the record."""
    from .composed import ComposedVectors, composed_queries, evaluate_composed

    spec = ENCODERS[encoder_name]
    enc = make_encoder(encoder_name, device)
    if not isinstance(enc, TextEncoder):
        raise ValueError(f"{enc.name} cannot encode text")
    created = datetime.now(UTC)
    ds = load_coco5k(data_root / "coco5k")
    queries = composed_queries(ds)
    images, _ = encode_images(
        enc, [(p, None) for p in ds.images], cache_dir / "coco5k", "images", log=log
    )

    def texts(values: set[str]) -> dict[str, npt.NDArray[np.float32]]:
        ordered = sorted(values)
        return dict(zip(ordered, enc.encode_texts(ordered), strict=True))

    vectors = ComposedVectors(
        images, texts({q.setting for q in queries}), texts({q.described for q in queries})
    )
    results, weight, sweep = evaluate_composed(queries, vectors)
    record: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "run_id": f"{created:%Y%m%dT%H%M%SZ}-coco5k-composed-{enc.name}",
        "created": created.isoformat(timespec="seconds"),
        "dataset": "coco5k-composed",
        "protocol": f"photo + short text, relevance from captions, text weight {weight} "
        "chosen on the dev half and scored on the test half",
        "sizes": {
            "images": len(ds.images),
            "dev queries": sum(q.split == "dev" for q in queries),
            "test queries": sum(q.split == "test" for q in queries),
        },
        "encoder": {"name": enc.name, "dim": enc.dim, "description": spec.description},
        "index": {"kind": "faiss-flat", "metric": spec.metric, "exact": True},
        "results": results,
        "text_weight": weight,
        "dev_map_by_text_weight": sweep,
        "git": git_state(repo),
        "environment": environment(),
    }
    path = write_record(results_dir, record)
    log(f"  -> {path.name}: {json.dumps(results)}")
    return path
