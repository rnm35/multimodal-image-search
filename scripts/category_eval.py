"""Set and measure the zero-shot category thresholds against Open Images' human labels.

uv run python scripts/category_eval.py fetch data/train1m data/openimages/labels/train1m.csv
uv run python scripts/category_eval.py fetch data/train1m \\
    data/openimages/labels/train1m-all.csv --all-classes
uv run python scripts/category_eval.py evaluate data/train1m data/openimages/labels/train1m.csv \\
    eval/categories/train1m.json --version <full-precision index version>

`fetch` streams Google's human-verified image labels for the training set (2.7 GB) and
keeps only the rows for photos in the corpus and classes behind the categories, so only a
few MB reach the disk (with `--all-classes`, every class: the label search, `imgsearch
labels join`, needs them all). `evaluate` scores every labelled photo against each category's
prompt (cosine, from the stored vectors), picks each category's threshold on one half of
the photos and reports how it does on the other half.

Open Images labels are verified, not exhaustive: a class is marked present (1) or absent
(0) only on photos where someone checked it, mostly where a classifier had suggested it.
So the checked photos are mostly positives (up to 96% for "person") and the absent ones
are hard negatives. On such a set the F1-best threshold is "label everything", so the
threshold maximises recall minus false-positive rate instead (Youden's J), which does not
depend on how common positives are. Precision on the checked photos is flattered by the
positive share; the false-positive rate on the verified negatives and the share of the
whole corpus each category claims are the checks that matter.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sqlite3
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from imgsearch.categories import CATEGORIES
from imgsearch.config import Settings, make_encoders
from imgsearch.corpus import CorpusPaths
from imgsearch.index import live_vectors

LABELS_URL = (
    "https://storage.googleapis.com/openimages/v7/oidv7-train-annotations-human-imagelabels.csv"
)

# Open Images classes behind each category: present if any is marked present.
CLASSES: dict[str, list[str]] = {
    "person": ["/m/01g317"],
    "portrait": ["/m/01dv4h"],
    "animal": ["/m/0jbk"],
    "dog": ["/m/0bt9lr"],
    "cat": ["/m/01yrx"],
    "bird": ["/m/015p6"],
    "vehicle": ["/m/07yv9"],
    "car": ["/m/0k4j"],
    "nature": ["/m/05h0n"],
    "landscape": ["/m/025s3q0", "/m/03d28y3"],
    "mountain": ["/m/09d_r"],
    "ocean": ["/m/05kq4", "/m/06npx"],
    "tree": ["/m/07j7r"],
    "flower": ["/m/0c9ph5"],
    "sunset": ["/m/01b2w5"],
    "food": ["/m/02wbm"],
    "building": ["/m/0cgh4"],
    "city": ["/m/01n32"],
    "art": ["/m/0jjw", "/m/05qdh"],
    "sports": ["/m/06ntj"],
    "technology": ["/m/07c1v", "/m/0bs7_0t"],
}


def log(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def corpus_photos(corpus: Path) -> dict[str, int]:
    """Open Images id -> corpus id (filenames are `<Open Images id>.jpg`)."""
    db = sqlite3.connect(f"file:{corpus / 'metadata.sqlite'}?mode=ro", uri=True)
    return {
        name.removesuffix(".jpg"): id_
        for id_, name in db.execute("SELECT id, filename FROM images")
    }


def fetch(corpus: Path, out: Path, all_classes: bool = False) -> None:
    photos = corpus_photos(corpus)
    wanted = {mid for mids in CLASSES.values() for mid in mids}
    if set(CLASSES) != set(CATEGORIES):
        raise SystemExit("CLASSES and CATEGORIES list different categories")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    rows = kept = 0
    with urllib.request.urlopen(LABELS_URL, timeout=60) as response, tmp.open("w", newline="") as f:
        reader = csv.reader(io.TextIOWrapper(response, encoding="utf-8"))
        header = next(reader)  # ImageID, Source, LabelName, Confidence
        writer = csv.writer(f)
        writer.writerow(header)
        for row in reader:
            rows += 1
            if row[0] in photos and (all_classes or row[2] in wanted):
                writer.writerow(row)
                kept += 1
            if rows % 5_000_000 == 0:
                log(f"{rows:,} rows read, {kept:,} kept")
    tmp.replace(out)
    log(f"done: {rows:,} rows read, {kept:,} kept in {out}")


def load_truth(corpus: Path, labels: Path) -> dict[str, dict[int, bool]]:
    """Per category: corpus id -> present, for photos where its classes were checked."""
    photos = corpus_photos(corpus)
    category_of: dict[str, list[str]] = defaultdict(list)
    for category, mids in CLASSES.items():
        for mid in mids:
            category_of[mid].append(category)
    truth: dict[str, dict[int, bool]] = {c: {} for c in CLASSES}
    with labels.open(newline="") as f:
        for row in csv.DictReader(f):
            present = float(row["Confidence"]) >= 0.5
            id_ = photos[row["ImageID"]]
            for category in category_of[row["LabelName"]]:
                truth[category][id_] = truth[category].get(id_, False) or present
    return truth


def best_threshold(p: npt.NDArray[np.float32], y: npt.NDArray[np.bool_]) -> float:
    """The cosine that maximises recall minus false-positive rate (Youden's J)."""
    order = np.argsort(-p, kind="stable")
    tpr = np.cumsum(y[order]) / max(int(y.sum()), 1)
    fpr = np.cumsum(~y[order]) / max(int((~y).sum()), 1)
    return float(p[order][int(np.argmax(tpr - fpr))])


def scores_at(p: npt.NDArray[np.float32], y: npt.NDArray[np.bool_], t: float) -> dict[str, float]:
    chosen = p >= t
    tp = int((chosen & y).sum())
    return {
        "recall": round(tp / max(int(y.sum()), 1), 4),
        "false_positive_rate": round(int((chosen & ~y).sum()) / max(int((~y).sum()), 1), 4),
        "precision_on_checked": round(tp / max(int(chosen.sum()), 1), 4),
    }


def average_precision(p: npt.NDArray[np.float32], y: npt.NDArray[np.bool_]) -> float:
    order = np.argsort(-p, kind="stable")
    hits = np.cumsum(y[order])
    precision = hits / np.arange(1, len(p) + 1)
    return float((precision * y[order]).sum() / max(int(y.sum()), 1))


def evaluate(corpus: Path, labels: Path, out: Path, version: str | None) -> None:
    truth = load_truth(corpus, labels)
    _, encoder = make_encoders(Settings())
    paths = CorpusPaths(corpus)
    store = paths.index_store(encoder.name)
    ids, vectors = live_vectors(store.load(version))
    row_of = np.full(int(ids.max()) + 1, -1, dtype=np.int64)
    row_of[ids] = np.arange(len(ids))
    names = list(CATEGORIES)
    prompts = encoder.encode_texts([CATEGORIES[n] for n in names])
    everything = vectors @ prompts.T  # every image against every prompt
    rng = np.random.default_rng(0)
    results: dict[str, Any] = {}
    for i, name in enumerate(names):
        checked = np.array(sorted(truth[name]), dtype=np.int64)
        checked = checked[row_of[checked] >= 0]
        y = np.array([truth[name][int(c)] for c in checked], dtype=np.bool_)
        p = everything[row_of[checked], i]
        calibrate = rng.random(len(checked)) < 0.5
        threshold = best_threshold(p[calibrate], y[calibrate])
        test = ~calibrate
        results[name] = {
            "prompt": CATEGORIES[name],
            "classes": CLASSES[name],
            "checked_photos": len(checked),
            "present": int(y.sum()),
            "threshold": round(threshold, 4),
            "share_of_corpus": round(float((everything[:, i] >= threshold).mean()), 4),
            "test": {
                **scores_at(p[test], y[test], threshold),
                "average_precision": round(average_precision(p[test], y[test]), 4),
                "photos": int(test.sum()),
                "present": int(y[test].sum()),
            },
        }
        r = results[name]
        log(f"{name:11s} cos {threshold:.4f} corpus {r['share_of_corpus']:.3f} {r['test']}")
    report = {
        "corpus": str(corpus),
        "encoder": encoder.name,
        "labels": LABELS_URL,
        "split": "per category, half the checked photos set the threshold, half test it",
        "threshold_rule": "maximise recall minus false-positive rate (Youden's J)",
        "categories": results,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("corpus", type=Path)
    f.add_argument("out", type=Path)
    f.add_argument("--all-classes", action="store_true", help="keep every class")
    e = sub.add_parser("evaluate")
    e.add_argument("corpus", type=Path)
    e.add_argument("labels", type=Path)
    e.add_argument("out", type=Path)
    e.add_argument("--version", help="index version with full-precision vectors")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.corpus, args.out, args.all_classes)
    else:
        evaluate(args.corpus, args.labels, args.out, args.version)


if __name__ == "__main__":
    main()
