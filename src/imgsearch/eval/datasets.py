"""Benchmark datasets, loaded from directories prepared by `imgsearch.eval.download`.

Layouts (under the eval data root, default `data/eval/`):

    coco5k/dataset_coco.json, coco5k/images/COCO_val2014_*.jpg
    holidays/jpg/*.jpg
    roxford5k/gnd_roxford5k.pkl, roxford5k/jpg/*.jpg
    rparis6k/gnd_rparis6k.pkl,  rparis6k/jpg/*.jpg
"""

from __future__ import annotations

import io
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .metrics import Protocol, revisitop_split

BBox = tuple[float, float, float, float]
DatasetName = Literal["coco5k", "holidays", "roxford5k", "rparis6k"]
IMAGE_DATASETS: tuple[DatasetName, ...] = ("holidays", "roxford5k", "rparis6k")
CAPTION_DATASETS: tuple[DatasetName, ...] = ("coco5k",)
CAPTIONS_PER_IMAGE = 5


@dataclass(frozen=True)
class RetrievalQuery:
    image: Path
    positives: frozenset[int]  # indexes into the database list
    junk: frozenset[int]
    bbox: BBox | None = None  # crop (x1, y1, x2, y2) applied to the query image


@dataclass(frozen=True)
class ImageRetrievalSet:
    """Image-to-image retrieval: rank the whole database for each query."""

    name: str
    protocol: str
    database: list[Path]
    queries: list[RetrievalQuery]


@dataclass(frozen=True)
class CaptionSet:
    """Text-image retrieval: images and their captions (caption i describes
    images[caption_image[i]])."""

    name: str
    images: list[Path]
    captions: list[str]
    caption_image: list[int]


class _NoGlobalsUnpickler(pickle.Unpickler):
    """The revisitop ground truth ships as a pickle. Unpickling can run arbitrary code,
    so only plain containers and scalars are allowed: any class or function reference
    is refused before it can be called."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a data file")


def load_plain_pickle(path: Path) -> Any:
    return _NoGlobalsUnpickler(io.BytesIO(path.read_bytes())).load()


def load_holidays(root: Path) -> ImageRetrievalSet:
    """INRIA Holidays: 1,491 images in 500 groups. Images `NNNN00.jpg` are the queries;
    the rest of a group (same id // 100) are its positives. The query itself stays in the
    database and is treated as junk, as in the reference `holidays_map.py`."""
    files = sorted((root / "jpg").glob("*.jpg"), key=lambda p: int(p.stem))
    if not files:
        raise FileNotFoundError(f"no Holidays images in {root / 'jpg'}")
    groups: dict[int, list[int]] = {}
    for i, path in enumerate(files):
        groups.setdefault(int(path.stem) // 100, []).append(i)
    queries: list[RetrievalQuery] = []
    for i, path in enumerate(files):
        if int(path.stem) % 100 == 0:
            members = groups[int(path.stem) // 100]
            queries.append(
                RetrievalQuery(
                    image=path,
                    positives=frozenset(m for m in members if m != i),
                    junk=frozenset({i}),
                )
            )
    return ImageRetrievalSet("holidays", "standard", files, queries)


def load_revisitop(root: Path, name: str, protocol: Protocol) -> ImageRetrievalSet:
    """Revisited Oxford / Paris with the standard query crops (no 1M distractors)."""
    gnd = load_plain_pickle(root / f"gnd_{name}.pkl")
    imlist: list[str] = list(gnd["imlist"])
    qimlist: list[str] = list(gnd["qimlist"])
    database = [root / "jpg" / f"{n}.jpg" for n in imlist]
    queries: list[RetrievalQuery] = []
    for qname, g in zip(qimlist, gnd["gnd"], strict=True):
        positives, junk = revisitop_split(g["easy"], g["hard"], g["junk"], protocol)
        x1, y1, x2, y2 = (float(v) for v in g["bbx"])
        queries.append(
            RetrievalQuery(
                image=root / "jpg" / f"{qname}.jpg",
                positives=frozenset(positives),
                junk=frozenset(junk),
                bbox=(x1, y1, x2, y2),
            )
        )
    return ImageRetrievalSet(name, protocol, database, queries)


def load_coco5k(root: Path) -> CaptionSet:
    """COCO Karpathy test split: 5,000 images, the first 5 captions of each (25,000)."""
    data = json.loads((root / "dataset_coco.json").read_text(encoding="utf-8"))
    images: list[Path] = []
    captions: list[str] = []
    caption_image: list[int] = []
    for entry in data["images"]:
        if entry["split"] != "test":
            continue
        idx = len(images)
        images.append(root / "images" / entry["filename"])
        for sentence in entry["sentences"][:CAPTIONS_PER_IMAGE]:
            captions.append(str(sentence["raw"]).strip())
            caption_image.append(idx)
    return CaptionSet("coco5k", images, captions, caption_image)
