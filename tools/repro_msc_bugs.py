"""Reproduce MSc bugs 1-5 against a scratch copy of the original code (msc-final).

Run with the MSc venv: python repro_legacy.py <copy>/code
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
code = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(code / "backend"))

import faiss
import numpy as np

counts = {"read_index": 0, "np_load": 0, "build": 0}
_orig_read, _orig_load = faiss.read_index, np.load


def read_index(*a, **k):
    counts["read_index"] += 1
    return _orig_read(*a, **k)


def np_load(*a, **k):
    counts["np_load"] += 1
    return _orig_load(*a, **k)


faiss.read_index = read_index
np.load = np_load

from models import build_faiss_index as bfi
from models import search

_orig_build = bfi.build_and_save_index


def build():
    counts["build"] += 1
    return _orig_build()


bfi.build_and_save_index = build

data = code / "data"
emb_dir = data / "faiss_index"
mapping = json.loads((emb_dir / "index_mapping.json").read_text())
files = sorted(p.name for p in emb_dir.glob("*.npy"))
import sqlite3

db = sqlite3.connect(data / "image_metadata.db")
print("== Bug 3: counts and collisions")
print(
    f"  .npy files: {len(files)}, mapped vectors: {len(mapping)}, DB rows: {db.execute('select count(*) from images').fetchone()[0]}"
)
by_num = {}
for f in files:
    try:
        by_num.setdefault(int(Path(f).stem), []).append(f)
    except ValueError:
        pass
print("  numeric collisions:", {k: v for k, v in by_num.items() if len(v) > 1})

# Use an indexed embedding as the query: avoid image decoding differences by
# stubbing feature extraction with the stored vector.
query_name = mapping["5"]
query_vec = _orig_load(emb_dir / query_name)
search.extract_features = lambda _path: query_vec

print("== Bug 1: index work per query")
for i in range(3):
    t = time.perf_counter()
    res = search.search_similar_images("unused.jpg", top_k=5)
    print(
        f"  query {i + 1}: read_index calls so far={counts['read_index']}, builds={counts['build']}, {1000 * (time.perf_counter() - t):.1f} ms"
    )
os.utime(emb_dir / files[0], None)  # an embedding file newer than the index
search.search_similar_images("unused.jpg", top_k=5)
print(f"  after touching one .npy file: builds={counts['build']} (full rebuild inside the request)")

print("== Bug 3b: metadata lookup returns the wrong image")
s = search.ImageSearcher()
wrong = 0
examples = []
for idx_str, emb_file in mapping.items():
    meta = s._get_image_metadata(int(idx_str))
    stem = Path(emb_file).stem
    got = Path(meta["filename"]).stem if meta else None
    if got != stem:
        wrong += 1
        if len(examples) < 5:
            examples.append((idx_str, emb_file, meta["filename"] if meta else None))
print(f"  {wrong}/{len(mapping)} vectors map to metadata of a different file; e.g. {examples}")

print("== Bug 5: similarity scores")
for r in res:
    print(f"  rank {r['rank']}: {r['filename']:>22} score={r['similarity_score']:.4f}")

print("== Bug 4: /api/search blanks captions")
src = (code / "backend" / "api" / "routes.py").read_text()
print("  route sets auto_caption to '' :", "result['auto_caption'] = \"\"" in src)
captioned = [r for r in res if r.get("auto_caption")]
print(
    f"  searcher returned {len(captioned)}/{len(res)} results with a caption before the route overwrites them"
)

print("== Bug 2: text search loads every embedding file per query")
from models import text_search

tts = object.__new__(text_search.TextToImageSearcher)
tts.db_path = str(data / "image_metadata.db")
tts.encode_text = lambda q: _orig_load(next((data / "clip_embeddings").glob("*.npy")))
# DB stores absolute paths from the original machine; point them at the copy.
rows = db.execute(
    "select id, clip_embedding_path from images where clip_embedding_path is not null"
).fetchall()
for rid, p in rows:
    db.execute(
        "update images set clip_embedding_path=? where id=?",
        (str(data / "clip_embeddings" / Path(p.replace("\\", "/")).name), rid),
    )
db.commit()
before = counts["np_load"]
tts.search_by_text("a dog on a beach", top_k=10)
print(
    f"  one text query -> {counts['np_load'] - before} np.load calls ({len(rows)} images with CLIP embeddings)"
)
