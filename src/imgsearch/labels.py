"""Keyword search over Open Images' human-verified labels: BM25 in SQLite FTS5.

`labels.sqlite` sits beside the metadata (it is optional, like `categories.npz`). It holds
each photo's labels as one short document, rowid = image id, in an FTS5 table with the
Porter stemmer ("dogs" finds "Dog"). Only labels a person marked present are used; Open
Images also has labels a person marked absent, and machine-generated ones, which are not.

A query is split into words and the words are ORed: a sentence would almost never match
every word, since a photo has only a few labels. Common English words are dropped first.
BM25 then ranks the photos by how many query words their labels contain, weighting rare
labels above common ones (a photo labelled "Dachshund" over one labelled "Dog").

The time a query takes grows with the number of photos its words label: "person" labels
47% of the collection, and a sentence with "person", "tree" and "sky" took 0.4 s. So the
rarest words are kept until together they label MAX_POSTINGS photos, and the rest are
dropped. A word that common says little to BM25 anyway (its weight falls towards zero),
and the vector search ranks such photos better.

Built from Google's CSVs with `imgsearch labels join`; the service loads it if present.
"""

from __future__ import annotations

import csv
import re
import sqlite3
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .index import IdArray, IdFilter
from .metadata import MetadataStore

# Generic English stopwords (not tuned on any query set).
STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers herself him himself his how i if in into is it
    its itself just me more most my myself no nor not of off on once only or other our ours
    ourselves out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up very was we were
    what when where which while who whom why will with would you your yours yourself
    yourselves""".split()  # noqa: SIM905 - easier to read as text
)
_WORD = re.compile(r"[a-z0-9]+")
# Most words a query may look up, so a pasted paragraph costs no more than a sentence.
MAX_TERMS = 32
# Most photos the kept words may label between them (see above).
MAX_POSTINGS = 50_000

SCHEMA = """
CREATE TABLE labels (
    id    INTEGER NOT NULL,
    label TEXT    NOT NULL,
    PRIMARY KEY (id, label)
) WITHOUT ROWID;
CREATE VIRTUAL TABLE label_text USING fts5(text, tokenize = 'porter unicode61');
CREATE TABLE info (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def query_terms(text: str) -> list[str]:
    """The words of `text` a label search looks for: lower case, no stopwords, no repeats."""
    seen: dict[str, None] = {}
    for word in _WORD.findall(text.lower()):
        if word not in STOPWORDS and len(word) > 1:
            seen.setdefault(word, None)
    return list(seen)[:MAX_TERMS]


def _match_expression(terms: Sequence[str]) -> str:
    # Each word quoted, so FTS5 operators in the query (AND, NEAR, *) are plain words.
    return " OR ".join(f'"{t}"' for t in terms)


@dataclass(frozen=True)
class LabelHits:
    ids: IdArray
    scores: np.ndarray  # BM25, higher is better
    terms: list[str]


class LabelIndex:
    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"label index not found: {path}")
        self.path = path
        self._uri = f"{path.resolve().as_uri()}?mode=ro&immutable=1"
        with self._connect() as conn:
            info = dict(conn.execute("SELECT key, value FROM info").fetchall())
        self.source = info.get("source", "")
        self.photos = int(info.get("photos", 0))
        self._postings: dict[str, int] = {}  # word -> photos it labels (the file never changes)

    def postings(self, terms: Sequence[str]) -> dict[str, int]:
        """How many photos each word labels (stemmed, as the search matches it)."""
        missing = [t for t in terms if t not in self._postings]
        if missing:
            conn = self._connect()
            try:
                for term in missing:
                    (count,) = conn.execute(
                        "SELECT count(*) FROM label_text WHERE label_text MATCH ?",
                        (_match_expression([term]),),
                    ).fetchone()
                    self._postings[term] = int(count)
            finally:
                conn.close()
        return {t: self._postings[t] for t in terms}

    def usable_terms(self, text: str) -> list[str]:
        """The query words a search looks up: the rarest first, within MAX_POSTINGS."""
        counts = self.postings(query_terms(text))
        kept: list[str] = []
        total = 0
        for term in sorted(counts, key=lambda t: counts[t]):
            if counts[term] == 0:
                continue
            if total + counts[term] > MAX_POSTINGS:
                break
            kept.append(term)
            total += counts[term]
        return kept

    def _connect(self) -> sqlite3.Connection:
        # One short-lived connection per call: safe from request threads.
        return sqlite3.connect(self._uri, uri=True)

    def search(self, text: str, k: int, allowed: IdFilter | None = None) -> LabelHits:
        """The `k` photos whose labels best match `text` (BM25), among `allowed` if given."""
        terms = self.usable_terms(text)
        if not terms or k <= 0:
            return LabelHits(np.empty(0, np.int64), np.empty(0, np.float32), terms)
        # With a filter, read further down the ranking, then keep the allowed photos.
        limit = k if allowed is None else max(k * 20, 2000)
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT rowid, bm25(label_text) FROM label_text WHERE label_text MATCH ? "
                "ORDER BY bm25(label_text) LIMIT ?",
                (_match_expression(terms), limit),
            ).fetchall()
        finally:
            conn.close()
        ids = np.fromiter((r[0] for r in rows), np.int64, len(rows))
        # FTS5's bm25() is negated (lower is better); flip it so higher is better.
        scores = np.fromiter((-r[1] for r in rows), np.float32, len(rows))
        if allowed is not None:
            keep = allowed.contains(ids)
            ids, scores = ids[keep], scores[keep]
        return LabelHits(ids[:k], scores[:k], terms)

    def labels_of(self, ids: Sequence[int]) -> dict[int, list[str]]:
        if not ids:
            return {}
        out: dict[int, list[str]] = defaultdict(list)
        conn = self._connect()
        try:
            for start in range(0, len(ids), 900):
                chunk = list(ids[start : start + 900])
                marks = ",".join("?" * len(chunk))
                for id_, label in conn.execute(
                    f"SELECT id, label FROM labels WHERE id IN ({marks}) ORDER BY id, label",  # noqa: S608
                    chunk,
                ):
                    out[id_].append(label)
        finally:
            conn.close()
        return dict(out)


def read_class_names(path: Path) -> dict[str, str]:
    """Open Images class id (`/m/...`) -> display name."""
    with path.open(newline="", encoding="utf-8") as f:
        return {row["LabelName"]: row["DisplayName"] for row in csv.DictReader(f)}


def read_present_labels(
    path: Path, photo_ids: dict[str, int], names: dict[str, str]
) -> dict[int, set[str]]:
    """Corpus id -> display names a person marked present, from Google's human-verified
    image-label CSV (ImageID, Source, LabelName, Confidence)."""
    labels: dict[int, set[str]] = defaultdict(set)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for image_id, _source, label, confidence in reader:
            id_ = photo_ids.get(image_id)
            name = names.get(label)
            if id_ is not None and name is not None and float(confidence) == 1.0:
                labels[id_].add(name)
    return labels


def build_label_index(
    out: Path, labels: dict[int, set[str]], source: str, batch: int = 50_000
) -> dict[str, int | float]:
    """Write `labels` (corpus id -> display names) to a new label index at `out`."""
    started = time.perf_counter()
    tmp = out.with_name(out.name + ".tmp")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    try:
        conn.executescript(SCHEMA)
        ids = sorted(labels)
        for start in range(0, len(ids), batch):
            chunk = ids[start : start + batch]
            conn.executemany(
                "INSERT INTO labels (id, label) VALUES (?, ?)",
                ((i, name) for i in chunk for name in sorted(labels[i])),
            )
            conn.executemany(
                "INSERT INTO label_text (rowid, text) VALUES (?, ?)",
                ((i, " . ".join(sorted(labels[i]))) for i in chunk),
            )
        total = sum(len(v) for v in labels.values())
        conn.executemany(
            "INSERT INTO info (key, value) VALUES (?, ?)",
            [("source", source), ("photos", str(len(ids))), ("labels", str(total))],
        )
        conn.execute("INSERT INTO label_text (label_text) VALUES ('optimize')")
        conn.commit()
        conn.execute("VACUUM")
    finally:
        conn.close()
    tmp.replace(out)
    return {
        "photos": len(labels),
        "labels": sum(len(v) for v in labels.values()),
        "classes": len({n for v in labels.values() for n in v}),
        "seconds": round(time.perf_counter() - started, 1),
        "bytes": out.stat().st_size,
    }


def photo_ids(store: MetadataStore) -> dict[str, int]:
    """Open Images id -> corpus id (corpus filenames are `<Open Images id>.jpg`)."""
    return {Path(filename).stem: id_ for id_, filename in store.filenames()}
