# API and design notes

The HTTP endpoints, and the decisions behind the service. Part of the
[project documentation](../README.md#documentation).

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/search/image` | multipart `image` (JPEG/PNG/WebP), optional `k`, `colour`, `category` |
| `GET` | `/api/v1/search/text?q=&k=&colour=&category=&hybrid=&understand=` | text-to-image search; `hybrid=true` also matches the photos' Open Images labels (BM25); `understand=true` rewrites the query with an LLM first (when configured) |
| `POST` | `/api/v1/agent` | one turn of a conversational search: JSON `messages` (the conversation so far, with the photo ids shown after each reply) in, a short reply and the photos to show out (when configured) |
| `GET` | `/api/v1/ask?q=` | a question about the collection ("what kinds of dogs appear in beach photos?"), answered from the photos a search for it finds, each claim citing the photos that show it (when configured) |
| `POST` | `/api/v1/search/combined` | photo plus text ("like this, but on a beach"): `image`, `q`, optional `text_weight`, `k`, `colour`, `category` |
| `GET` | `/api/v1/search/colour?colour=&k=` | browse by dominant colour |
| `GET` | `/api/v1/search/category?category=&k=` | browse a category, best matches first |
| `GET` | `/api/v1/categories` | the categories, their prompts, thresholds and sizes |
| `GET` | `/api/v1/gallery?after=&limit=&colour=&category=&licence=` | every image in id order, a page at a time (`next_cursor` is the next `after`) |
| `POST` | `/api/v1/caption` | describe an uploaded photo in a sentence (BLIP): multipart `image`, optional `beams` (1-5, default 5) |
| `GET` | `/api/v1/stats` | collection statistics: counts by category, colour, licence and shape, and what the bulk build dropped |
| `GET` | `/api/v1/images/{id}` | one image's metadata |
| `GET` | `/healthz`, `/readyz` | liveness, readiness (corpus size, encoder names, index versions) |

Every error has the same shape, `{"error": {"code": "...", "message": "..."}}`.
Unexpected errors return a generic 500 and are logged with the request id
(`x-request-id`). Responses include per-stage timings (`encode`, `search`, `metadata`).

## Design notes

- **Load once, search in memory.** Models and indexes load in the FastAPI lifespan. A
  query runs one forward pass and one in-memory search, with no disk reads.
- **One id per image.** SQLite assigns the id; every FAISS index is an `IndexIDMap2`
  keyed by that id. At startup the service refuses to run if any index and the metadata
  hold different id sets.
- **Cosine scores.** Every encoder returns L2-normalised float32 vectors, so inner
  product equals cosine similarity and scores can be compared across queries.
- **Untrusted uploads.** Uploads are decoded in memory and never written to disk. The
  service enforces a byte limit, checks the pixel count before decoding (decompression
  bombs), accepts only allowlisted formats (whatever the file extension says) and applies
  EXIF orientation.
- **Idempotent ingest.** Files are deduplicated by SHA-256. Index and thumbnail writes
  are atomic (`os.replace`), so a crash mid-run leaves a state the next run can repair.
- **Versioned indexes.** Every index build is a new, never-modified version folder; a
  `CURRENT` pointer file, replaced atomically, says which one is live. With
  `IMGSEARCH_INDEX_POLL_SECONDS` set, the service checks the pointer, loads the new version
  beside the old one, checks it against the metadata and switches in one assignment. A query
  in flight finishes on the version it started with. A half-finished update (the index and
  the metadata disagree) is not picked up, and the old version keeps serving.
