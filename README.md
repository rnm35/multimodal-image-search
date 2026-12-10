# Multimodal Image Search

Search a photo collection by example image, by natural-language description, or by
dominant colour. One SigLIP 2 ViT-B/16 model embeds both images and text, so both kinds of
search share one exact FAISS inner-product index with stable ids. Colour filters are applied
inside the index search, not after it.

This is a rebuild of my MSc project (the original is kept at the git tag `msc-final`).
The rebuild is going in phases: Phase 1 (this state) fixes correctness and security and
adds tests. Later phases add measured retrieval evaluation, approximate indexes, a React
front end and an AWS deployment.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run imgsearch export-onnx                # once: download SigLIP 2 and convert it
uv run imgsearch ingest path/to/images      # decode, dedupe, embed, thumbnail, index
uv run imgsearch serve                      # http://127.0.0.1:8000  (API docs at /docs)
```

`export-onnx` downloads the SigLIP 2 weights (~1.5 GB, pinned by SHA-256). Searches then run on
ONNX Runtime, without PyTorch. Ingest can be resumed: re-running it skips images already indexed and backfills any missing vectors.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/search/image` | multipart `image` (JPEG/PNG/WebP), optional `k`, `colour` |
| `GET` | `/api/v1/search/text?q=&k=&colour=` | text-to-image search |
| `POST` | `/api/v1/search/combined` | photo plus text ("like this, but on a beach"): `image`, `q`, optional `text_weight`, `k`, `colour` |
| `GET` | `/api/v1/search/colour?colour=&k=` | browse by dominant colour |
| `GET` | `/api/v1/images/{id}` | one image's metadata |
| `GET` | `/healthz`, `/readyz` | liveness, readiness (corpus size, encoder names) |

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

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run pyright                 # strict mode
uv run pytest                  # fast suite: deterministic fake encoders, no downloads
uv run pytest -m models        # real model checks (~3 GB download on first run)
```

The fast suite includes a regression test for each defect found in the MSc version:

- the index was reloaded or rebuilt on every query;
- text search read every embedding from disk per query;
- the index and the metadata drifted apart through file-name collisions;
- captions were dropped from search results;
- scores were not comparable;
- query images were saved into a public folder;
- the server ran in debug mode and leaked exception messages.

## Repository layout

```
src/imgsearch/   library: encoders, index, metadata, colours, ingest, search service
apps/api/        FastAPI app and a minimal temporary UI
tests/           pytest suite
docker/          API container image (AWS Lambda via the Lambda Web Adapter)
infra/           Terraform: bootstrap (state, GitHub OIDC) and the deploy spike
tools/           one-off scripts (reproducing the MSc defects)
```

## Licence

MIT
