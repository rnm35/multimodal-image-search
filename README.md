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

## Approximate search at 200,000 images

The service still uses exact search. To choose an approximate index, I embedded the first
200,000 Open Images V7 training photos (198,151 after removing 1,829 flagged as unsafe and
20 duplicates). I then held out 5,000 of those photos as queries and added 5,000 COCO captions
as text queries. Exact search over the remaining 193,151 vectors gives the right answers. Each
FAISS index was swept over its main search setting:

![Recall@10 against latency for each index type](docs/ann-200k.svg)

| Index (setting) | Recall@10 (all) | Photos | Captions | p50 latency | p99 latency | Size |
|---|---|---|---|---|---|---|
| Exact (`IndexFlatIP`) | 1.000 | 1.000 | 1.000 | 25.2 ms | 29.0 ms | 593 MB |
| **HNSW, M=32, efSearch=128** | **0.980** | 0.997 | 0.963 | **0.55 ms** | 0.83 ms | 646 MB |
| HNSW, M=32, efSearch=256 | 0.991 | 0.999 | 0.982 | 1.02 ms | 1.69 ms | 646 MB |
| HNSW, M=32, 8-bit vectors, efSearch=128 | 0.967 | 0.982 | 0.952 | 1.78 ms | 2.71 ms | 201 MB |
| IVF, 1024 lists, nprobe=64 | 0.974 | 0.994 | 0.955 | 1.71 ms | 2.39 ms | 598 MB |
| IVF-PQ, 96 bytes per vector, nprobe=128 | 0.614 | 0.670 | 0.558 | 1.90 ms | 2.30 ms | 24 MB |
| IVF-PQ + refinement on full vectors, nprobe=128 | 0.912 | 0.955 | 0.868 | 1.98 ms | 2.58 ms | 617 MB |

Latency is for one query at a time on 2 threads (about what Lambda gives a 3 GB function) on
a desktop CPU, not on Lambda. All settings, throughput, build and load times are in
[`eval/ann/train200k.json`](eval/ann/train200k.json).

- **Chosen: HNSW with M=32 and efSearch=128.** It returns 98% of the exact top 10 about 46 times
  faster than exact search, and uses about 9% more memory.
- **Choose the setting for text queries.** Caption queries always score lower than photo
  queries. At the lowest setting, HNSW finds 93% for photos but 77% for captions. Text vectors
  sit away from the image vectors (the modality gap), so the graph's routes and the IVF
  clusters, built from images, fit them less well. efSearch=128 is the lowest setting at
  which captions pass 0.95.
- **Compression is a memory decision.** At 1.7M images, full-precision HNSW would need about
  5.6 GB (estimated, not measured), more than this Lambda function's 3 GB. 8-bit HNSW would
  need about 1.7 GB, for 1.3 points of recall and about 3 times the latency. PQ at 96 bytes
  loses too much on its own, and refining on full vectors brings back the full-size memory.
  Cold-start times for each index on Lambda are not measured yet.

Reproduce with `scripts/ann_bench.py` (results) and `scripts/ann_chart.py` (chart).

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
scripts/         benchmarks (approximate indexes) and packaging helpers
eval/            committed benchmark results
docs/            charts used in this README
tools/           one-off scripts (reproducing the MSc defects)
```

## Licence

MIT
