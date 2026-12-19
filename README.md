# Multimodal Image Search

**Search about a million photos by describing them, or with a photo of your own.**
Try it: **[imagesearch.manrajsandhu.dev](https://imagesearch.manrajsandhu.dev)**

[![CI](https://github.com/rnm35/multimodal-image-search/actions/workflows/ci.yml/badge.svg)](https://github.com/rnm35/multimodal-image-search/actions/workflows/ci.yml)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/search-dark.webp">
  <img src="docs/search-light.webp" alt="The search page: a search box, example searches, and twelve credited photos found for “an old lighthouse on a rocky coast”">
</picture>

A search engine over 990,432 Open Images photos, running on AWS Lambda. One SigLIP 2 model
embeds both photos and text, so a description and an example photo search the same FAISS index,
with colour and category filters applied inside the search. It began as my MSc project (Flask,
exact search, 1,000 images; kept at the git tag `msc-final`) and was rebuilt with every choice
measured. The scripts and raw results are in [`eval/`](eval).

## Results

| What | Result | Compared with |
|---|---|---|
| Finding the same scene (Holidays, mAP) | **90.8** | 77.0 for the MSc version's model and pipeline |
| Finding a photo from its caption (COCO 5k, Recall@10) | **84.6** | 66.9 for CLIP ViT-B/32 |
| Index accuracy at 1M photos (Recall@10, as deployed) | **0.972** | 1.000 for checking every photo |
| Text search inside the app on Lambda, warm (median) | **187 ms** | 150 ms of it is the model reading the query |
| Repeated search from the edge cache, end to end (median) | **34 ms** | 346 ms the first time |
| Conversational agent (P@10, 30 tasks) | **0.83** | 0.65 for the best search without it |
| Compute for 1,000 text searches | **$0.011** | no compute charge between requests |

The [Evaluation page](https://imagesearch.manrajsandhu.dev/#/eval) charts most of these and links each
number to its file.

## What is in it

- **Retrieval at scale.** Exact, HNSW, IVF and IVF-PQ indexes compared at 200k, 500k and 1M
  photos. At 1M, HNSW answers in 0.57 ms, about 175 times faster than exact search, for 3.3
  points of recall. An 8-bit version is deployed, split across two shards behind a router.
  [Retrieval write-up](docs/retrieval.md)
- **Evaluation.** Standard benchmarks for the models, and 240 queries graded by an LLM judge that
  was first checked against my own grades (kappa 0.79 after review, 0.40 on my blind first
  pass). They decided what shipped: label matching is optional because it hurts precise
  queries, and BLIP re-ranking stayed offline because it takes 18 s a query.
  [How the queries were judged](docs/retrieval.md#judged-queries-vague-and-specific-searches)
- **Serving, measured and fixed.** Per-stage timings, load tests and cold-start breakdowns. They
  found uploads blocking the server and shards being woken too late. Fresh starts went from 13 s to
  about 9 s at the median. [Serving write-up](docs/serving.md)
- **LLM features with limits.** Query rewriting (nDCG@10 0.908 to 0.928), a search agent, and
  answers that cite the photos they rest on (all 40 answerable test questions answered, all 10
  unanswerable ones declined, 4% of citations judged wrong). A daily spend cap covers all three,
  and plain search is the fallback. [LLM features write-up](docs/llm-features.md)
- **Security.** A STRIDE threat model, fuzzed uploads, prompt-injection suites, rate limiting
  and an origin check. [Threat model](SECURITY.md)
- **Quality gates in CI.** A retrieval benchmark that fails the build if recall drops, recorded
  LLM conversations replayed without a key, accessibility checks (WCAG 2.2 AA) on desktop and
  phone, dependency and image scans, and SBOMs. [Development guide](docs/development.md)
- **Integrations.** LangChain and LlamaIndex retrievers, and an MCP server with scoped tokens.
  [Integrations guide](docs/integrations.md)

## Architecture

```mermaid
flowchart LR
    browser([Browser]) --> worker[Cloudflare Worker<br/>page, assets and search cache]
    mcp([MCP client]) --> mcpserver[MCP server] --> worker
    worker --> router[Lambda: router<br/>SigLIP 2 ONNX, metadata,<br/>colour, category, label indexes]
    router --> shard0[Lambda: shard 0<br/>HNSW, 495k photos]
    router --> shard1[Lambda: shard 1<br/>HNSW, 495k photos]
    router -. agent, Ask, rewriting .-> claude[LLM API<br/>Claude Haiku]
    router -.-> spend[(DynamoDB<br/>daily spend)]
    browser --> cdn[CloudFront + S3<br/>thumbnails]
```

- **A search:** the Worker answers repeated searches and the page from Cloudflare's cache.
  Otherwise the router encodes the query, asks both shards in parallel for their top
  results, merges them, and adds the metadata.
- **The LLM features** (the agent, Ask and query rewriting) run in the router, behind a daily spend cap kept in DynamoDB. Any
  failure falls back to a plain search.
- **The corpus** (metadata, indexes, thumbnails) is built offline. It ships as a layer of the
  container image, so a cold function has everything locally; thumbnails are served from S3
  through CloudFront.
- **Everything on AWS is in Terraform** ([`infra/`](infra)), including monitoring
  ([`infra/spike/monitoring.tf`](infra/spike/monitoring.tf)). The threat model is in
  [`SECURITY.md`](SECURITY.md).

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

## Documentation

| Document | What it covers |
|---|---|
| [Retrieval](docs/retrieval.md) | Choosing the index, hybrid search, judged queries, re-ranking |
| [LLM features](docs/llm-features.md) | Query rewriting, the agent, cited answers, prompt injection |
| [Serving](docs/serving.md) | Latency, cold starts, load tests, sharding, x86 or ARM, costs |
| [Collection](docs/collection.md) | Adding and removing photos, categories, captions, statistics |
| [API](docs/api.md) | Endpoints and design notes |
| [Integrations](docs/integrations.md) | LangChain, LlamaIndex and MCP |
| [Development](docs/development.md) | The web app, tests and quality gates |
| [Model benchmarks](eval/RESULTS.md) | Every embedding model on every dataset |
| [Security](SECURITY.md) | Threat model, accepted risks, licensing and photo removal |

## Limitations

- **Cold starts.** After a long idle, the first search can take up to about 40 s while Lambda
  reads the model weights from the image. The keep-warm ping makes this rare, but it does not
  remove it.
- **Landmarks.** SigLIP 2 is strong at text search but weaker at matching the same building in
  a different photo: 36.1 mAP on Revisited Oxford (medium) against DINOv2's 62.2. DINOv2
  cannot search by text, so the service uses SigLIP 2 for both
  ([`eval/RESULTS.md`](eval/RESULTS.md), and the Evaluation page).
- **Labels need the corpus.** Hybrid search and the agent's label checks use Open Images'
  labels, which a photo added without labels does not have; it is found by its vector alone.
- **Updates on Lambda need a new image.** The running service can switch to a new index
  version without stopping, but on Lambda the corpus is part of the image, so adding photos
  means a rebuild and a deploy.
- **The LLM features are judged on small sets:** 30 agent tasks and 50 questions, which show
  large effects reliably but not small ones.
- **Rate limiting is coarse:** one Cloudflare rule (20 API requests per IP in 10 seconds), with
  no limit in the app itself. Only the Worker may call the API, so the rule cannot be bypassed.
  See the accepted risks in [`SECURITY.md`](SECURITY.md).

## Repository layout

```
src/imgsearch/   library: encoders, index, metadata, colours, categories, stats, captions,
                 label search, ingest, search service, shards
apps/api/        FastAPI app; serves the built web app (or a plain fallback page)
web/             React and TypeScript web app, with Vitest and Playwright tests
integrations/    LangChain and LlamaIndex retrievers and the MCP server
tests/           pytest suite
docker/          API container image (AWS Lambda via the Lambda Web Adapter)
infra/           Terraform: bootstrap (state, GitHub OIDC) and the deploy spike
scripts/         benchmarks, evaluation (hybrid search, LLM relevance judging) and packaging
eval/            committed benchmark results, the labelled query set and its judgements,
                 the quality-gate fixture and the recorded Claude conversations
docs/            the detailed write-ups, with their charts and screenshots
tools/           one-off scripts (reproducing the MSc defects)
```

## Licence

MIT for the code. The photos in `web/src/landing/` (the landing page's example results), also
seen in the screenshot above, are resized copies of their authors' work under
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/); `photos.json` there names each author
and links the original.
