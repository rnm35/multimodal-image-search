# Serving on AWS Lambda: latency, cold starts, load and cost

What was measured on the deployed service, what changed because of it, and what it costs. Part of the
[project documentation](../README.md#documentation).

## On AWS Lambda

**The domain.** `imagesearch.manrajsandhu.dev` is served by a Cloudflare Worker
([`infra/cloudflare/worker.js`](../infra/cloudflare/worker.js)) that forwards every request to
the API's Lambda Function URL. Cloudflare holds the domain's certificate; thumbnails still
come straight from CloudFront.

- A Function URL cannot take a custom domain, so something has to front it.
- CloudFront with an ACM certificate is written ([`infra/spike/domain.tf`](../infra/spike/domain.tf))
  but cannot be used: the AWS Free plan denies KMS in us-east-1, where CloudFront
  certificates must live.
- A proxied Cloudflare record will not do either, because the Function URL routes on its own
  host name and rewriting Host is an Enterprise-only Cloudflare feature. A Worker's `fetch`
  sets Host from the URL it calls, so it works on the free plan.

The Worker was tested with Node against the live function before deployment (page, search,
image upload, redirects), and again through the domain.

**Cold starts.** Before the keep-warm ping described below, most visitors to the live link arrived cold. Lambda's own REPORT lines for the
router's cold starts on 15 December, with the logs' timestamps:

| Cold start | Init phase | First request | Total | App start-up | Shards' init |
|---|---|---|---|---|---|
| After a long idle | 9.9 s | 29.7 s | 39.6 s | 17 s | 9.8 s, after the router |
| 34 minutes later | 9.9 s | 26.8 s | 36.7 s | 17 s | 9.8 s, after the router |
| Same day, later | 8.9 s | 4.8 s | 13.7 s | 7 s | 3.1-3.6 s, after the router |

- Lambda ends the init phase at 10 s. The app's start-up is the time from "Started server" to
  "loaded 990432 images", and it continues into the first request.
- On this PC the same start-up (imports, both ONNX graphs, metadata, colour, category and
  label indexes) takes about 5 s, and the two graphs load in 0.75 s. On Lambda the time
  goes into reading about 0.9 GB of model weights cold from the container image, which Lambda
  fetches lazily. That is why starts after a long idle are slowest.
- **A bug made it worse.** The router meant to wake the shards while it loaded its model, but
  it woke them only after loading. Their own init, up to 9.8 s, was added on top instead of
  overlapping. The shards are now called before the model loads, and a test checks the
  order.
- **The page no longer waits.** The Cloudflare Worker serves the page from its cache, and
  each view refreshes the copy in the background, which also starts the function. The page
  says the service is starting if its first call takes more than 1.5 s, so the start overlaps
  with typing the first search.
- **Measured after the fix** ([`eval/aws/cold-start-4f7c8c5.json`](../eval/aws/cold-start-4f7c8c5.json),
  `scripts/cold_start_bench.py`). Fresh starts were forced the same way as the earlier
  sharded measurement: new environments for the router and both shards, timed to the first
  `/readyz`. A second set of fresh starts was timed with a search as the very first request:

  | Fresh start (8 each) | Median | Slowest |
  |---|---|---|
  | Before: shards woken after the model (`7a34b7f`, earlier day) | 12.95 s | 30.0 s |
  | **After: shards woken first**, to `/readyz` | **9.4 s** | **11.2 s** |
  | After, a search as the first request | 8.9 s | 11.4 s |
  | The page, from Cloudflare's cache | 0.11-0.18 s | |

  The router's start-up records give the stages on Lambda: waking the shards 0.36 s
  (median), the two ONNX graphs 4.4 s (3.8-6.4 s), and metadata and the colour, category
  and label indexes 1.7 s. The shards now start within the router's own start-up. The two
  sets were measured on different days, and each forced start finds the image already
  cached on Lambda's hosts. A start after a long idle, when Lambda fetches the image again,
  is slower (the 37-40 s above), and these runs cannot force that.
- **Loading the image model later** (the same method, 8 forced fresh starts per row, plus 3-4
  with an image upload as the first request:
  [`cold-start-d916653.json`](../eval/aws/cold-start-d916653.json),
  [`cold-start-3233f4d.json`](../eval/aws/cold-start-3233f4d.json)). The router needs only the
  text model (0.54 of the 0.91 GB of weights) for a text search, so I tried loading the image
  model on first use and then in the background:

  | Router loads the image model | Text search first | Image upload first | Image upload after a text search |
  |---|---|---|---|
  | At start-up (`4f7c8c5`) | 8.9 s median, 11.4 s slowest | not measured | warm |
  | When an image search comes (`d916653`) | **8.0 s**, 8.3 s | 11.8-13.9 s | 2.9-3.4 s |
  | **In the background after start-up** (`3233f4d`, live) | 8.8 s, **9.3 s** | **8.8-9.7 s** | **0.5-0.7 s** |

  Loading it on first use saved about a second on text searches, but made an image search
  sent first wait 12-14 s, and image search is the main feature, so it did not stay. Loading
  it in the background keeps image uploads close to a text search, and the first image search
  after a text one finds the model ready. Against loading both models at start-up it gains
  little: the slowest text-first start drops from 11.4 to 9.3 s and the median stays the same,
  because the background load competes with the indexes for the CPU (their stage went from
  1.7 to 2.4 s). The model is not what is left of a cold start: on this evidence, the rest of
  the ~9 s is Lambda starting the environment and fetching the image, which code changes do not
  reach. The remaining lever is to make cold starts rare: a Cloudflare cron trigger calls
  `/readyz` every 5 minutes (the `scheduled` handler in `infra/cloudflare/worker.js`), which
  wakes the router and both shards. The logs show it working: a 30-45 ms call every 5
  minutes and no cold start between them.
- **Tried and dropped:** loading the two ONNX graphs in parallel took 1.5 s on this PC,
  against 0.8 s one after the other (creating a session is CPU-bound once the files are
  cached). Optimising the graphs ahead of time would save about 0.25 s. Neither was kept.

**Where a request's time goes.** Every API request logs one JSON line with its path,
status, total time and stage timings (never the query or the upload), and
`scripts/request_stats.py` turns those lines into percentiles per path and stage. A mix of
100 requests sent one at a time straight to the Function URL, Lambda warm
([`eval/aws/request-stats-4765e71.json`](../eval/aws/request-stats-4765e71.json)):

| Stage (ms, median / p90) | Text search (60) | Image upload (20) |
|---|---|---|
| Decode the upload | | 1.1 / 1.3 |
| Encode (SigLIP 2, ONNX) | 150 / 163 | 460 / 469 |
| Search, both shards in parallel | 28 / 38 | 26 / 35 |
| &nbsp;&nbsp;each shard's own search | 3.3 / 3.8 | 2.6 / 2.9 |
| &nbsp;&nbsp;each shard call, round trip | 23 / 32 | 22 / 26 |
| Metadata | 2.2 / 2.5 | 2.1 / 2.2 |
| **Total inside the app** | **187 / 212** | **495 / 516** |

The encoder is most of every search: the vision tower on a 3 GB Lambda takes three times
the text tower. Searching 990,432 vectors takes each shard about 3 ms; the other ~20 ms of a
shard call is Lambda's invoke overhead, paid in parallel. Colour and category browsing need
no model and take 9 ms at the median. With 10-60 requests per path, p99 is close to the
slowest request, so the table stops at p90.

**Under load.** Locust (`loadtest/locustfile.py`, run by `scripts/load_test.py`) sends
text searches, image uploads (the corpus's own thumbnails) and a 4:1 mix, with no wait
between requests, at 1-16 users for 60 s each. On this PC (Ryzen 5 5600X, 6 cores, 32 GB),
two shard servers and a router mirror the Lambda layout over localhost, with Locust on the
same machine ([`eval/load/`](../eval/load)). The first run found a bug: image uploads ran the
model on the server's event loop, so each one held up every other request.

| Requests/s (p99) | Model on the event loop | Worker thread | **+ at most 2 runs at once** |
|---|---|---|---|
| Image, 4 users | 3.0 (8.0 s) | 6.3 (10 s) | **10.4 (0.5 s)** |
| Image, 16 users | 3.7 (6.6 s) | 4.2 (23 s, 4 failed) | **10.6 (1.7 s)** |
| Mixed, 8 users | 12.7 (1.3 s) | 22.9 (0.96 s) | **17.7 (1.4 s)** |
| Mixed, 16 users | 12.7 (2.8 s) | 3.3 (138 s) | **15.5 (2.4 s)** |
| Text, 8 users | 37.8 (0.4 s) | | **30.5 (0.36 s)** |

A worker thread alone let uploads overlap, but past 8 users it stalled: each model run
already uses every core, and 16 at once fought over them for minutes. Letting two run at a
time and queueing the rest gives a flat ceiling of about 10.6 uploads/s (30 text
searches/s) and latency that grows with the queue instead of collapsing. The cap costs some
peak text throughput (38 to 30/s), traded for no stalls. On the live site the account allows
10 concurrent Lambda executions and each search uses three, so it was tested at 1-3 users
([`eval/load/lambda-x86.json`](../eval/load/lambda-x86.json)): text searches scaled from 4.6 to
12.2/s with p99 under 0.32 s, and mixed traffic from 2.8 to 9.3/s, with no failures or
throttling. Beyond that, Lambda would throttle until the limit is raised.

**Metadata: a file in the image, not DynamoDB.** Each result's details (file name, size,
author, licence, caption, colours) come from SQLite files shipped in the container image
next to the index: `metadata.sqlite` (391 MB) and `labels.sqlite` (202 MB) for 990,432
photos, opened read-only. Looking up the 24 results of a search takes 2.2 ms at the median on
Lambda (the "metadata" stage above). The plan was to compare this with a DynamoDB table; I
did not build that table, and the comparison is written rather than measured:

- **Latency.** A DynamoDB batch read is a network call (up to 100 keys each), so a lookup
  that now takes 2 ms in-process would take a round trip to another service on every
  search. It cannot be faster than reading pages already in memory.
- **Cold start.** SQLite pages load on demand from the image, as part of the ~1.7 s the
  router spends on its indexes. DynamoDB would add nothing to a cold start, but would add
  its round trip to every request instead.
- **Updates and consistency.** The index and its metadata change only together, with a
  deploy (Lambda does not poll for new indexes), so they ship as one versioned unit and
  cannot disagree. A table would be updated separately from the index it describes.
- **Cost and setup.** The file costs nothing per request. A table would need loading with
  990,432 items, read capacity on every search, and its own IAM permissions.

DynamoDB would earn its place if metadata changed often and independently of the index (user
edits, live tagging), or if the image grew too big to ship. Neither applies here: the project
keeps DynamoDB for what has to be shared and written at run time, the daily Claude spend
counter.

**x86 or ARM (Graviton).** The same code built natively for ARM and deployed to the same
functions ([`eval/aws/arm64-vs-x86.json`](../eval/aws/arm64-vs-x86.json)). Results were
identical: for 20 queries, the top 10 matched x86's in order, scores within 0.000001. The
same 100-request mix and fresh-start runs:

| Median (ms unless stated) | x86_64 | arm64 |
|---|---|---|
| Text search, total / encode | 187 / 150 | 243 / 195 |
| Image upload, total / encode | 495 / 460 | 650 / 605 |
| Each shard's own search | 3.3 | 3.0 |
| Metadata | 2.2 | 15 |
| Fresh start to `/readyz`, median / slowest (8) | 8.7 s / 9.3 s | 7.0 s / 17.2 s |
| Image upload first after a fresh start | 8.8-9.7 s | 7.5-10.9 s |

ARM costs 20% less per GB-second but ran the encoders about 30% slower, so each warm search
cost about 4-5% more and took longer. Its median fresh start was shorter, with a worse
tail. The functions stay on x86; the build and Terraform keep ARM as an option
(`arch=arm64`, `architecture = "arm64"`).

**Repeated searches from the edge.** The Worker also caches text, colour and category
searches for a day, keyed on the path and its sorted parameters, so a search someone has
already made is answered by Cloudflare without reaching Lambda (with `understand=true`, also
without a Claude call). Errors, "starting" replies and searches whose query understanding fell
back are never cached. Lambda does not poll for new indexes, so results change only with a
deploy; a version in the cache key is bumped when one changes the index. Responses say
`x-search-cache: hit` or `miss`, and the page labels a hit, since its timings are those of
the search that filled the cache. Twenty different searches, each sent twice through the
domain from the UK with Lambda warm ([`eval/aws/edge-cache.json`](../eval/aws/edge-cache.json)):

| | Median | 90th percentile |
|---|---|---|
| First time (Worker, router, both shards) | 346 ms | 453 ms |
| **Repeated (Cloudflare's cache)** | **34 ms** | **48 ms** |

Cloudflare's cache is per data centre, so a hit in London does not help a visitor in Sydney,
whose first search fills their own location's copy. Image uploads are not cached: each
photo is new.

**How it got here: 200,000 images first.** The first deployment (`infra/spike`) ran the API
container on Lambda (3 GB, Stockholm) with the 200k corpus baked into the image, and served thumbnails from S3 through CloudFront. Each
index was deployed in turn. At 200,000 images ([`eval/aws/lambda-200k.json`](../eval/aws/lambda-200k.json)):

| Index | Search (server, p50) | Filtered search, purple / orange / grey | Fresh start | First load of a new image | Process memory |
|---|---|---|---|---|---|
| Exact | 134 ms | 18 / 44 / 76 ms | 9.0-21.5 s | 47 s | 1.48 GB |
| **HNSW, M=32, efSearch=128** | **4.9 ms** | 3.1 / 11.3 / 5.6 ms | 9.8-11.2 s | 85 s | 1.53 GB |
| HNSW, 8-bit vectors | 4.7 ms | 9.8 / 11.0 / 5.7 ms | 7.7-8.5 s | 26 s | 1.16 GB |

- On Lambda's two vCPUs exact search takes 134 ms, 28 times longer than HNSW, and it also slows
  text encoding (181 ms against 106 ms), since both compete for the same cores.
- A fresh start (new environment, image already cached) costs 8-11 s with either HNSW; the first
  request after deploying a new image waits for Lambda to fetch it, which takes longest for the
  biggest index. The 8-bit index starts about 2.5 s faster.
- Memory was measured locally: the model and runtime take 0.86 GB, and the full-size HNSW index
  and metadata another 0.66 GB, well inside 3 GB. Lambda's own "Max Memory Used" read about
  3,000 MB for every index, because it counts cached file pages, so it says nothing here.
- Thumbnails from CloudFront: 20 requested at once all succeeded (~300 ms each from the UK). Served
  by the function, 9 of 20 had been refused (429) by its concurrency limit. The bucket is
  private; CloudFront may read only `thumbs/`.
- End to end, a text search from the UK takes about 350 ms, of which about 235 ms is opening the
  HTTPS connection and 110-120 ms is the server (encoding about 106 ms, search 5 ms).

**At 500,000 images** (495,361 indexed), the same two HNSW indexes on the same function
([`eval/aws/lambda-500k.json`](../eval/aws/lambda-500k.json)):

| Index | Search (server, p50) | Filtered search, purple / orange / grey | Fresh start | First load of a new image | Process memory | Recall@10 (offline) |
|---|---|---|---|---|---|---|
| **HNSW, M=32, efSearch=128** | **5.6 ms** | 7.1 / 8.7 / 3.2 ms | 13.4-95.9 s | 199 s | 2.51 GB | 0.973 |
| HNSW, 8-bit vectors | 5.5 ms | 15.6 / 10.0 / 6.1 ms | 9.7-26.7 s | 46 s | 1.42 GB | 0.959 |

- Search time barely moves from 200k to 500k (4.9 to 5.6 ms); start-up is what grows. The
  full-size index is 1.66 GB, and the first request after deploying it waited 199 s (one client
  timeout and retry included). One of three fresh starts took 96 s.
- Lambda caps its init phase at about 10 s, so loading the index continues into the first
  request; at this size that request can time out.
- The full-size index still fits (2.51 GB of 3 GB); by the straight-line estimate above it stops
  fitting at roughly 550k images. The 8-bit index is a third the size, starts 4 times faster
  after a deploy, and loses 0.014 recall.
- All 495,361 thumbnails are on S3; 20 loaded at once from CloudFront all succeeded (p50 about
  240-270 ms from the UK), including newly added photos.

**At 1,000,000 images** (990,432 indexed), only the 8-bit index can be deployed: full-size
HNSW is 3.3 GB on its own. It runs with efSearch=256, the setting that keeps caption recall
above 0.95 at this size ([`eval/aws/lambda-1m.json`](../eval/aws/lambda-1m.json)):

| Index | Search (server, p50) | Filtered search, purple / orange / grey | Fresh start | First load of a new image | Process memory | Recall@10 / captions (offline) |
|---|---|---|---|---|---|---|
| HNSW, 8-bit vectors, efSearch=256 | 3.9-7.1 ms | 16 / 9 / 9 ms | 11.7-85.8 s | 147 s | 1.98 GB | 0.966 / 0.955 |

- Twice the images and twice the efSearch still search in single-digit milliseconds; text
  encoding (103 ms) dominates the server time, and a text search from the UK takes about
  280 ms end to end. The first queries after loading were slower (search 19 ms, encoding
  180 ms), and warm search time varied from 3.9 to 7.1 ms between environments.
- Memory is 1.98 GB of 3 GB, as the straight-line estimate predicted. Start-up remains the
  weak point: the first request after deploying waited 147 s (one client timeout), and one
  of three fresh starts took 86 s, because each new environment reads the whole index.
- All 990,432 thumbnails are on S3; 20 loaded at once all succeeded (p50 276 ms, 123 ms once
  cached by CloudFront).

**Split across two shard functions.** To stop each new environment reading the whole index,
the index can be split by id into shards (`imgsearch index split`, `src/imgsearch/shards.py`).
The API function becomes a router: it keeps the model, the metadata and the colour index,
sends each query vector to every shard at once through the Lambda Invoke API, and merges
their top 10 lists. Each shard function holds half the photos (a 519 MB 8-bit index) and a
colour filter for its own ids; it has no public URL, and only the router's role may invoke
it. Every photo is in exactly one shard, so the overall top 10 is always among the shards'
top 10s and merging loses nothing. Measured the same day against the single function, each
fresh start forcing new environments for every function involved
([`eval/aws/lambda-1m-shards2.json`](../eval/aws/lambda-1m-shards2.json),
[`eval/ann/shards-1m.json`](../eval/ann/shards-1m.json)):

| At 1M images | One function | Router + 2 shards |
|---|---|---|
| Fresh start, median (runs) | 13.6 s (11) | 13.0 s (8) |
| Fresh start, slowest | 79 s and 86 s | 30 s |
| First load of a newly pushed image (n=1) | 147 s, one client timeout | 62 s |
| Search (server, p50, warm) | 3.9-7.1 ms | 24-28 ms |
| Recall@10 / captions, offline (10,000 COCO queries) | 0.967 / 0.955 | 0.972 / 0.964 |
| Memory (Lambda's figure, includes cached pages) | 2.0 GB of 3 GB | router 2.0 GB of 3 GB; shards 1.15 GB of 2 GB each |

- The split removes the long stalls, not the typical start: Lambda's 10 s init phase and
  the router's model load still set the median, but no sharded fresh start went past 30 s,
  against 2 of 11 over a minute for the whole index.
- It costs about 20 ms per search. Each shard searches its half in under 3 ms, but a call
  through the Invoke API takes 17-25 ms to come back. Against about 300 ms end to end from
  the UK, that is the trade made for steadier start-up.
- Recall rises slightly, because each half gets a full efSearch=256 search of its own.
- Encoding time depends on the Lambda host (84-179 ms medians across router environments,
  and 103-180 ms for the single function), not on the split.

## Costs

Compute per 1,000 warm searches, from the median times measured on Lambda and the functions'
memory ([`scripts/cost_estimate.py`](../scripts/cost_estimate.py), results in
[`eval/aws/cost.json`](../eval/aws/cost.json)). Each shard is charged its whole round trip from the
router, so these are slight over-estimates.

| Per 1,000 | Cost | From |
|---|---:|---|
| Text searches | $0.011 | 0.64 GB-s each: router 187 ms at 3 GB, two shard calls at 2 GB |
| Image searches | $0.026 | 1.54 GB-s each: the image encoder takes 460 ms |
| Searches answered from the edge cache | $0 | Cloudflare's free plan |
| Query rewrites with Claude Haiku | $0.03 | [Query understanding](llm-features.md#query-understanding-rewriting-the-query-with-an-llm) |
| Agent tasks (several turns each) | $0.48 | [Conversational search agent](llm-features.md#conversational-search-agent) |
| Questions answered with citations | $0.28 | [Questions about the collection](llm-features.md#questions-about-the-collection-multimodal-rag) |

- **Idle costs nothing in compute.** Lambda bills per request, and its free tier (400,000
  GB-s a month) covers about 600,000 text searches. The 5-minute keep-warm ping is about 8,600
  requests a month, each of which also wakes both shards.
- **Claude is capped** at $1 a day for all three features together. Past that, search carries
  on without them.
- **Storage** (the container image in ECR, the thumbnails in S3) is billed per GB-month, and is
  the main fixed cost at this traffic.
