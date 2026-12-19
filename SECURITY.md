# Security

## Reporting a problem

Please report vulnerabilities privately through GitHub's
[security advisories](https://github.com/rnm35/multimodal-image-search/security/advisories/new)
rather than in an issue.

## Photos, licensing and removal requests

The collection is 990,432 photos from the Open Images V7 training set. Every one is published on
Flickr by its author under
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) (`/api/v1/stats` counts them by
licence). The Open Images labels used for keyword search are CC BY 4.0, from Google.

- **Attribution.** Every result, in the web app, the API (`author`, `licence`, `source_url`) and
  the MCP tools, names the author, links the licence and links the original Flickr page.
- **What is stored.** A 256 px WebP thumbnail, the embedding, the Open Images labels and the
  attribution fields. Full-size photos are not kept or served.
- **Unsafe content.** Photos flagged by the ingest safety screen were dropped before indexing
  (`/api/v1/stats` reports how many).
- **Removal requests.** If you are the author or appear in a photo and want it removed, open an
  issue with the photo's Flickr URL or its id (in the API's results). Don't put other personal
  details in the issue. Removal takes these steps:
  1. `imgsearch remove <ids>` deletes the image from every index, the metadata, the thumbnails
     and the colour filter (`imgsearch.corpus.remove_images`). On the sharded deployment the
     router drops any hit without a metadata record, so the photo stops appearing as soon as
     the router's data is updated. `imgsearch index split` then rebuilds the shards without it.
  2. The data layer is rebuilt (`scripts/corpus_layer.py`) and redeployed.
  3. The thumbnail is deleted from the S3 bucket, and the CloudFront path is invalidated.
  4. If it is one of the 12 landing-page photos (`web/src/landing/`), they are saved again with
     `scripts/save_landing.py` and the web app is redeployed.
  5. Cached copies expire within 24 hours: CloudFront and the Cloudflare Worker keep thumbnails,
     pages and search results for at most a day, so stale results can name the photo until then.
     A purge in Cloudflare removes them sooner.

## Threat model

A STRIDE review of the deployed service: the web app and API on AWS Lambda behind Cloudflare,
the shard functions, the Claude-backed features, and the MCP server. Each control below names
the code or test that enforces it.

### What is worth protecting

| Asset | Why it matters |
|---|---|
| The Anthropic API key | Spending it costs money; it lives in SSM Parameter Store, not in the image or in Terraform state |
| The Claude spend | Every agent turn, answer and rewrite costs money |
| The AWS bill | Lambda, CloudFront and S3 are paid per request |
| Visitors' searches and photos | Uploaded photos and search text are personal |
| The deploy role | A GitHub workflow that can assume it can change the functions |
| The index and the corpus | Tampering would change what people see |

### Trust boundaries

```
browser ──► Cloudflare (Worker: page, assets, search cache) ──► CloudFront ──► Lambda router ──► shard Lambdas
                                                                                   │
                                                          Anthropic API ◄──────────┤ (agent, Ask, rewriting)
                                                          DynamoDB (spend) ◄───────┘
MCP client ──► MCP server (stdio, or HTTP with bearer tokens) ──► the public HTTP API
```

Everything a visitor sends is untrusted: query strings, uploads, agent conversations (including
the agent's earlier replies, which the browser sends back), questions. So is everything Claude
returns, and the photo labels it reads.

### Threats and controls

**Spoofing**

- *Calling the API directly, skipping Cloudflare.* The Function URL has to be public (Lambda
  offers no allow-list for it), so the router refuses any request without the shared secret the
  Worker sends in `x-origin-auth` (403 `forbidden`). The secret is an SSM SecureString, never in
  the image or Terraform state; the router reads it on first use, compares in constant time and
  refuses everything if it cannot read it. Only `/healthz`, which the Lambda adapter calls from
  inside the function, stays open. The Worker drops any `x-origin-auth` a visitor sends. Tests:
  `test_origin_secret_refuses_requests_that_skip_the_edge`,
  `test_origin_secret_is_read_once_and_fails_closed`.
- *Calling the shards or the caption function directly.* They have no public URL; only the
  router's role may invoke them (`infra/spike/main.tf`, `caption.tf`: `lambda:InvokeFunction`
  on those functions only).
- *A forged GitHub workflow assuming the deploy role.* The OIDC trust allows only this
  repository's `main` branch or its protected `production` environment
  (`infra/bootstrap/main.tf`).
- *MCP over HTTP without a token.* Every request needs a bearer token; tokens are stored only as
  SHA-256 hashes and compared in constant time. Requests naming another host are refused (DNS
  rebinding protection). Tests: `tests/test_mcp_server.py` (401, 401, 200, 421).

**Tampering**

- *Malformed or hostile uploads* (decompression bombs, truncated files, other formats). Uploads
  are capped in bytes and pixels, decoded in memory and never written to disk. Oversized
  requests are refused from their declared length before the body is read. Tests:
  `test_bad_uploads`, `test_upload_limits`, `test_uploads_are_never_written_to_disk`,
  `test_oversized_requests_are_refused_before_reading`, and the upload fuzzer in
  `tests/test_properties.py` (damaged and random files: no server error).
- *Prompt injection* through the query, the conversation, a question, or the labels and photos
  Claude reads. Untrusted text is wrapped and the prompts say it is data. The model can only
  call three read-only tools with strict schemas. Its answers are validated, citations must
  point at photos it was shown, and any failure falls back to a plain search. Three injection
  suites (rewriter, agent, Q&A) and the recorded conversations in `eval/cassettes` (two of them
  injection attempts) are re-checked in CI.
- *Changing the index.* Only the deploy pipeline writes the corpus bucket; the functions read
  it. The bucket refuses plain HTTP and public access, and CloudFront reads thumbnails through
  origin access control (`infra/spike/corpus.tf`).

**Repudiation**

- Every request gets an id (`x-request-id`, validated if supplied) and one structured log line
  with its path, status and timings. Claude calls log the model, tokens and cost. Logs hold no
  search text, conversations or uploads.

**Information disclosure**

- *Leaking the prompt, the key or internals.* The key is read from SSM at start-up and never
  logged or returned. The server runs without debug mode and errors use one JSON shape without
  exception text (`test_validation_and_not_found_use_the_error_shape`). The injection suites
  check for prompt leaks.
- *Visitors' photos and searches.* Uploads stay in memory for the request. Logs record no query.
- *Cross-site attacks on the page.* A Content-Security-Policy allows only the app's own scripts
  and styles (no inline code), thumbnails from their CDN host, and no framing. JSON responses get
  `default-src 'none'`. Every response sends nosniff and a strict referrer policy. Photo credit
  links are shown only for `https:` URLs (`components.test.tsx`). The browser tests run under
  the same policy and fail on any console error. Tests: `test_security_headers`,
  `test_browser_tests_use_the_same_page_policy`.

**Denial of service and denial of wallet**

- *Claude spend.* A daily spend cap, kept in DynamoDB so it holds across Lambda instances, is
  checked before every call. When it is spent, features fall back to plain search. Agent turns
  are capped at 6 tool calls, conversations at 10 messages, and inputs at fixed lengths. Request
  bodies are bounded while parsing (`test_agent_requests_are_bounded_while_parsing`).
- *Expensive requests.* `k` is capped, queries are limited to 300 characters and exclusions to a
  few phrases, and uploads are limited in bytes and pixels. Repeated searches and the page are
  answered from Cloudflare's cache.
- *Flooding the API.* A Cloudflare rate-limiting rule blocks an IP that sends more than 20
  requests to `/api/` in 10 seconds, for 10 seconds (configured in the dashboard, not in this
  repository). Because only the Worker may call the API (see Spoofing), the rule cannot be
  bypassed through the Function URL. Measured: of 45 parallel requests from one address, 15
  were refused with 429, while the page stayed available.
- *Crashing the server with odd input.* About 450 generated requests a run (uploads, query
  strings, agent bodies) must each get a success or a client error, never a 5xx
  (`tests/test_properties.py`).

**Elevation of privilege**

- Each function's role grants only what it uses. The router may invoke the shards, read the
  spend table and read one SSM parameter; the shards get only logging. The deploy role is limited
  to this project's functions, repositories, log groups and execution roles
  (`infra/bootstrap/main.tf`).
- The agent's tools are read-only, and the MCP server's tools are marked read-only and checked
  against their token's scopes.

### Supply chain

- **Pinned dependencies.** Python packages are locked with versions and hashes (`uv.lock`), npm
  packages are pinned exactly (`web/package-lock.json`), and the SigLIP 2 weights are pinned by
  SHA-256. Every GitHub Action is pinned to a commit SHA, not a movable tag.
- **Audits on every push** (the `audit` CI job). `pip-audit` checks the runtime dependencies the
  image installs, with no exceptions, then every group. Four advisories in `orjson` 3.13.0 are
  ignored there, by id: it comes in only through LangChain in the integrations group, it is not
  in the image, and no fixed release exists yet. `npm audit` checks the web app. PyTorch comes
  from its own index, which `pip-audit` cannot check; it is used only to export the model at
  build time.
- **SBOMs.** CycloneDX SBOMs of the Python runtime and the web app are kept with every CI run,
  and one of the whole image with every image build.
- **The image.** Trivy scans each build and fails it on a fixable critical or high finding (a
  build can be set to report only). Each image tarball gets a signed build provenance
  attestation (Sigstore, through GitHub); `gh attestation verify image.tar.gz -R
  rnm35/multimodal-image-search` checks a downloaded image came from this repository's workflow.

### Found and fixed in this review

- Agent request bodies were checked only after parsing, with no limit on the number of
  messages, their length or the photo ids in each. They are now bounded in the schema.
- Upload size was checked only after the body had been received. Lambda's 6 MB payload limit
  covered the deployed site, but a self-hosted server would accept any size first. Requests
  declaring more than the upload limit are now refused before reading.
- The public Function URL let anyone skip the Cloudflare cache, and with it the cost
  protection the cache gives. Only the Worker can call the API now (see Spoofing).
- Security headers and a Content-Security-Policy were missing. They are added, and the browser
  tests run under the policy.

### Accepted risks

- **Rotating the origin secret drops requests briefly.** The Worker and SSM change separately and
  the router caches the secret until its next cold start, so a rotation means a short window of
  403s. The CloudFront route in `infra/spike/domain.tf` cannot send the secret without putting it
  in Terraform state, so it is unused while the Worker serves the domain.
- **The rate limit is per IP and coarse.** The free plan allows one rule with a 10-second window,
  counted at each Cloudflare location, so many addresses (a botnet) or a slow steady stream get
  through. Lambda concurrency is not reserved (new accounts cannot reserve it), so that traffic
  raises the bill rather than being refused. Mitigations: the edge cache, the Claude spend cap,
  and alarms on errors, throttling, Claude spend and the monthly bill
  (`infra/spike/monitoring.tf`).
- **One shared Claude cap.** Someone can spend the day's Claude budget and turn the Claude
  features off for everyone until midnight UTC. The spend is bounded, and search keeps working.
- **Injection is reduced, not solved.** Two known rewriter cases search for the attacker's words
  when the query is only an instruction to do so (see [`docs/llm-features.md`](docs/llm-features.md)). The tools are read-only, so
  the worst outcome is irrelevant photos or a wrong answer.
