# Development: web app, tests and quality gates

The web app, the checks CI runs and how to run them. Part of the
[project documentation](../README.md#documentation).

## Web app

[`web/`](../web) is a React and TypeScript app (Vite), built into the API's image and served at
`/`. Its pages:

- **Search:** text, a photo, or both, with a slider between them. Photos are shrunk to
  640 px in the browser before upload, since the model sees 224 px anyway: a 625 KB photo
  went up as 46 KB. Colour and category filters, label matching and AI rewriting are
  options, and each result credits its author under its licence.
- **Agent:** a conversation with the search agent. Each reply lists the tools it called
  ("Searched for “a black dog on a beach at sunset”, without a white dog"), its cost and time,
  and the photos it found, numbered as its replies refer to them. The whole conversation is
  sent each turn, so the server stores nothing.
- **Ask:** a cited answer. Each claim shows thumbnails of the photos it cites, and clicking one
  scrolls to it among the photos the answer was read from.
- **Gallery** and **Collection:** the corpus page by page, and its statistics.
- **Evaluation:** the project's main results, read at build time from the committed files by
  [`scripts/eval_summary.py`](../scripts/eval_summary.py). Every number links to its file, and a
  test fails if the page's data and the files disagree.

The page and its files are cached at the Cloudflare edge (the files are named by a hash of
their contents and cached for a year), so a returning visitor gets the whole page even
while Lambda is starting.

**Tests.** Vitest covers the logic and components in a simulated DOM. Playwright runs every
page in Chromium at desktop size and at 375 px against a mocked API, so it needs neither AWS
nor Claude, and checks each page with axe-core against WCAG 2.2 AA. Those checks found two
problems, both fixed: citation buttons named after their image rather than their action, and
tables that scroll sideways on a phone but could not be reached by keyboard.

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run pyright                 # strict mode
uv run pytest                  # fast suite: deterministic fake encoders, no downloads
uv run pytest -m models        # real model checks (~3 GB download on first run)
```

The suite includes property-based tests (Hypothesis) for the metrics and indexes and about
450 fuzzed API requests a run, and CI fails below 85% coverage. A separate CI job audits the
dependencies (`pip-audit`, `npm audit`) and keeps SBOMs; see [`SECURITY.md`](../SECURITY.md).

The web app (Node 22):

```bash
cd web
npm ci
npm run dev                    # http://localhost:5173, with /api sent to a local server on :8000
npm test                       # Vitest
npx playwright install chromium && npm run e2e   # browser tests with axe-core
npm run build                  # into apps/api/web, which the API serves at /
```

**Claude in CI, without a key.** Seven real conversations with the agent and the Q&A (a
follow-up, a negation, "more like the first one", a refusal and two injection attempts) are
recorded in [`eval/cassettes`](../eval/cassettes) with every request, response and search
call, by [`scripts/record_cassettes.py`](../scripts/record_cassettes.py) (about $0.002 with
Haiku). CI replays them through the real code: it must send exactly the recorded requests
and reach the same replies, photos, citations and costs. Changing a prompt, a tool, a schema
or what the tools return fails the build until the cassettes are recorded again.

**Retrieval quality gate.** A 5.7 MB fixture of 2,000 COCO test images and captions,
embedded by the served model, is searched with the service's own index code on every push.
The build fails if Recall@10 falls more than a point below its baseline (92.15) or the
served HNSW index finds less than 95% of the exact top 10 (0.995 now).

The fast suite includes a regression test for each defect found in the MSc version:

- the index was reloaded or rebuilt on every query;
- text search read every embedding from disk per query;
- the index and the metadata drifted apart through file-name collisions;
- captions were dropped from search results;
- scores were not comparable;
- query images were saved into a public folder;
- the server ran in debug mode and leaked exception messages.
