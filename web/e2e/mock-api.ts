import type { Page, Route } from "@playwright/test";

// A 1x1 grey PNG for every thumbnail.
const PIXEL = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAwS2OUAAAAABJRU5ErkJggg==",
  "base64",
);

export function hit(id: number, score = 0.2) {
  return {
    id,
    filename: `${id}.jpg`,
    width: 640,
    height: 480,
    thumbnail_url: `/thumbs/${id}.webp`,
    caption: null,
    colours: { red: 0.3 },
    author: `Photographer ${id}`,
    licence: "https://creativecommons.org/licenses/by/2.0/",
    source_url: `https://www.flickr.com/photos/example/${id}`,
    categories: ["vehicle", "city"],
    labels: ["Bus", "Street"],
    score,
  };
}

const hits = (start: number, n: number) => Array.from({ length: n }, (_, i) => hit(start + i, 0.2 - i * 0.001));

export interface Calls {
  uploads: { path: string; bytes: number; fields: string }[];
  agent: unknown[];
}

const json = (route: Route, body: unknown, status = 200) =>
  route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });

/** Answer every API call the app makes with canned data; returns what was sent. */
export async function mockApi(page: Page): Promise<Calls> {
  const calls: Calls = { uploads: [], agent: [] };
  await page.route("**/thumbs/**", (route) => route.fulfill({ status: 200, contentType: "image/png", body: PIXEL }));
  await page.route("**/api/v1/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    if (path === "/api/v1/categories") {
      return json(route, { categories: [{ name: "animal", images: 10 }, { name: "vehicle", images: 20 }] });
    }
    if (path === "/api/v1/search/text") {
      return json(route, { results: hits(100, 24), timings_ms: { encode: 150, search: 25, metadata: 2 }, understanding: null });
    }
    if (path === "/api/v1/search/image" || path === "/api/v1/search/combined") {
      const body = request.postDataBuffer() ?? Buffer.alloc(0);
      calls.uploads.push({ path, bytes: body.length, fields: body.toString("latin1") });
      return json(route, { results: hits(200, 24), timings_ms: { decode: 5, encode: 460, search: 20 }, understanding: null });
    }
    if (path === "/api/v1/gallery") {
      const after = url.searchParams.get("after");
      return json(route, { results: hits(after ? 400 : 300, 48), next_cursor: after ? null : 348, total: 96 });
    }
    if (path === "/api/v1/stats") {
      return json(route, {
        images: 990432,
        colours: { min_fraction: 0.15, counts: { grey: 592013, black: 441307 } },
        categories: { counts: { person: 468708, nature: 283200 } },
        shapes: { landscape: 737124, portrait: 206866, square: 46442, median_size: [680, 1024] },
        licences: { "https://creativecommons.org/licenses/by/2.0/": 990432 },
        ingest: { manifest: 1000000, indexed: 990432, unsafe: 9096, duplicates: 472, failed: {} },
      });
    }
    if (path === "/api/v1/agent") {
      calls.agent.push(request.postDataJSON());
      return json(route, {
        reply: "Here are red buses in London.",
        results: hits(500, 12),
        agent: {
          source: "agent",
          model: "claude-haiku-5-5",
          error: null,
          model_calls: 2,
          tool_calls: [{ name: "search_photos", input: { query: "a red bus in London", exclude: [], colour: "red", category: "any" }, error: null }],
          latency_ms: 2400,
          cost_usd: 0.0004,
        },
      });
    }
    if (path === "/api/v1/ask") {
      return json(route, {
        answer: "People ride snowmobiles and sleds.",
        answerable: true,
        claims: [{ text: "Snowmobiles cross open snow.", image_ids: [600, 601] }],
        results: hits(600, 12),
        info: { source: "llm", model: "claude-haiku-5-5", error: null, search_text: "people riding in the snow", exclude: [], latency_ms: { retrieve: 200, answer: 3200 }, cost_usd: 0.0004 },
      });
    }
    return json(route, { error: { code: "not_found", message: `no mock for ${path}` } }, 404);
  });
  return calls;
}
