import { afterEach, describe as group, expect, it, vi } from "vitest";
import { ApiError, agentTurn, searchText } from "./api";
import { describeTool } from "./ChatPage";
import { fitWithin, MAX_SIDE } from "./resize";
import { describe } from "./SearchPage";

function respond(body: unknown, init: { status?: number; headers?: Record<string, string> } = {}) {
  return new Response(JSON.stringify(body), {
    status: init.status ?? 200,
    headers: { "content-type": "application/json", ...init.headers },
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

group("fitWithin", () => {
  it("shrinks the long side to the limit and keeps the shape", () => {
    expect(fitWithin(3000, 2250)).toEqual([MAX_SIDE, 480]);
    expect(fitWithin(1000, 4000)).toEqual([160, 640]);
  });

  it("never enlarges a small photo", () => {
    expect(fitWithin(300, 200)).toEqual([300, 200]);
  });

  it("keeps at least one pixel on a very thin photo", () => {
    expect(fitWithin(10_000, 1)).toEqual([640, 1]);
  });
});

group("describeTool", () => {
  it("describes a search with exclusions and filters", () => {
    const text = describeTool({
      name: "search_photos",
      input: { query: "a black dog", exclude: ["a white dog"], colour: "black", category: "any" },
      error: null,
    });
    expect(text).toBe("Searched for “a black dog”, without a white dog (black)");
  });

  it("describes a similar-photo search and a failed call", () => {
    expect(
      describeTool({ name: "search_similar", input: { image_id: 12, change: "at night", colour: "any", category: "any" }, error: null }),
    ).toBe("Looked for photos like #12, at night");
    expect(describeTool({ name: "get_photo", input: { image_id: 5 }, error: "no such photo" })).toBe(
      "Checked the labels of photo #5 (failed: no such photo)",
    );
  });
});

group("describe (search status line)", () => {
  const base = { results: [], timings_ms: { encode: 150.4, search: 3.2 }, understanding: null };

  it("lists the stage timings", () => {
    expect(describe(base)).toBe("0 results · encode 150 ms · search 3 ms");
  });

  it("says when the answer came from the edge cache", () => {
    expect(describe({ ...base, edgeCached: true })).toBe(
      "0 results · from the edge cache (first search: encode 150 ms · search 3 ms)",
    );
  });

  it("shows what Claude rewrote the query to, or why it did not", () => {
    const rewritten = { search_text: "a cat", exclude: ["a black cat"], source: "llm" as const, error: null };
    expect(describe({ ...base, understanding: rewritten })).toMatch(/^Searched for “a cat”, without a black cat · /);
    const fallback = { search_text: "x", exclude: [], source: "fallback" as const, error: "budget reached" };
    expect(describe({ ...base, understanding: fallback })).toMatch(/^Searched as typed \(budget reached\)/);
  });
});

group("api", () => {
  it("builds the text search URL and reads the edge cache header", async () => {
    const fetch = vi.fn(async () =>
      respond({ results: [], timings_ms: {}, understanding: null }, { headers: { "x-search-cache": "hit" } }),
    );
    vi.stubGlobal("fetch", fetch);
    const out = await searchText("  red bus ", { colour: "red" }, { hybrid: false, understand: true });
    expect(out.edgeCached).toBe(true);
    const url = new URL(String((fetch.mock.calls[0] as unknown[])[0]), "http://x");
    expect(url.pathname).toBe("/api/v1/search/text");
    expect(Object.fromEntries(url.searchParams)).toEqual({ q: "  red bus ", k: "24", colour: "red", understand: "true" });
  });

  it("turns an API error into an ApiError with its code", async () => {
    vi.stubGlobal("fetch", async () => respond({ error: { code: "no_agent", message: "not enabled" } }, { status: 400 }));
    const error = await agentTurn([{ role: "user", content: "hi" }]).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).code).toBe("no_agent");
    expect((error as ApiError).status).toBe(400);
    expect((error as ApiError).message).toBe("not enabled");
  });

  it("reports a gateway page or a dropped connection plainly", async () => {
    vi.stubGlobal("fetch", async () => new Response("<html>Bad gateway</html>", { status: 502 }));
    await expect(searchText("x", {}, { hybrid: false, understand: false })).rejects.toThrow("HTTP 502");
    vi.stubGlobal("fetch", async () => {
      throw new TypeError("Failed to fetch");
    });
    await expect(searchText("x", {}, { hybrid: false, understand: false })).rejects.toThrow(/Network error/);
  });
});
