import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Hit } from "./api";
import { App } from "./App";
import { AskPage } from "./AskPage";
import { ChatPage } from "./ChatPage";
import { metrics, SEARCHES } from "./Landing";
import saved from "./landing/photos.json";
import { Results } from "./Results";
import { SearchPage } from "./SearchPage";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.location.hash = "";
});

function hit(id: number, extra: Partial<Hit> = {}): Hit {
  return {
    id,
    filename: `${id}.jpg`,
    width: 640,
    height: 480,
    thumbnail_url: `/thumbs/${id}.webp`,
    caption: null,
    colours: {},
    author: "A. Photographer",
    licence: "https://creativecommons.org/licenses/by/2.0/",
    source_url: `https://www.flickr.com/photos/x/${id}`,
    categories: ["animal"],
    labels: ["Dog", "Beach"],
    score: 0.5,
    ...extra,
  };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

describe("Results", () => {
  it("credits each photo, linking only https sources", () => {
    render(<Results images={[hit(1), hit(2, { source_url: "javascript:alert(1)" })]} />);
    const cards = screen.getAllByRole("listitem");
    expect(within(cards[0]!).getByRole("link", { name: "A. Photographer" })).toHaveProperty(
      "href",
      "https://www.flickr.com/photos/x/1",
    );
    expect(within(cards[0]!).getByRole("link", { name: "CC BY 2.0" })).toBeTruthy();
    expect(within(cards[1]!).queryByRole("link")).toBeNull(); // unsafe source: no credit link
  });

  it("numbers photos and marks the cited ones when asked", () => {
    render(<Results images={[hit(1), hit(2)]} numbered marked={new Set([2])} highlight={2} />);
    const cards = screen.getAllByRole("listitem");
    expect(cards[0]!.textContent).toMatch(/^1\./);
    expect(cards[1]!.className).toContain("marked");
    expect(cards[1]!.className).toContain("highlight");
    expect(cards[0]!.className).not.toContain("marked");
  });
});

describe("ChatPage", () => {
  it("sends the whole conversation, with the photos shown after each reply", async () => {
    const replies = [
      { reply: "Here are dogs.", results: [hit(11), hit(12)], agent: { source: "agent", model: "m", error: null, model_calls: 2, tool_calls: [{ name: "search_photos", input: { query: "dogs", exclude: [], colour: "any", category: "any" }, error: null }], latency_ms: 1200, cost_usd: 0.0004 } },
      { reply: "Only black ones.", results: [hit(13)], agent: { source: "agent", model: "m", error: null, model_calls: 1, tool_calls: [], latency_ms: 800, cost_usd: 0.0002 } },
    ];
    const bodies: unknown[] = [];
    vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
      bodies.push(JSON.parse(String(init.body)));
      return json(replies[bodies.length - 1]);
    });
    const user = userEvent.setup();
    render(<ChatPage />);
    await user.type(screen.getByRole("textbox", { name: "Your message" }), "dogs{Enter}");
    expect(await screen.findByText("Here are dogs.")).toBeTruthy();
    expect(screen.getByText("Searched for “dogs”")).toBeTruthy();
    await user.type(screen.getByRole("textbox", { name: "Your message" }), "only black ones{Enter}");
    expect(await screen.findByText("Only black ones.")).toBeTruthy();
    expect(bodies[1]).toEqual({
      messages: [
        { role: "user", content: "dogs" },
        { role: "assistant", content: "Here are dogs.", results: [11, 12] },
        { role: "user", content: "only black ones" },
      ],
    });
  });

  it("gives the message back when a turn fails", async () => {
    vi.stubGlobal("fetch", async () => json({ error: { code: "internal", message: "boom" } }, 500));
    const user = userEvent.setup();
    render(<ChatPage />);
    const box = screen.getByRole("textbox", { name: "Your message" });
    await user.type(box, "cats{Enter}");
    expect(await screen.findByRole("alert")).toHaveProperty("textContent", "boom");
    expect((box as HTMLInputElement).value).toBe("cats");
    expect(screen.queryByText("cats", { selector: ".bubble" })).toBeNull();
  });

  it("says plainly when the agent is switched off", async () => {
    vi.stubGlobal("fetch", async () => json({ error: { code: "no_agent", message: "not enabled here" } }, 400));
    const user = userEvent.setup();
    render(<ChatPage />);
    await user.click(screen.getByRole("button", { name: "Photos of a dog on a beach" }));
    expect(await screen.findByText(/not switched on for this site/)).toBeTruthy();
  });
});

describe("AskPage", () => {
  it("shows each claim with thumbnails of the photos it cites", async () => {
    vi.stubGlobal("fetch", async (url: string) => {
      expect(url).toBe("/api/v1/ask?q=what+do+people+ride%3F");
      return json({
        answer: "People ride sleds.",
        answerable: true,
        claims: [{ text: "Sleds are ridden on snow.", image_ids: [21, 22] }],
        results: [hit(21), hit(22), hit(23)],
        info: { source: "llm", model: "claude-haiku-5-5", error: null, search_text: "people riding in snow", exclude: [], latency_ms: { retrieve: 200, answer: 3000 }, cost_usd: 0.0004 },
      });
    });
    const user = userEvent.setup();
    render(<AskPage />);
    await user.type(screen.getByRole("searchbox", { name: "Your question" }), "what do people ride?{Enter}");
    expect(await screen.findByText("People ride sleds.")).toBeTruthy();
    const claims = screen.getByRole("list", { name: "Claims and the photos they cite" });
    expect(within(claims).getAllByRole("button", { name: /Show photo/ })).toHaveLength(2);
    expect(screen.getByText(/2 cited, outlined/)).toBeTruthy();
    expect(screen.getByText(/claude-haiku-5-5 · 3\.2 s/)).toBeTruthy();
  });

  it("shows the photos without an answer when Claude is unavailable", async () => {
    vi.stubGlobal("fetch", async () =>
      json({
        answer: "",
        answerable: false,
        claims: [],
        results: [hit(31)],
        info: { source: "fallback", model: "m", error: "daily budget reached", search_text: "q", exclude: [], latency_ms: {}, cost_usd: 0 },
      }),
    );
    const user = userEvent.setup();
    render(<AskPage />);
    await user.click(screen.getByRole("button", { name: "What do people ride in the snow?" }));
    expect(await screen.findByText(/No answer this time \(daily budget reached\)/)).toBeTruthy();
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
  });
});

describe("Landing page", () => {
  const page = () => render(<SearchPage categories={[{ name: "animal", images: 1 }]} waking={false} />);
  const heading = () => screen.queryByRole("heading", { name: "Search a million photos by describing them" });

  it("credits every saved photo and describes it", () => {
    page();
    const list = screen.getByRole("list", { name: `Top results for “${saved.query}”` });
    const cards = within(list).getAllByRole("listitem");
    expect(cards).toHaveLength(12);
    cards.forEach((card, i) => {
      const photo = saved.photos[i]!;
      expect(within(card).getByRole("img", { name: photo.alt }).getAttribute("src")).toContain(`${photo.id}.webp`);
      expect(within(card).getByRole("link", { name: photo.author })).toHaveProperty("href", photo.source_url);
      expect(within(card).getByRole("link", { name: "CC BY 2.0" })).toHaveProperty("href", photo.licence);
    });
  });

  it("runs an example as a plain search, then gives way to the results", async () => {
    const urls: string[] = [];
    let answer!: (r: Response) => void;
    vi.stubGlobal("fetch", (url: string) => {
      urls.push(url);
      return new Promise<Response>((resolve) => (answer = resolve));
    });
    const user = userEvent.setup();
    page();
    await user.click(screen.getByText("Options"));
    await user.selectOptions(screen.getByRole("combobox", { name: "Colour" }), "red");
    expect(screen.getByText("Options (1 on)")).toBeTruthy();
    await user.click(screen.getByRole("button", { name: SEARCHES[1]! }));
    expect(heading()).toBeTruthy(); // still there while a cold service starts
    answer(json({ results: [hit(1)], timings_ms: {}, understanding: null }));
    expect(await screen.findByRole("list", { name: "Results" })).toBeTruthy();
    expect(heading()).toBeNull();
    expect(screen.queryByRole("button", { name: SEARCHES[1]! })).toBeNull();
    expect((screen.getByRole("searchbox") as HTMLInputElement).value).toBe(SEARCHES[1]);
    expect(urls).toEqual([`/api/v1/search/text?${new URLSearchParams({ q: SEARCHES[1]!, k: "24" })}`]);
    expect(document.activeElement).toBe(screen.getByRole("status"));
  });

  it("stays when a search fails", async () => {
    vi.stubGlobal("fetch", async () => json({ error: { code: "internal", message: "boom" } }, 500));
    const user = userEvent.setup();
    page();
    await user.click(screen.getByRole("button", { name: SEARCHES[0]! }));
    expect(await screen.findByText("boom")).toBeTruthy();
    expect(heading()).toBeTruthy();
  });

  it("comes back when the site name is clicked", async () => {
    vi.stubGlobal("fetch", async (url: string) =>
      json(url.includes("categories") ? { categories: [] } : { results: [hit(1)], timings_ms: {}, understanding: null }),
    );
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: SEARCHES[0]! }));
    expect(await screen.findByRole("list", { name: "Results" })).toBeTruthy();
    await user.click(screen.getByRole("link", { name: "Image search" }));
    expect(heading()).toBeTruthy();
  });

  it("quotes the Evaluation page's numbers", () => {
    expect(metrics().map((m) => m.value)).toEqual(["187 ms", "97%", "77 → 91", "83%"]);
    for (const m of metrics()) for (const bar of m.bars) expect(bar.size).toBeLessThanOrEqual(m.max);
  });
});
