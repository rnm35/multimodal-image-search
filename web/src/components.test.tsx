import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Hit } from "./api";
import { AskPage } from "./AskPage";
import { ChatPage } from "./ChatPage";
import { Results } from "./Results";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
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
