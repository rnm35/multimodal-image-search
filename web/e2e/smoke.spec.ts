import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";
import { mockApi } from "./mock-api";

// WCAG 2.2 A and AA rules, as axe-core implements them.
const WCAG = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];

async function expectAccessible(page: Page) {
  const results = await new AxeBuilder({ page }).withTags(WCAG).analyze();
  const summary = results.violations.map((v) => `${v.id}: ${v.help} (${v.nodes.length}) ${v.nodes[0]?.target.join(" ")}`);
  expect(summary).toEqual([]);
}

async function expectNoSidewaysScroll(page: Page) {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
}

// Console errors fail the test: React errors, and anything the page's
// Content-Security-Policy blocks (vite.config.ts serves the API's policy).
const consoleErrors = new WeakMap<Page, string[]>();

test.beforeEach(async ({ page }) => {
  const errors: string[] = [];
  consoleErrors.set(page, errors);
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  page.on("pageerror", (error) => errors.push(error.message));
  await mockApi(page);
});

test.afterEach(async ({ page }) => {
  expect(consoleErrors.get(page)).toEqual([]);
});

test("text search shows credited results and their timings", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("searchbox", { name: "Describe an image" }).fill("a red bus in the rain");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.getByRole("status").filter({ hasText: "24 results" })).toContainText("encode 150 ms");
  const results = page.getByRole("list", { name: "Results", exact: true }).getByRole("listitem");
  await expect(results).toHaveCount(24);
  await expect(results.first().getByRole("link", { name: "Photographer 100" })).toHaveAttribute(
    "href",
    "https://www.flickr.com/photos/example/100",
  );
  await expectAccessible(page);
  await expectNoSidewaysScroll(page);
});

test("the landing page shows saved photos while the service is still starting", async ({ page, isMobile }) => {
  await page.route("**/api/v1/**", () => {}); // a cold service: nothing is answered
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Search a million photos by describing them" })).toBeVisible();
  const photos = page.getByRole("list", { name: /^Top results for/ }).getByRole("img");
  await expect(photos).toHaveCount(isMobile ? 6 : 12);
  // The photos start on the first screen, without scrolling. The margin allows for fonts that
  // differ between systems: on Linux the text above them is about 10 px taller than on Windows.
  const top = (await photos.first().boundingBox())!.y;
  expect(top).toBeLessThan(page.viewportSize()!.height - 60);
  const loaded = () => photos.evaluateAll((all) => all.every((i) => (i as HTMLImageElement).naturalWidth > 1));
  await expect.poll(loaded).toBe(true);
  await expect(page.getByRole("checkbox", { name: "Rewrite with AI" })).toBeVisible();
  await expect(page.getByRole("contentinfo")).toContainText("Built by Manraj Sandhu");
  await expectAccessible(page);
  await expectNoSidewaysScroll(page);
  await page.emulateMedia({ colorScheme: "dark" });
  await expectAccessible(page);
  await page.getByRole("link", { name: "See how each number was measured" }).click();
  await expect(page.getByRole("heading", { name: "Embedding models" })).toBeVisible();
});

test("an example search replaces the landing page", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "a red double-decker bus in the rain" }).click();
  await expect(page.getByRole("list", { name: "Results", exact: true }).getByRole("listitem")).toHaveCount(24);
  await expect(page.getByRole("heading", { name: "Search a million photos by describing them" })).toHaveCount(0);
  await expect(page.getByRole("list", { name: /^Top results for/ })).toHaveCount(0);
});

// The model behind the AI features is named on the Evaluation page and in the docs only.
test("pages other than the evaluation say AI, not a model's name", async ({ page }) => {
  const VENDOR = /claude|haiku|sonnet|anthropic/i;
  const main = page.getByRole("main");
  await page.goto("/");
  await expect(main).toContainText("Go further with AI");
  await expect(main).not.toContainText(VENDOR);
  await page.goto("/#/agent");
  await page.getByRole("textbox", { name: "Your message" }).fill("red buses");
  await page.getByRole("button", { name: "Send" }).click();
  await expect(main).toContainText("2 model calls");
  await expect(main).not.toContainText(VENDOR);
  await page.goto("/#/ask");
  await page.getByRole("button", { name: "What do people ride in the snow?" }).click();
  await expect(main).toContainText("People ride snowmobiles and sleds.");
  await expect(main).not.toContainText(VENDOR);
  for (const [hash, text] of [["gallery", "Photographer 300"], ["stats", "Licences"]] as const) {
    await page.goto(`/#/${hash}`);
    await expect(main).toContainText(text);
    await expect(main).not.toContainText(VENDOR);
  }
});

test("the Agent and Ask examples are filled in, not sent", async ({ page }) => {
  const sent: string[] = [];
  page.on("request", (r) => {
    if (/\/api\/v1\/(agent|ask)/.test(r.url())) sent.push(r.url());
  });
  await page.goto("/");
  await page.getByRole("link", { name: /cosy reading corner/ }).click();
  await expect(page.getByRole("textbox", { name: "Your message" })).toHaveValue(/^A cosy reading corner/);
  await page.goBack();
  await page.getByRole("link", { name: /street markets/ }).click();
  await expect(page.getByRole("searchbox", { name: "Your question" })).toHaveValue(/street markets\?$/);
  await expect(page.getByRole("button", { name: "Ask", exact: true })).toBeEnabled();
  expect(sent).toEqual([]);
});

test("a large photo is shrunk in the browser before upload", async ({ page }) => {
  const calls = await mockApi(page);
  await page.goto("/");
  // A 3000 x 2000 PNG of random noise (barely compressible: several MB), made in the page
  // and handed to the file input there, as choosing it would.
  const originalBytes = await page.evaluate(async () => {
    const canvas = document.createElement("canvas");
    canvas.width = 3000;
    canvas.height = 2000;
    const ctx = canvas.getContext("2d")!;
    const image = ctx.createImageData(3000, 2000);
    for (let i = 0; i < image.data.length; i += 65536) {
      crypto.getRandomValues(image.data.subarray(i, i + 65536));
    }
    for (let i = 3; i < image.data.length; i += 4) image.data[i] = 255; // opaque
    ctx.putImageData(image, 0, 0);
    const blob = await new Promise<Blob>((resolve) => canvas.toBlob((b) => resolve(b!), "image/png"));
    const input = document.querySelector<HTMLInputElement>('input[type="file"]')!;
    const transfer = new DataTransfer();
    transfer.items.add(new File([blob], "big.png", { type: "image/png" }));
    input.files = transfer.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
    return blob.size;
  });
  await expect(page.getByRole("img", { name: "The photo to search with" })).toBeVisible();
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.getByRole("list", { name: "Results", exact: true }).getByRole("listitem")).toHaveCount(24);
  expect(calls.uploads).toHaveLength(1);
  expect(calls.uploads[0]!.path).toBe("/api/v1/search/image");
  expect(originalBytes).toBeGreaterThan(5_000_000);
  expect(calls.uploads[0]!.bytes).toBeLessThan(originalBytes / 10);
  expect(calls.uploads[0]!.fields).toContain("image/jpeg");
  await expectAccessible(page);
});

test("the agent page holds a conversation", async ({ page }) => {
  const calls = await mockApi(page);
  await page.goto("/#/agent");
  await page.getByRole("textbox", { name: "Your message" }).fill("red buses in London");
  await page.getByRole("button", { name: "Send" }).click();
  await expect(page.getByText("Here are red buses in London.")).toBeVisible();
  await expect(page.getByRole("list", { name: "What the agent did" })).toContainText("Searched for “a red bus in London” (red)");
  await expect(page.getByRole("list", { name: "Results", exact: true }).getByRole("listitem")).toHaveCount(12);
  expect(calls.agent).toEqual([{ messages: [{ role: "user", content: "red buses in London" }] }]);
  await expectAccessible(page);
  await expectNoSidewaysScroll(page);
});

test("the ask page shows cited claims", async ({ page }) => {
  await page.goto("/#/ask");
  await page.getByRole("button", { name: "What do people ride in the snow?" }).click();
  await expect(page.getByText("People ride snowmobiles and sleds.")).toBeVisible();
  await page.getByRole("button", { name: "Show photo #601" }).click();
  await expect(page.locator("#photo-601")).toHaveClass(/highlight/);
  await expect(page.locator(".card.marked")).toHaveCount(2);
  await expectAccessible(page);
  await expectNoSidewaysScroll(page);
});

test("the gallery loads more photos", async ({ page }) => {
  await page.goto("/#/gallery");
  const results = page.getByRole("list", { name: "Results", exact: true }).getByRole("listitem");
  await expect(results).toHaveCount(48);
  await page.getByRole("button", { name: "Load more" }).click();
  await expect(results).toHaveCount(96);
  await expect(page.getByRole("button", { name: "Load more" })).toHaveCount(0);
  await expectAccessible(page);
  await expectNoSidewaysScroll(page);
});

test("the collection page shows its tables", async ({ page }) => {
  await page.goto("/#/stats");
  await expect(page.getByRole("heading", { name: "Licences" })).toBeVisible();
  await expect(page.getByRole("main").getByText(/^990,432 photos · median size/)).toBeVisible();
  await expectAccessible(page);
  await expectNoSidewaysScroll(page);
});

test("the evaluation page links its numbers to their files", async ({ page }) => {
  await page.goto("/#/eval");
  await expect(page.getByRole("heading", { name: "Embedding models" })).toBeVisible();
  await expect(page.getByRole("img", { name: /Recall@10 against median search time/ })).toBeVisible();
  const link = page.getByRole("link", { name: "eval/ann/train1m.json" });
  await expect(link).toHaveAttribute("href", /github\.com\/.*\/eval\/ann\/train1m\.json$/);
  await expectAccessible(page);
  await expectNoSidewaysScroll(page);
});

test("pages are reachable from the navigation by keyboard", async ({ page }) => {
  await page.goto("/");
  const nav = page.getByRole("navigation", { name: "Pages" });
  await nav.getByRole("link", { name: "Ask" }).focus();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/#\/ask$/);
  await expect(nav.getByRole("link", { name: "Ask" })).toHaveAttribute("aria-current", "page");
});
