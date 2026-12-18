// Typed calls to the search API (apps/api/main.py). Every call resolves to either the
// response body or an ApiError with the server's message, so pages only handle two cases.

export interface ImageInfo {
  id: number;
  filename: string;
  width: number;
  height: number;
  thumbnail_url: string;
  caption: string | null;
  colours: Record<string, number>;
  author: string | null;
  licence: string | null;
  source_url: string | null;
  categories: string[];
  labels: string[];
}

export interface Hit extends ImageInfo {
  score: number;
}

export interface Understanding {
  search_text: string;
  exclude: string[];
  source: "llm" | "fallback" | "skipped";
  error: string | null;
}

export interface SearchResponse {
  results: Hit[];
  timings_ms: Record<string, number>;
  understanding: Understanding | null;
  /** Set by this client: the answer came from the Cloudflare edge cache. */
  edgeCached?: boolean;
}

export interface GalleryResponse {
  results: ImageInfo[];
  next_cursor: number | null;
  total: number | null;
}

export interface Category {
  name: string;
  images: number;
}

export interface Stats {
  images: number;
  colours: { min_fraction: number; counts: Record<string, number> };
  categories?: { counts: Record<string, number> };
  shapes: Record<string, number> & { median_size?: [number, number] };
  licences: Record<string, number>;
  ingest?: {
    manifest: number;
    indexed: number;
    unsafe: number;
    duplicates: number;
    failed?: Record<string, number>;
  };
}

export interface CaptionResponse {
  caption: string;
  timings_ms: Record<string, number>;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code: string | null = null,
  ) {
    super(message);
  }
}

export const COLOURS = [
  "red", "orange", "yellow", "green", "cyan", "blue",
  "purple", "pink", "brown", "black", "grey", "white",
] as const;

export interface Filters {
  colour?: string;
  category?: string;
}

async function call<T>(input: string, init?: RequestInit): Promise<{ body: T; res: Response }> {
  let res: Response;
  try {
    res = await fetch(input, init);
  } catch {
    throw new ApiError("Network error: the search service could not be reached.", 0);
  }
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    // Not JSON (e.g. a gateway error page): reported below by status.
  }
  if (!res.ok) {
    const error = (body as { error?: { message?: string; code?: string } } | null)?.error;
    throw new ApiError(error?.message ?? `HTTP ${res.status}`, res.status, error?.code ?? null);
  }
  return { body: body as T, res };
}

function params(values: Record<string, string | number | boolean | undefined>): string {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(values)) if (v !== undefined && v !== "") p.set(k, String(v));
  return p.toString();
}

export async function searchText(
  q: string,
  filters: Filters,
  options: { hybrid: boolean; understand: boolean },
  k = 24,
): Promise<SearchResponse> {
  const query = params({
    q,
    k,
    ...filters,
    hybrid: options.hybrid || undefined,
    understand: options.understand || undefined,
  });
  const { body, res } = await call<SearchResponse>(`/api/v1/search/text?${query}`);
  return { ...body, edgeCached: res.headers.get("x-search-cache") === "hit" };
}

export async function searchImage(
  image: Blob,
  filters: Filters,
  text?: { q: string; weight: number },
  k = 24,
): Promise<SearchResponse> {
  const form = new FormData();
  form.set("image", image, "photo.jpg");
  form.set("k", String(k));
  for (const [key, value] of Object.entries(filters)) if (value) form.set(key, value);
  if (text) {
    form.set("q", text.q);
    form.set("text_weight", String(text.weight));
  }
  const path = text ? "/api/v1/search/combined" : "/api/v1/search/image";
  return (await call<SearchResponse>(path, { method: "POST", body: form })).body;
}

export async function browse(filters: Filters, k = 48): Promise<SearchResponse> {
  const url = filters.category
    ? `/api/v1/search/category?${params({ category: filters.category, k })}`
    : `/api/v1/search/colour?${params({ colour: filters.colour, k })}`;
  const { body, res } = await call<SearchResponse>(url);
  return { ...body, edgeCached: res.headers.get("x-search-cache") === "hit" };
}

export async function gallery(
  filters: Filters,
  after: number | null,
  limit = 48,
): Promise<GalleryResponse> {
  const query = params({ limit, ...filters, after: after ?? undefined });
  return (await call<GalleryResponse>(`/api/v1/gallery?${query}`)).body;
}

export async function categories(): Promise<Category[]> {
  return (await call<{ categories: Category[] }>("/api/v1/categories")).body.categories;
}

export async function stats(): Promise<Stats> {
  return (await call<Stats>("/api/v1/stats")).body;
}

export async function caption(image: Blob): Promise<CaptionResponse> {
  const form = new FormData();
  form.set("image", image, "photo.jpg");
  return (await call<CaptionResponse>("/api/v1/caption", { method: "POST", body: form })).body;
}

// The conversational search agent (POST /api/v1/agent): the whole conversation goes up each
// turn, with the photo ids shown after each reply, so the server keeps no state.

export interface AgentMessage {
  role: "user" | "assistant";
  content: string;
  results?: number[];
}

export interface ToolCall {
  name: "search_photos" | "search_similar" | "get_photo" | string;
  input: Record<string, unknown>;
  error: string | null;
}

export interface AgentResponse {
  reply: string;
  results: Hit[];
  agent: {
    source: "agent" | "fallback" | string;
    model: string;
    error: string | null;
    model_calls: number;
    tool_calls: ToolCall[];
    latency_ms: number;
    cost_usd: number;
  };
}

export async function agentTurn(messages: AgentMessage[]): Promise<AgentResponse> {
  const init = {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ messages }),
  };
  return (await call<AgentResponse>("/api/v1/agent", init)).body;
}

// Questions about the collection (GET /api/v1/ask): an answer read from the photos a search
// finds, each claim citing the photos that show it.

export interface AskResponse {
  answer: string;
  answerable: boolean;
  claims: { text: string; image_ids: number[] }[];
  results: Hit[];
  info: {
    source: "llm" | "fallback" | string;
    model: string;
    error: string | null;
    search_text: string;
    exclude: string[];
    latency_ms: Record<string, number>;
    cost_usd: number;
  };
}

export async function ask(q: string): Promise<AskResponse> {
  return (await call<AskResponse>(`/api/v1/ask?${params({ q })}`)).body;
}
