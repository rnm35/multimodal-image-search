import { type FormEvent, useEffect, useRef, useState } from "react";
import {
  ApiError,
  browse,
  caption,
  COLOURS,
  type Category,
  type Filters,
  type SearchResponse,
  searchImage,
  searchText,
} from "./api";
import { resizeImage } from "./resize";
import { Results } from "./Results";

type Status = { kind: "idle" | "busy" | "error" | "done"; text: string };

/** The status line under the search box: counts, timings, and what was searched for. */
export function describe(response: SearchResponse): string {
  const n = `${response.results.length} results`;
  const timings = Object.entries(response.timings_ms)
    .map(([name, ms]) => `${name} ${ms.toFixed(0)} ms`)
    .join(" · ");
  const parts = [n];
  if (response.edgeCached) parts.push(`from the edge cache (first search: ${timings})`);
  else if (timings) parts.push(timings);
  const u = response.understanding;
  if (u?.source === "llm") {
    const without = u.exclude.length ? `, without ${u.exclude.join("; ")}` : "";
    parts.unshift(`Searched for “${u.search_text}”${without}`);
  } else if (u?.source === "fallback") {
    parts.unshift(`Searched as typed (${u.error ?? "rewrite unavailable"})`);
  }
  return parts.join(" · ");
}

export function SearchPage({ categories, waking }: { categories: Category[]; waking: boolean }) {
  const [q, setQ] = useState("");
  const [photo, setPhoto] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [weight, setWeight] = useState(0.75);
  const [filters, setFilters] = useState<Filters>({});
  const [hybrid, setHybrid] = useState(false);
  const [understand, setUnderstand] = useState(false);
  const [offered, setOffered] = useState({ hybrid: true, understand: true });
  const [results, setResults] = useState<SearchResponse | null>(null);
  const [status, setStatus] = useState<Status>({ kind: "idle", text: "" });
  const [captionText, setCaptionText] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!photo) return setPreview(null);
    const url = URL.createObjectURL(photo);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [photo]);

  async function run(task: () => Promise<SearchResponse>) {
    setStatus({ kind: "busy", text: waking ? "Searching… (the service is starting)" : "Searching…" });
    try {
      const response = await task();
      setResults(response);
      setStatus({ kind: "done", text: describe(response) });
    } catch (error) {
      if (error instanceof ApiError && error.code === "no_labels") {
        setOffered((o) => ({ ...o, hybrid: false }));
        setHybrid(false);
        setStatus({ kind: "error", text: "Label matching is not available here; search again." });
        return;
      }
      if (error instanceof ApiError && error.code === "no_understanding") {
        setOffered((o) => ({ ...o, understand: false }));
        setUnderstand(false);
        setStatus({ kind: "error", text: "Claude rewriting is not available here; search again." });
        return;
      }
      setStatus({ kind: "error", text: error instanceof Error ? error.message : String(error) });
    }
  }

  function onSubmit(event: FormEvent) {
    event.preventDefault();
    const text = q.trim();
    if (!photo && !text) {
      setStatus({ kind: "error", text: "Describe an image, choose a photo, or both." });
      return;
    }
    if (!photo) {
      void run(() => searchText(text, filters, { hybrid, understand }));
      return;
    }
    void run(async () => {
      const image = await resizeImage(photo);
      return searchImage(image, filters, text ? { q: text, weight } : undefined);
    });
  }

  async function onCaption() {
    if (!photo) return;
    setCaptionText("Captioning… (the first caption can take a while)");
    try {
      const response = await caption(await resizeImage(photo));
      const seconds = ((response.timings_ms.total ?? 0) / 1000).toFixed(1);
      setCaptionText(`“${response.caption}” (BLIP, ${seconds} s)`);
    } catch (error) {
      setCaptionText(error instanceof Error ? error.message : String(error));
    }
  }

  function onBrowse() {
    if (!filters.colour && !filters.category) {
      setStatus({ kind: "error", text: "Pick a colour or a category first." });
      return;
    }
    void run(() => browse(filters));
  }

  const busy = status.kind === "busy";
  return (
    <>
      <form className="search" onSubmit={onSubmit} aria-label="Search">
        <div className="row">
          <input
            type="search"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Describe an image, e.g. a red double-decker bus in the rain"
            aria-label="Describe an image"
            maxLength={300}
          />
          <button type="submit" disabled={busy}>
            Search
          </button>
        </div>
        <div className="row options">
          <label className="file">
            <input
              ref={fileInput}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={(e) => {
                setPhoto(e.target.files?.[0] ?? null);
                setCaptionText(null);
              }}
            />
            {photo ? "Change photo" : "Search with a photo"}
          </label>
          {photo && (
            <>
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  setPhoto(null);
                  if (fileInput.current) fileInput.current.value = "";
                }}
              >
                Remove photo
              </button>
              <button type="button" className="secondary" onClick={onCaption}>
                Caption it
              </button>
            </>
          )}
          {!photo && offered.hybrid && (
            <label title="Also match the words against the photos' Open Images labels. Helps long, detailed descriptions.">
              <input type="checkbox" checked={hybrid} onChange={(e) => setHybrid(e.target.checked)} />{" "}
              Match labels too
            </label>
          )}
          {!photo && offered.understand && (
            <label title="Claude rewrites conversational queries and negations (“a cat that is not black”) into a plain description first.">
              <input
                type="checkbox"
                checked={understand}
                onChange={(e) => setUnderstand(e.target.checked)}
              />{" "}
              Rewrite with Claude
            </label>
          )}
        </div>
        {photo && preview && (
          <div className="row photo">
            <img src={preview} alt="The photo to search with" />
            {q.trim() && (
              <label className="mix">
                Photo
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={weight}
                  onChange={(e) => setWeight(Number(e.target.value))}
                  aria-label="Balance between the photo and the text"
                />
                Text
              </label>
            )}
          </div>
        )}
        <div className="row options">
          <label>
            Colour{" "}
            <select
              value={filters.colour ?? ""}
              onChange={(e) => setFilters({ ...filters, colour: e.target.value || undefined })}
            >
              <option value="">any</option>
              {COLOURS.map((c) => (
                <option key={c}>{c}</option>
              ))}
            </select>
          </label>
          <label>
            Category{" "}
            <select
              value={filters.category ?? ""}
              onChange={(e) => setFilters({ ...filters, category: e.target.value || undefined })}
            >
              <option value="">any</option>
              {categories.map((c) => (
                <option key={c.name}>{c.name}</option>
              ))}
            </select>
          </label>
          <button type="button" className="secondary" onClick={onBrowse} disabled={busy}>
            Browse
          </button>
        </div>
      </form>
      {captionText && <p className="note">{captionText}</p>}
      <p className={`status ${status.kind}`} role="status" aria-live="polite">
        {status.text}
      </p>
      {results && <Results images={results.results} />}
    </>
  );
}
