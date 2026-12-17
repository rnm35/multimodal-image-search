import { useCallback, useEffect, useState } from "react";
import { COLOURS, type Category, type Filters, gallery, type ImageInfo } from "./api";
import { Results } from "./Results";

const fmt = (n: number) => n.toLocaleString("en-GB");

export function GalleryPage({ categories }: { categories: Category[] }) {
  const [filters, setFilters] = useState<Filters>({});
  const [images, setImages] = useState<ImageInfo[]>([]);
  const [cursor, setCursor] = useState<number | null>(null);
  const [total, setTotal] = useState<number | null>(null);
  const [status, setStatus] = useState("Loading…");

  const load = useCallback(
    async (after: number | null) => {
      setStatus("Loading…");
      try {
        const page = await gallery(filters, after);
        setImages((prev) => (after === null ? page.results : [...prev, ...page.results]));
        setCursor(page.next_cursor);
        setTotal(page.total);
        setStatus("");
      } catch (error) {
        setStatus(error instanceof Error ? error.message : String(error));
      }
    },
    [filters],
  );

  useEffect(() => {
    void load(null);
  }, [load]);

  return (
    <>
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
      </div>
      <p className="status" role="status" aria-live="polite">
        {status ||
          `${fmt(images.length)} of ${total === null ? "?" : fmt(total)} photos, in collection order`}
      </p>
      <Results images={images} />
      {cursor !== null && (
        <button type="button" className="more secondary" onClick={() => void load(cursor)}>
          Load more
        </button>
      )}
    </>
  );
}
