import { useEffect, useState } from "react";
import { type Category, categories as loadCategories } from "./api";
import { AskPage } from "./AskPage";
import { ChatPage } from "./ChatPage";
import { EvalPage } from "./EvalPage";
import { GalleryPage } from "./GalleryPage";
import { SearchPage } from "./SearchPage";
import { StatsPage } from "./StatsPage";

const PAGES = {
  search: "Search",
  agent: "Agent",
  ask: "Ask",
  gallery: "Gallery",
  stats: "Collection",
  eval: "Evaluation",
} as const;
type Page = keyof typeof PAGES;

const pageFromHash = (): Page => {
  const name = window.location.hash.replace(/^#\/?/, "");
  return name in PAGES ? (name as Page) : "search";
};

export function App() {
  const [page, setPage] = useState<Page>(pageFromHash);
  const [categories, setCategories] = useState<Category[]>([]);
  const [waking, setWaking] = useState(false);

  useEffect(() => {
    const onHash = () => setPage(pageFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  // The categories request doubles as the wake-up call: after a quiet spell the service
  // starts cold (about 9 s), and starting it now overlaps that with typing the first search.
  useEffect(() => {
    const slow = window.setTimeout(() => setWaking(true), 1500);
    loadCategories()
      .then(setCategories, () => {})
      .finally(() => {
        window.clearTimeout(slow);
        setWaking(false);
      });
  }, []);

  return (
    <div className="app">
      <header>
        <h1>
          <a href="#/search">Image search</a>
        </h1>
        <nav aria-label="Pages">
          {(Object.keys(PAGES) as Page[]).map((name) => (
            <a key={name} href={`#/${name}`} aria-current={page === name ? "page" : undefined}>
              {PAGES[name]}
            </a>
          ))}
        </nav>
      </header>
      {waking && (
        <p className="banner" role="status">
          Starting the search service; after a quiet spell this takes a few seconds…
        </p>
      )}
      <main>
        {page === "search" && <SearchPage categories={categories} waking={waking} />}
        {page === "agent" && <ChatPage />}
        {page === "ask" && <AskPage />}
        {page === "gallery" && <GalleryPage categories={categories} />}
        {page === "stats" && <StatsPage />}
        {page === "eval" && <EvalPage />}
      </main>
      <footer>
        990,432 photos from{" "}
        <a href="https://storage.googleapis.com/openimages/web/index.html" target="_blank" rel="noopener noreferrer">
          Open Images
        </a>
        , each credited to its author under its licence. Searches are not logged.{" "}
        <a href="https://github.com/rnm35/multimodal-image-search" target="_blank" rel="noopener noreferrer">
          Source code
        </a>
      </footer>
    </div>
  );
}
