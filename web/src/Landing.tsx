import summary from "./eval-summary.json";
import saved from "./landing/photos.json";
import { Credit } from "./Results";

// The landing page's photos ship with the app (scripts/save_landing.py), so they appear at
// once even while the search service is starting.
const FILES = import.meta.glob<string>("./landing/*.webp", { eager: true, query: "?url", import: "default" });

// Each was tried on the live site, and its top results checked by eye.
export const SEARCHES = [
  "a red double-decker bus in the rain",
  "northern lights over a cabin",
  "a dog catching a frisbee in mid-air",
  "hot air balloons at sunrise",
];
export const AGENT_EXAMPLE = "A cosy reading corner, but with no people in it";
export const ASK_EXAMPLE = "What are people selling at street markets?";

const PHOTOS = summary.ann.served.images.toLocaleString("en-GB");

export function Hero() {
  return (
    <div className="hero">
      <h2>Search a million photos by describing them</h2>
      <p>
        Type what you want to see. An AI model matches the meaning of your words to what {PHOTOS} photos
        show, so it needs no tags or captions.
      </p>
    </div>
  );
}

interface Metric {
  value: string;
  label: string;
  /** The same numbers as bars, drawn from zero; the first is this site's. */
  bars: { name: string; size: number; text: string }[];
  max: number;
}

/** Headline numbers, read from the results behind the Evaluation page so they cannot drift. */
export function metrics(): Metric[] {
  const { models, ann, agent, serving } = summary;
  const holidays = (encoder: string) => models.rows.find((r) => r.encoder === encoder)!.holidays_map!.value;
  const now = holidays("siglip2-vit-b-16-vocab8");
  const before = holidays("resnet50-msc");
  const { total_p50, stages } = serving.stages.text;
  const pct = (x: number) => `${Math.round(100 * x)}%`;
  return [
    {
      value: `${Math.round(total_p50)} ms`,
      label: "Typical text search on the server, once it is awake",
      max: total_p50,
      bars: [
        { name: "Understanding the words", size: stages.encode, text: `${Math.round(stages.encode)} ms` },
        { name: "Searching the photos", size: stages.search, text: `${Math.round(stages.search)} ms` },
      ],
    },
    {
      value: pct(ann.served.recall),
      label: "Of the true 10 best matches found, without checking every photo",
      max: 1,
      bars: [
        { name: "Fast index, used here", size: ann.served.recall, text: pct(ann.served.recall) },
        { name: "Checking every photo", size: 1, text: "100%" },
      ],
    },
    {
      value: `${Math.round(before)} → ${Math.round(now)}`,
      label: "Photo-matching score out of 100, up from my MSc version (Holidays benchmark, mAP)",
      max: 100,
      bars: [
        { name: "This site", size: now, text: now.toFixed(1) },
        { name: "MSc version", size: before, text: before.toFixed(1) },
      ],
    },
    {
      value: pct(agent.haiku_p10),
      label: `Of the agent’s top 10 photos judged relevant, over ${agent.tasks} test conversations`,
      max: 1,
      bars: [
        { name: "Search agent", size: agent.haiku_p10, text: pct(agent.haiku_p10) },
        { name: "Best search without it", size: agent.best_plain_p10, text: pct(agent.best_plain_p10) },
      ],
    },
  ];
}

export function Examples({ onSearch, busy }: { onSearch: (q: string) => void; busy: boolean }) {
  return (
    <section className="try" aria-labelledby="try-title">
      <h3 id="try-title" className="subhead">Try one</h3>
      <div className="chips">
        {SEARCHES.map((q) => (
          <button key={q} type="button" className="secondary" disabled={busy} onClick={() => onSearch(q)}>
            {q}
          </button>
        ))}
      </div>
    </section>
  );
}

export function Showcase() {
  return (
    <>
      <section aria-labelledby="saved-title">
        <h3 id="saved-title" className="subhead">Top results for “{saved.query}”</h3>
        <ul className="grid saved" aria-labelledby="saved-title">
          {saved.photos.map((photo) => (
            <li key={photo.id} className="card">
              <img src={FILES[`./landing/${photo.id}.webp`]} alt={photo.alt} width={256} height={256} />
              <div className="card-body">
                <Credit image={photo} />
              </div>
            </li>
          ))}
        </ul>
      </section>
      <section aria-labelledby="claude-title">
        <h3 id="claude-title" className="subhead">Go further with Claude</h3>
        <ul className="try-claude">
          <li>
            Refine a search in conversation:{" "}
            <a href={`#/agent?${new URLSearchParams({ q: AGENT_EXAMPLE })}`}>“{AGENT_EXAMPLE}”</a>
          </li>
          <li>
            Ask what the photos show:{" "}
            <a href={`#/ask?${new URLSearchParams({ q: ASK_EXAMPLE })}`}>“{ASK_EXAMPLE}”</a>
          </li>
        </ul>
      </section>
      <section aria-labelledby="metrics-title">
        <div className="metrics-head">
          <h3 id="metrics-title" className="subhead">How well it works</h3>
          <a href="#/eval">See how each number was measured</a>
        </div>
        <ul className="metrics">
          {metrics().map((m) => (
            <li key={m.label} className="tile">
              <span className="tile-value">{m.value}</span>
              <span className="tile-label">{m.label}</span>
              <ul className="bars">
                {m.bars.map((bar, i) => (
                  <li key={bar.name}>
                    <span>{bar.name}</span>
                    <span className="num">{bar.text}</span>
                    <svg viewBox="0 0 100 6" preserveAspectRatio="none" aria-hidden="true">
                      <rect width="100" height="6" className="track" />
                      <rect width={(100 * bar.size) / m.max} height="6" className={i === 0 ? "first" : "second"} />
                    </svg>
                  </li>
                ))}
              </ul>
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}
