import { type FormEvent, useState } from "react";
import { ApiError, ask, type AskResponse, type Hit } from "./api";
import { Results } from "./Results";

const MAX_CHARS = 300;

const EXAMPLES = [
  "What do people ride in the snow?",
  "What colours are the London buses in these photos?",
  "What breeds of dog are shown on beaches?",
];

function Cited({ ids, byId, onShow }: { ids: number[]; byId: Map<number, Hit>; onShow: (id: number) => void }) {
  return (
    <span className="cites">
      {ids.map((id) => {
        const hit = byId.get(id);
        if (!hit) return null;
        return (
          <button key={id} type="button" className="cite" onClick={() => onShow(id)} aria-label={`Show photo #${id}`} title={`Show photo #${id}`}>
            <img src={hit.thumbnail_url} alt="" width={40} height={40} />
          </button>
        );
      })}
    </span>
  );
}

/** `initial` fills in the question without asking it. */
export function AskPage({ initial = "" }: { initial?: string }) {
  const [q, setQ] = useState(initial.slice(0, MAX_CHARS));
  const [answer, setAnswer] = useState<AskResponse | null>(null);
  const [status, setStatus] = useState<{ kind: "idle" | "busy" | "error"; text: string }>({ kind: "idle", text: "" });
  const [highlight, setHighlight] = useState<number | null>(null);

  async function run(question: string) {
    const text = question.trim();
    if (!text) return;
    setQ(text);
    setStatus({ kind: "busy", text: "Searching the collection and reading the photos… (about 5–10 s)" });
    setHighlight(null);
    try {
      setAnswer(await ask(text));
      setStatus({ kind: "idle", text: "" });
    } catch (e) {
      const message = e instanceof ApiError && e.code === "no_ask"
        ? "Questions about the collection are not switched on for this site."
        : e instanceof Error ? e.message : String(e);
      setStatus({ kind: "error", text: message });
    }
  }

  function onSubmit(event: FormEvent) {
    event.preventDefault();
    void run(q);
  }

  function show(id: number) {
    setHighlight(id);
    document.getElementById(`photo-${id}`)?.scrollIntoView({ block: "center", behavior: "smooth" });
  }

  const byId = new Map((answer?.results ?? []).map((hit) => [hit.id, hit]));
  const cited = new Set(answer?.claims.flatMap((c) => c.image_ids) ?? []);
  const info = answer?.info;
  return (
    <section aria-label="Ask the collection">
      <p className="intro">
        Ask a question about what the photos show. Claude answers only from the photos a search for it
        finds, and every claim cites the photos it comes from. When they don’t answer the question, it
        says so instead of guessing. It never identifies people.
      </p>
      <form className="row" onSubmit={onSubmit} aria-label="Ask a question">
        <input
          type="search"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Ask about the photos, e.g. what do people ride in the snow?"
          aria-label="Your question"
          maxLength={MAX_CHARS}
        />
        <button type="submit" disabled={status.kind === "busy" || !q.trim()}>
          Ask
        </button>
      </form>
      {!answer && status.kind !== "busy" && (
        <div className="row options examples">
          {EXAMPLES.map((example) => (
            <button key={example} type="button" className="secondary" onClick={() => void run(example)}>
              {example}
            </button>
          ))}
        </div>
      )}
      <p className={`status ${status.kind}`} role="status" aria-live="polite">
        {status.text}
      </p>
      {answer && info && (
        <>
          <article className="answer">
            {info.source === "fallback" ? (
              <p>No answer this time ({info.error ?? "unavailable"}). These are the photos a search for the question found.</p>
            ) : (
              <>
                <p className={answer.answerable ? "" : "muted"}>{answer.answer}</p>
                {answer.claims.length > 0 && (
                  <ul className="claims" aria-label="Claims and the photos they cite">
                    {answer.claims.map((claim, i) => (
                      <li key={i}>
                        <span>{claim.text}</span>
                        <Cited ids={claim.image_ids} byId={byId} onShow={show} />
                      </li>
                    ))}
                  </ul>
                )}
              </>
            )}
            <p className="meta">
              Searched for “{info.search_text}”
              {info.exclude.length ? `, without ${info.exclude.join("; ")}` : ""}
              {info.source !== "fallback" &&
                ` · ${info.model} · ${((Object.values(info.latency_ms).reduce((a, b) => a + b, 0)) / 1000).toFixed(1)} s · $${info.cost_usd.toFixed(4)}`}
            </p>
          </article>
          <h2 className="subhead">The photos the answer was read from{cited.size ? ` (${cited.size} cited, outlined)` : ""}</h2>
          <Results images={answer.results} marked={cited} highlight={highlight} />
        </>
      )}
    </section>
  );
}
