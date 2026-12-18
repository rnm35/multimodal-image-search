import { type FormEvent, useEffect, useRef, useState } from "react";
import { type AgentMessage, type AgentResponse, agentTurn, ApiError, type Hit, type ToolCall } from "./api";
import { Results } from "./Results";

const MAX_TURNS = 10; // the server's limit on the person's messages per conversation
const MAX_CHARS = 500;

interface Turn {
  role: "user" | "assistant";
  content: string;
  results?: Hit[];
  info?: AgentResponse["agent"];
}

const EXAMPLES = [
  "Photos of a dog on a beach",
  "A quiet street in the snow, but no cars",
  "Food photos, then only the ones with something red",
];

/** One line per tool the agent called, in the words someone browsing would use. */
export function describeTool(call: ToolCall): string {
  const input = call.input;
  const filters = [input.colour, input.category].filter((v) => typeof v === "string" && v !== "any");
  const suffix = filters.length ? ` (${filters.join(", ")})` : "";
  let text: string;
  if (call.name === "search_photos") {
    const exclude = Array.isArray(input.exclude) && input.exclude.length ? `, without ${input.exclude.join("; ")}` : "";
    text = `Searched for “${String(input.query)}”${exclude}${suffix}`;
  } else if (call.name === "search_similar") {
    const change = typeof input.change === "string" && input.change ? `, ${input.change}` : "";
    text = `Looked for photos like #${String(input.image_id)}${change}${suffix}`;
  } else if (call.name === "get_photo") {
    text = `Checked the labels of photo #${String(input.image_id)}`;
  } else {
    text = call.name;
  }
  return call.error ? `${text} (failed: ${call.error})` : text;
}

function AssistantTurn({ turn, latest }: { turn: Turn; latest: boolean }) {
  const info = turn.info;
  return (
    <li className="turn assistant">
      {info && info.tool_calls.length > 0 && (
        <ol className="tools" aria-label="What the agent did">
          {info.tool_calls.map((call, i) => (
            <li key={i}>{describeTool(call)}</li>
          ))}
        </ol>
      )}
      <p className="bubble">{turn.content}</p>
      {info && (
        <p className="meta">
          {info.source === "fallback"
            ? `Plain search instead of the agent (${info.error ?? "unavailable"})`
            : `${info.model} · ${info.model_calls} model calls · ${(info.latency_ms / 1000).toFixed(1)} s · $${info.cost_usd.toFixed(4)}`}
        </p>
      )}
      {turn.results && turn.results.length > 0 && (latest ? <Results images={turn.results} numbered /> : (
        <details>
          <summary>{turn.results.length} photos shown</summary>
          <Results images={turn.results} numbered />
        </details>
      ))}
    </li>
  );
}

/** `initial` fills in the first message without sending it. */
export function ChatPage({ initial = "" }: { initial?: string }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState(initial.slice(0, MAX_CHARS));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [disabled, setDisabled] = useState<string | null>(null);
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    end.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [turns, busy]);

  const asked = turns.filter((t) => t.role === "user").length;
  const full = asked >= MAX_TURNS;

  async function send(text: string) {
    const content = text.trim();
    if (!content || busy || full) return;
    const next: Turn[] = [...turns, { role: "user", content }];
    setTurns(next);
    setDraft("");
    setBusy(true);
    setError(null);
    const messages: AgentMessage[] = next.map((t) =>
      t.role === "assistant"
        ? { role: t.role, content: t.content, results: (t.results ?? []).map((r) => r.id) }
        : { role: t.role, content: t.content },
    );
    try {
      const response = await agentTurn(messages);
      setTurns([...next, { role: "assistant", content: response.reply, results: response.results, info: response.agent }]);
    } catch (e) {
      setTurns(turns); // take the message back so it can be sent again
      setDraft(content);
      if (e instanceof ApiError && e.code === "no_agent") setDisabled(e.message);
      else setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  function onSubmit(event: FormEvent) {
    event.preventDefault();
    void send(draft);
  }

  if (disabled) {
    return <p className="status error">The search agent is not switched on for this site ({disabled}).</p>;
  }

  return (
    <section className="chat" aria-label="Search agent">
      <p className="intro">
        Describe what you are after and refine it over several messages. The agent (Claude) searches the
        collection with the same tools as the search page and says what it did. It cannot see the photos,
        only their labels. Conversations are not stored.
      </p>
      {turns.length === 0 && (
        <div className="row options">
          {EXAMPLES.map((example) => (
            <button key={example} type="button" className="secondary" onClick={() => void send(example)}>
              {example}
            </button>
          ))}
        </div>
      )}
      <ol className="turns" aria-live="polite">
        {turns.map((turn, i) =>
          turn.role === "user" ? (
            <li key={i} className="turn user">
              <p className="bubble">{turn.content}</p>
            </li>
          ) : (
            <AssistantTurn key={i} turn={turn} latest={i === turns.length - 1} />
          ),
        )}
        {busy && (
          <li className="turn assistant">
            <p className="bubble muted">Searching… (a turn takes a few seconds)</p>
          </li>
        )}
      </ol>
      <div ref={end} />
      {error && <p className="status error" role="alert">{error}</p>}
      <form className="row composer" onSubmit={onSubmit} aria-label="Message the agent">
        <input
          type="text"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder={full ? "This conversation is full; start a new one" : turns.length ? "Refine, e.g. “only ones at night”" : "What are you looking for?"}
          aria-label="Your message"
          maxLength={MAX_CHARS}
          disabled={busy || full}
        />
        <button type="submit" disabled={busy || full || !draft.trim()}>
          Send
        </button>
        {turns.length > 0 && (
          <button type="button" className="secondary" disabled={busy} onClick={() => { setTurns([]); setError(null); }}>
            New conversation
          </button>
        )}
      </form>
    </section>
  );
}
