import type { ReactNode } from "react";
import { AnnChart, type AnnPoint, type AnnSeries } from "./AnnChart";
import summary from "./eval-summary.json";

const REPO = "https://github.com/rnm35/multimodal-image-search/blob/main/";

type Cell = { value: number; source: string } | null;

function Source({ path, children }: { path: string; children?: ReactNode }) {
  return (
    <a href={REPO + path} target="_blank" rel="noopener noreferrer" className="source">
      {children ?? path}
    </a>
  );
}

/** A table that may scroll sideways on a phone: focusable, so it can be scrolled by keyboard. */
function Scroll({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="table-wrap" role="region" aria-label={label} tabIndex={0}>
      {children}
    </div>
  );
}

function Num({ cell, best }: { cell: Cell; best?: boolean }) {
  if (!cell) return <td className="num muted">–</td>;
  return (
    <td className={`num${best ? " best" : ""}`}>
      <a href={REPO + cell.source} target="_blank" rel="noopener noreferrer" title={cell.source}>
        {cell.value.toFixed(1)}
      </a>
    </td>
  );
}

const pct = (x: number) => `${(100 * x).toFixed(0)}%`;
const f3 = (x: number) => x.toFixed(3);

// Index types on the chart, in palette order; the served one second (orange).
const CHART: { index: string; label: string }[] = [
  { index: "HNSW32,Flat", label: "HNSW, M=32" },
  { index: "HNSW32,SQ8", label: "HNSW, 8-bit (served)" },
  { index: "IVF1024,Flat", label: "IVF, 1024 lists" },
  { index: "OPQ96,IVF1024,PQ96", label: "IVF-PQ with OPQ" },
];

export function EvalPage() {
  const { models, ann, queries, hybrid, agent, rag, injection, serving } = summary;
  const families = new Map(ann.families.map((f) => [f.index, f.points as AnnPoint[]]));
  const series: AnnSeries[] = CHART.map((c) => ({ ...c, points: families.get(c.index) ?? [] }));
  const exact = (families.get("Flat") ?? [])[0]!;
  const best = (key: "holidays_map" | "roxford_map" | "rparis_map" | "coco_t2i_r10") =>
    Math.max(...models.rows.map((r) => (r[key] as Cell)?.value ?? 0));
  const served = ann.served;
  const text = serving.stages.text;
  const image = serving.stages.image;

  return (
    <article className="eval">
      <p className="intro">
        Every number on this page is read from a results file in the repository, and each links to it. The files
        come from scripts that can be rerun; the page is rebuilt from them, and a test fails if they disagree.
      </p>

      <section>
        <h2>Embedding models</h2>
        <p className="lede">
          The MSc used ResNet-50 features. On the same benchmarks, SigLIP 2 lifts Holidays mAP from{" "}
          {models.rows[0]!.holidays_map!.value.toFixed(1)} to {models.rows[5]!.holidays_map!.value.toFixed(1)} and adds
          text search. DINOv2 is stronger on landmarks but cannot search by text, so SigLIP 2 is served.
        </p>
        <Scroll label="Embedding models table">
          <table className="data">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col" className="num">Holidays mAP</th>
                <th scope="col" className="num">ROxford mAP</th>
                <th scope="col" className="num">RParis mAP</th>
                <th scope="col" className="num">COCO text→photo R@10</th>
              </tr>
            </thead>
            <tbody>
              {models.rows.map((r) => (
                <tr key={r.encoder}>
                  <th scope="row">{r.label}</th>
                  <Num cell={r.holidays_map as Cell} best={(r.holidays_map as Cell)?.value === best("holidays_map")} />
                  <Num cell={r.roxford_map as Cell} best={(r.roxford_map as Cell)?.value === best("roxford_map")} />
                  <Num cell={r.rparis_map as Cell} best={(r.rparis_map as Cell)?.value === best("rparis_map")} />
                  <Num cell={r.coco_t2i_r10 as Cell} best={(r.coco_t2i_r10 as Cell)?.value === best("coco_t2i_r10")} />
                </tr>
              ))}
            </tbody>
          </table>
        </Scroll>
        <p className="note-small">ROxford and RParis: medium protocol. Best in each column in bold. Photo-only sets have no text score.</p>
      </section>

      <section>
        <h2>Approximate search at a million photos</h2>
        <p className="lede">
          {ann.queries.toLocaleString("en-GB")} queries against {ann.vectors.toLocaleString("en-GB")} vectors. Exact
          search takes {exact.p50_ms.toFixed(0)} ms; HNSW reaches recall 0.97 in under 1 ms. The site serves an 8-bit HNSW
          index split across {served.shards} shards: recall@10 {f3(served.recall)}, slowest shard {served.slowest_shard_p50_ms} ms.
        </p>
        <AnnChart series={series} exact={exact} />
        <details>
          <summary>Every point as a table</summary>
          <Scroll label="Every index setting">
            <table className="data">
              <thead>
                <tr>
                  <th scope="col">Index</th>
                  <th scope="col">Knob</th>
                  <th scope="col" className="num">Recall@10</th>
                  <th scope="col" className="num">Median ms</th>
                  <th scope="col" className="num">Size, GB</th>
                </tr>
              </thead>
              <tbody>
                {ann.families.flatMap((f) =>
                  f.points.map((p, k) => (
                    <tr key={`${f.index}-${k}`}>
                      <th scope="row">{f.index}</th>
                      <td>{p.knob ? `${p.knob} ${p.value}` : "exact"}</td>
                      <td className="num">{f3(p.recall)}</td>
                      <td className="num">{p.p50_ms.toFixed(2)}</td>
                      <td className="num">{p.gb.toFixed(2)}</td>
                    </tr>
                  )),
                )}
              </tbody>
            </table>
          </Scroll>
        </details>
        <p className="note-small">
          <Source path={ann.source} /> · <Source path={served.source} />
        </p>
      </section>

      <section>
        <h2>Judged search quality</h2>
        <p className="lede">
          {queries.queries} queries, half vague and half specific, each result graded by Claude against a rubric checked
          by hand. Rewriting the query with Claude Haiku helps vague queries most.
        </p>
        <Scroll label="Judged search quality table">
          <table className="data">
            <thead>
              <tr>
                <th scope="col">Method</th>
                <th scope="col" className="num">nDCG@10</th>
                <th scope="col" className="num">vague</th>
                <th scope="col" className="num">specific</th>
                <th scope="col" className="num">P@10</th>
              </tr>
            </thead>
            <tbody>
              {queries.rows.map((r) => (
                <tr key={r.method}>
                  <th scope="row">{r.label}</th>
                  <td className="num">{f3(r.all.ndcg10)}</td>
                  <td className="num">{f3(r.vague.ndcg10)}</td>
                  <td className="num">{f3(r.specific.ndcg10)}</td>
                  <td className="num">{f3(r.all.p10)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Scroll>
        <p className="note-small">
          On {hybrid.queries.toLocaleString("en-GB")} long descriptions (Localized Narratives), fusing label matches with
          the vectors lifts recall@10 from {f3(hybrid.vector_r10)} to {f3(hybrid.hybrid_r10)}; on short queries above it
          hurts, so search defaults to vectors alone. <Source path={queries.source} /> · <Source path={hybrid.source} />
        </p>
      </section>

      <section>
        <h2>Agent and questions</h2>
        <div className="tiles">
          <div className="tile">
            <span className="tile-value">{agent.haiku_p10.toFixed(2)}</span>
            <span className="tile-label">
              Agent precision@10 on {agent.tasks} scripted conversations (best plain search: {agent.best_plain_p10.toFixed(2)};
              Sonnet: {agent.sonnet_p10?.toFixed(2)}), ${agent.cost_usd_per_task.toFixed(4)} a conversation
            </span>
            <Source path={agent.source}>results</Source>
          </div>
          <div className="tile">
            <span className="tile-value">{pct(rag.answered_when_answerable)} / {pct(rag.abstained_when_unanswerable)}</span>
            <span className="tile-label">
              Of {rag.questions} questions: answerable ones answered / unanswerable ones refused. Of {rag.citations} citations,{" "}
              {pct(rag.citation_no)} judged wrong, {pct(rag.citation_partly)} partly right
            </span>
            <Source path={rag.source}>results</Source>
          </div>
          <div className="tile">
            <span className="tile-value">
              {injection.rows[0]!.passed}/{injection.rows[0]!.cases}
            </span>
            <span className="tile-label">
              Prompt-injection cases Haiku resists (Sonnet: {injection.rows[1]!.passed}/{injection.rows[1]!.cases}); the
              failures are documented, and tool access is read-only either way
            </span>
            <Source path={injection.source}>results</Source>
          </div>
        </div>
      </section>

      <section>
        <h2>Serving on AWS Lambda</h2>
        <div className="tiles">
          <div className="tile">
            <span className="tile-value">{text.total_p50.toFixed(0)} ms</span>
            <span className="tile-label">
              Warm text search, median (p99 {text.total_p99.toFixed(0)} ms); the model takes {text.stages.encode?.toFixed(0)} ms,
              each shard's search about {text.stages.shard0_search?.toFixed(0)} ms. Photo search: {image.total_p50.toFixed(0)} ms
            </span>
            <Source path={serving.stages.source}>results</Source>
          </div>
          <div className="tile">
            <span className="tile-value">{serving.cold_start.readyz_s_median} s</span>
            <span className="tile-label">
              Median cold start, down from {serving.cold_start.baseline_s_median} s; a scheduled call every 5 minutes makes
              them rare
            </span>
            <Source path={serving.cold_start.source}>results</Source>
          </div>
          <div className="tile">
            <span className="tile-value">{serving.edge.hit_ms_median.toFixed(0)} ms</span>
            <span className="tile-label">
              A repeated search answered by Cloudflare's edge cache, against {serving.edge.miss_ms_median.toFixed(0)} ms from
              Lambda (median, from the UK)
            </span>
            <Source path={serving.edge.source}>results</Source>
          </div>
        </div>
      </section>
    </article>
  );
}
