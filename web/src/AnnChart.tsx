import { useState } from "react";

export interface AnnPoint {
  knob: string | null;
  value: number | null;
  recall: number;
  p50_ms: number;
  gb: number;
}

export interface AnnSeries {
  index: string;
  label: string;
  points: AnnPoint[];
}

// Categorical slots 1-4 in fixed order (validated: adjacent CVD ΔE ≥ 11.8 in both modes).
// Light-mode slots 2-4 sit under 3:1 on white, so every line is also labelled at its end,
// has its own marker shape, and the page offers the same numbers as a table.
const SHAPES = ["circle", "square", "triangle", "diamond"] as const;

const W = 640;
const H = 340;
const M = { top: 22, right: 150, bottom: 44, left: 52 };
const X_MIN = 0.1;
const X_MAX = 200;
const Y_MIN = 0.5;
const Y_MAX = 1;

const x = (ms: number) =>
  M.left + ((Math.log10(ms) - Math.log10(X_MIN)) / (Math.log10(X_MAX) - Math.log10(X_MIN))) * (W - M.left - M.right);
const y = (recall: number) => M.top + ((Y_MAX - recall) / (Y_MAX - Y_MIN)) * (H - M.top - M.bottom);

function Marker({ shape, cx, cy }: { shape: (typeof SHAPES)[number]; cx: number; cy: number }) {
  const r = 4.5;
  if (shape === "square") return <rect x={cx - r} y={cy - r} width={r * 2} height={r * 2} rx={1} />;
  if (shape === "triangle") return <path d={`M${cx},${cy - r - 1} L${cx + r + 1},${cy + r} L${cx - r - 1},${cy + r} Z`} />;
  if (shape === "diamond") return <path d={`M${cx},${cy - r - 1} L${cx + r + 1},${cy} L${cx},${cy + r + 1} L${cx - r - 1},${cy} Z`} />;
  return <circle cx={cx} cy={cy} r={r} />;
}

interface Hover {
  series: string;
  point: AnnPoint;
}

export function AnnChart({ series, exact }: { series: AnnSeries[]; exact: AnnPoint }) {
  const [hover, setHover] = useState<Hover | null>(null);
  const xTicks = [0.1, 0.3, 1, 3, 10, 30, 100];
  const yTicks = [0.5, 0.6, 0.7, 0.8, 0.9, 1];
  // End labels sit at the last point; nudge apart any that would overlap.
  const ends = series
    .map((s, i) => ({ i, label: s.label, y: y(s.points[s.points.length - 1]?.recall ?? 0) }))
    .sort((a, b) => a.y - b.y);
  for (let k = 1; k < ends.length; k++) {
    const prev = ends[k - 1]!;
    const cur = ends[k]!;
    if (cur.y - prev.y < 14) cur.y = prev.y + 14;
  }
  const endY = new Map(ends.map((e) => [e.i, e.y]));
  return (
    <figure className="viz" tabIndex={0} aria-label="Index chart (scrolls sideways on narrow screens)">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby="ann-title ann-desc" onMouseLeave={() => setHover(null)}>
        <title id="ann-title">Recall@10 against median search time, by index type, 985,432 vectors</title>
        <desc id="ann-desc">
          Each line is one index type; points along it are settings of its search knob. Up and to the left is
          better. The table below the chart lists every point.
        </desc>
        {yTicks.map((t) => (
          <g key={t}>
            <line className="grid" x1={M.left} x2={W - M.right} y1={y(t)} y2={y(t)} />
            <text className="tick" x={M.left - 8} y={y(t)} textAnchor="end" dominantBaseline="middle">
              {t.toFixed(1)}
            </text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} className="tick" x={x(t)} y={H - M.bottom + 16} textAnchor="middle">
            {t}
          </text>
        ))}
        <line className="axis" x1={M.left} x2={W - M.right} y1={H - M.bottom} y2={H - M.bottom} />
        <text className="axis-title" x={(M.left + W - M.right) / 2} y={H - 6} textAnchor="middle">
          Median time per query, ms (log scale, 2 threads)
        </text>
        <text className="axis-title" transform={`translate(14 ${(M.top + H - M.bottom) / 2}) rotate(-90)`} textAnchor="middle">
          Recall@10
        </text>
        <g className="exact">
          <circle cx={x(exact.p50_ms)} cy={y(exact.recall)} r={4.5} />
          <text x={x(exact.p50_ms)} y={y(exact.recall) - 10} textAnchor="middle">
            Exact search
          </text>
        </g>
        {series.map((s, i) => {
          const d = s.points.map((p, k) => `${k ? "L" : "M"}${x(p.p50_ms)},${y(p.recall)}`).join(" ");
          const last = s.points[s.points.length - 1]!;
          return (
            <g key={s.index} className={`series s${i + 1}`}>
              <path d={d} fill="none" />
              {s.points.map((p, k) => (
                <g key={k} onMouseEnter={() => setHover({ series: s.label, point: p })} onFocus={() => setHover({ series: s.label, point: p })} tabIndex={-1}>
                  <circle className="hit" cx={x(p.p50_ms)} cy={y(p.recall)} r={11} />
                  <Marker shape={SHAPES[i % SHAPES.length]!} cx={x(p.p50_ms)} cy={y(p.recall)} />
                </g>
              ))}
              <path
                className="leader"
                d={`M${x(last.p50_ms) + 7},${y(last.recall)} L${W - M.right + 4},${endY.get(i)}`}
                fill="none"
              />
              <text className="end-label" x={W - M.right + 8} y={endY.get(i)} dominantBaseline="middle">
                {s.label}
              </text>
            </g>
          );
        })}
        {hover && (
          <g className="tooltip" pointerEvents="none" transform={`translate(${Math.min(x(hover.point.p50_ms) + 12, W - 200)} ${Math.max(y(hover.point.recall) - 58, 4)})`}>
            <rect width={188} height={52} rx={6} />
            <text x={10} y={18}>{hover.series}</text>
            <text x={10} y={34} className="muted">
              {hover.point.knob} {hover.point.value} · recall {hover.point.recall.toFixed(3)}
            </text>
            <text x={10} y={46} className="muted">
              {hover.point.p50_ms.toFixed(2)} ms · {hover.point.gb.toFixed(2)} GB
            </text>
          </g>
        )}
      </svg>
      <ul className="legend" aria-hidden="true">
        {series.map((s, i) => (
          <li key={s.index} className={`s${i + 1}`}>
            <svg width="14" height="14" viewBox="0 0 14 14">
              <Marker shape={SHAPES[i % SHAPES.length]!} cx={7} cy={7} />
            </svg>
            {s.label}
          </li>
        ))}
      </ul>
    </figure>
  );
}
