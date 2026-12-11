"""Draw recall@10 against single-query latency from an `ann_bench.py` result, as an SVG.

uv run python scripts/ann_chart.py eval/ann/train200k.json docs/ann-200k.svg

One panel per query kind (photos, captions); one line per index type, through its
search settings. Plain SVG, so the README shows it without a plotting library; it
follows the viewer's light or dark theme.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

# Index types drawn, in legend order, with their categorical slot.
SERIES = (
    ("HNSW32,Flat", "HNSW", 1),
    ("HNSW32,SQ8", "HNSW, 8-bit", 2),
    ("IVF1024,Flat", "IVF", 3),
    ("IVF1024,PQ96,RFlat", "IVF-PQ + refine", 4),
    ("IVF1024,PQ96", "IVF-PQ", 5),
)
KNOB = {"efSearch": "efSearch", "nprobe": "nprobe"}

WIDTH, HEIGHT = 980, 396
PANEL_W, PANEL_H = 340, 250
TOP, LEFT, GAP = 94, 64, 84
X_MIN, X_MAX = 0.1, 40.0  # ms, log scale
Y_MIN, Y_MAX = 0.5, 1.0

STYLE = """
.c{--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--exact:#666666}
@media (prefers-color-scheme:dark){.c{--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;
--grid:#303030;--axis:#474747;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;
--s5:#e24d8b;--exact:#9c9c9c}}
text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;fill:var(--ink2);font-size:12px}
.t{fill:var(--ink);font-size:15px;font-weight:600}.h{fill:var(--ink);font-size:13px;font-weight:600}
.n{font-variant-numeric:tabular-nums}.l{fill:var(--ink);font-size:11.5px}
"""


def x_of(ms: float, x0: float) -> float:
    span = math.log10(X_MAX) - math.log10(X_MIN)
    return x0 + PANEL_W * (math.log10(ms) - math.log10(X_MIN)) / span


def y_of(recall: float) -> float:
    return TOP + PANEL_H * (Y_MAX - recall) / (Y_MAX - Y_MIN)


def panel(rows: list[dict[str, Any]], kind: str, title: str, x0: float) -> list[str]:
    out = [f'<text class="h" x="{x0}" y="{TOP - 16}">{title}</text>']
    for r in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        y = y_of(r)
        out.append(
            f'<line x1="{x0}" x2="{x0 + PANEL_W}" y1="{y:.1f}" y2="{y:.1f}" '
            f'stroke="var(--{"axis" if r == Y_MIN else "grid"})" stroke-width="1"/>'
        )
        out.append(f'<text class="n" x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end">{r:.1f}</text>')
    for ms in (0.1, 0.3, 1, 3, 10, 30):
        x = x_of(ms, x0)
        out.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{TOP}" y2="{TOP + PANEL_H}" '
            'stroke="var(--grid)" stroke-width="1"/>'
        )
        out.append(
            f'<text class="n" x="{x:.1f}" y="{TOP + PANEL_H + 18}" text-anchor="middle">'
            f"{ms:g}</text>"
        )
    out.append(
        f'<text x="{x0 + PANEL_W / 2}" y="{TOP + PANEL_H + 38}" text-anchor="middle">'
        "Latency per query, ms (p50, log scale)</text>"
    )
    key = f"recall_at_10_{kind}"
    for spec, label, slot in SERIES:
        points = sorted((r for r in rows if r["index"] == spec), key=lambda r: r["p50_ms"])
        xy = [(x_of(r["p50_ms"], x0), y_of(r[key])) for r in points]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
        out.append(
            f'<polyline points="{path}" fill="none" stroke="var(--s{slot})" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for r, (x, y) in zip(points, xy, strict=True):
            tip = (
                f"{label}, {KNOB.get(r['knob'], r['knob'])}={r['value']}: recall@10 "
                f"{r[key]:.3f}, {r['p50_ms']:.2f} ms, {r['bytes'] / 1e6:.0f} MB"
            )
            out.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="var(--s{slot})" '
                f'stroke="var(--surface)" stroke-width="2"><title>{tip}</title></circle>'
            )
    (exact,) = (r for r in rows if r["index"] == "Flat")
    ex, ey = x_of(exact["p50_ms"], x0), y_of(exact[key])
    out.append(
        f'<rect x="{ex - 5:.1f}" y="{ey - 5:.1f}" width="10" height="10" fill="var(--exact)" '
        f'stroke="var(--surface)" stroke-width="2"><title>Exact search: recall 1.000, '
        f"{exact['p50_ms']:.1f} ms, {exact['bytes'] / 1e6:.0f} MB</title></rect>"
    )
    out.append(f'<text class="l" x="{ex - 9:.1f}" y="{ey + 18:.1f}" text-anchor="end">Exact</text>')
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = data["results"]
    n = f"{data['vectors']:,}"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" class="c" role="img" '
        f'aria-label="Recall at 10 against latency per index type, {n} images">',
        f"<style>{STYLE}</style>",
        f'<rect width="{WIDTH}" height="{HEIGHT}" rx="8" fill="var(--surface)"/>',
        f'<text class="t" x="{LEFT}" y="26">Recall@10 vs latency per index type, {n} images</text>',
        f'<text x="{LEFT}" y="46">Each point is one search setting. Latency: one query, '
        f"{data['latency_threads']} threads, desktop CPU (not Lambda). Up and left is better."
        "</text>",
    ]
    parts += panel(rows, "image", f"Photo queries ({data['queries']['image']:,})", LEFT)
    parts += panel(
        rows, "text", f"Caption queries ({data['queries']['text']:,})", LEFT + PANEL_W + GAP
    )
    # Legend, right of the second panel's top.
    lx = LEFT + 2 * PANEL_W + GAP + 24
    for i, (_, label, slot) in enumerate(SERIES):
        y = TOP + 8 + i * 22
        parts.append(
            f'<line x1="{lx}" x2="{lx + 18}" y1="{y}" y2="{y}" stroke="var(--s{slot})" '
            'stroke-width="2"/>'
        )
        parts.append(f'<circle cx="{lx + 9}" cy="{y}" r="4" fill="var(--s{slot})"/>')
        parts.append(f'<text class="l" x="{lx + 24}" y="{y + 4}">{label}</text>')
    parts.append("</svg>")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
