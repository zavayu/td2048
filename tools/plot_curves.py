"""Dependency-free learning-curve plotter (Phase 4).

Reads ``results/curves/train_curve.csv`` (written by ``train.py``) and
emits ``docs/img/learning_curves.svg`` — two panels:

1. **Scores** — training-batch average/max score and the 512-game probe
   average, against games played (log x-axis, shared linear y-axis).
2. **Reach rates** — share of probe games that reached 512 … 8192, with
   the project's 80% target for 2048 drawn as a dashed line.

No matplotlib: the pinned dependency list stays minimal and the output
is a plain SVG that opens in any browser.  Usage::

    python tools/plot_curves.py [--csv results/curves/train_curve.csv]
                                [--out docs/img/learning_curves.svg]
"""

from __future__ import annotations

import argparse
import csv
import math
import os

# Thematic palette: the tile colours from the original game.
RATE_COLORS = {"p512": "#f2b179", "p1024": "#f59563", "p2048": "#f65e3b",
               "p4096": "#3c3a32", "p8192": "#8f7a66"}
SCORE_SERIES = (("eval_avg", "probe avg (512 games)", "#3c3a32"),
                ("train_avg", "train batch avg", "#f65e3b"),
                ("train_max", "train batch max", "#f2b179"))

W, H = 980, 640
ML, MR = 84, 30           # left/right margins
PANEL_H = 220
P1_TOP, P2_TOP = 70, 360  # top y of each panel
TARGET = 0.80             # the project's success criterion for 2048


def read_rows(path: str) -> list[dict]:
    """Curve CSV -> list of dicts with the numeric columns as floats.

    ``games_done`` is the *run-global* cumulative game count — train.py
    keeps counting across stage boundaries (stage 2 batch 1 starts at
    stage-1 games + one batch), so it is already monotonic across the whole
    run and needs no stage offsets.
    """
    with open(path, newline="") as fh:
        return [{
            "games": float(r["games_done"]),
            "eval_avg": float(r["eval_avg"]),
            "train_avg": float(r["avg_score"]),
            "train_max": float(r["max_score"]),
            **{k: float(r[k]) for k in RATE_COLORS},
            **{f"eval_{k}": float(r[f"eval_{k}"]) for k in RATE_COLORS},
        } for r in csv.DictReader(fh)]


class Plot:
    """Maps (games, value) pairs into one panel's pixel rectangle."""

    def __init__(self, rows, top, ymax):
        self.rows, self.top, self.ymax = rows, top, ymax
        self.lx0 = math.log10(min(r["games"] for r in rows))
        self.lx1 = math.log10(max(r["games"] for r in rows))
        if self.lx1 <= self.lx0:
            self.lx1 = self.lx0 + 1.0

    def px(self, games):
        return ML + (math.log10(games) - self.lx0) / (self.lx1 - self.lx0) * (W - ML - MR)

    def py(self, value):
        return self.top + PANEL_H - min(value / self.ymax, 1.0) * PANEL_H

    def polyline(self, key, color, width=2.5):
        pts = " ".join(f"{self.px(r['games']):.1f},{self.py(r[key]):.1f}"
                       for r in self.rows)
        return (f'<polyline points="{pts}" fill="none" stroke="{color}" '
                f'stroke-width="{width}" stroke-linejoin="round"/>\n')

    def frame(self, y_fmt):
        """Panel border, y gridlines + labels, decade x gridlines."""
        svg = (f'<rect x="{ML}" y="{self.top}" width="{W - ML - MR}" '
               f'height="{PANEL_H}" fill="#faf8ef" stroke="#bbada0"/>\n')
        for i in range(6):
            y = self.top + PANEL_H - i * PANEL_H / 5
            svg += (f'<line x1="{ML}" y1="{y:.1f}" x2="{W - MR}" y2="{y:.1f}" '
                    f'stroke="#eee4da" stroke-width="1"/>\n'
                    f'<text x="{ML - 8}" y="{y + 4:.1f}" font-size="11" '
                    f'text-anchor="end" fill="#776e65">{y_fmt(self.ymax * i / 5)}</text>\n')
        d = 10 ** math.ceil(self.lx0)          # first decade inside the range
        while d <= 10 ** self.lx1:
            x = self.px(d)
            if ML <= x <= W - MR:
                svg += (f'<line x1="{x:.1f}" y1="{self.top}" x2="{x:.1f}" '
                        f'y2="{self.top + PANEL_H}" stroke="#bbada0" '
                        f'stroke-width="1" stroke-dasharray="2,3"/>\n'
                        f'<text x="{x:.1f}" y="{self.top + PANEL_H + 16}" '
                        f'font-size="11" text-anchor="middle" '
                        f'fill="#776e65">{d:,}</text>\n')
            d *= 10
        return svg


def build_svg(rows) -> str:
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="Arial, sans-serif">\n',
           f'<text x="{W // 2}" y="30" font-size="18" text-anchor="middle" '
           f'fill="#3c3a32" font-weight="bold">2048 training — learning curves</text>\n']

    # Panel 1: scores, shared axis scaled to the largest series.
    score_max = max(max(r["eval_avg"], r["train_avg"], r["train_max"])
                    for r in rows) * 1.05
    p1 = Plot(rows, P1_TOP, score_max)
    svg.append(f'<text x="{ML}" y="{P1_TOP - 8}" font-size="14" fill="#3c3a32" '
               f'font-weight="bold">Scores (x: games played, log scale)</text>\n')
    svg.append(p1.frame(lambda v: f"{v:,.0f}"))
    lx = ML + 10
    for key, label, color in SCORE_SERIES:
        svg.append(p1.polyline(key, color))
        svg.append(f'<rect x="{lx}" y="{P1_TOP + PANEL_H - 24}" width="14" '
                   f'height="14" fill="{color}"/>\n<text x="{lx + 20}" '
                   f'y="{P1_TOP + PANEL_H - 12}" font-size="13" '
                   f'fill="#776e65">{label}</text>\n')
        lx += 230

    # Panel 2: reach rates on a shared 0..100% axis + the 80% target line.
    p2 = Plot(rows, P2_TOP, 1.0)
    svg.append(f'<text x="{ML}" y="{P2_TOP - 8}" font-size="14" fill="#3c3a32" '
               f'font-weight="bold">Share of probe games reaching each tile</text>\n')
    svg.append(p2.frame(lambda v: f"{v:.0%}"))
    ty = p2.py(TARGET)
    svg.append(f'<line x1="{ML}" y1="{ty:.1f}" x2="{W - MR}" y2="{ty:.1f}" '
               f'stroke="#776e65" stroke-width="1.5" stroke-dasharray="6,4"/>\n'
               f'<text x="{W - MR - 4}" y="{ty - 5:.1f}" font-size="11" '
               f'text-anchor="end" fill="#776e65">80% target (2048)</text>\n')
    lx = ML + 10
    for key, color in RATE_COLORS.items():
        svg.append(p2.polyline(key, color))
        svg.append(f'<rect x="{lx}" y="{P2_TOP + PANEL_H - 24}" width="14" '
                   f'height="14" fill="{color}"/>\n<text x="{lx + 20}" '
                   f'y="{P2_TOP + PANEL_H - 12}" font-size="13" '
                   f'fill="#776e65">reaches {key[1:]}+</text>\n')
        lx += 130

    svg.append('</svg>\n')
    return "".join(svg)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", default=os.path.join("results", "curves",
                                                      "train_curve.csv"))
    parser.add_argument("--out", default=os.path.join("docs", "img", "learning_curves.svg"))
    args = parser.parse_args(argv)

    rows = read_rows(args.csv)
    if not rows:
        print(f"no curve rows in {args.csv}; nothing to plot")
        return 1
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(build_svg(rows))
    last = rows[-1]
    print(f"plotted {len(rows)} batches -> {args.out}")
    print(f"last row: {last['games']:,.0f} games, probe avg {last['eval_avg']:,.0f}, "
          f"p2048 {last['eval_p2048']:.1%}, p4096 {last['eval_p4096']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
