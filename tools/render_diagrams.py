"""Hand-write the SVG diagrams used by the docs.

No plotting dependency: the diagrams are small enough to emit as text,
which keeps the repo free of matplotlib and makes every figure reviewable
in git diffs.  Run ``python tools/render_diagrams.py`` after changing any
diagram here; the outputs under ``docs/img/`` are committed.

Diagrams
--------
* ``architecture.svg``   — repo layout: one engine, many consumers.
* ``ntuple_layout.svg``  — the 19 n-tuple patterns drawn on 4x4 boards.
* ``td_update.svg``      — one TD(0) update on an afterstate transition.
* ``pipeline.svg``       — the two-stage training pipeline.

The tuple geometry is *imported* from :mod:`tile2048.agents` (single
source of truth): if the model's tuple family ever changes, these
diagrams follow automatically.  Palette constants mirror
``tile2048/ui.py`` (the original 2048 CSS colors).
"""

from __future__ import annotations

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "docs", "img")

from tile2048.agents import TUPLES  # noqa: E402  (single source of truth)
from tile2048.ui import (BG_COLOR, CONTAINER_COLOR, EMPTY_CELL_COLOR,  # noqa: E402
                         SUPER_COLOR, TEXT_COLOR, BRIGHT_TEXT, TILE_COLORS)


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


def _blend(fg, bg, alpha):
    """Alpha-composite *fg* over *bg* (browser ``rgba()`` semantics)."""
    return tuple(int(f * alpha + b * (1.0 - alpha)) for f, b in zip(fg, bg))


BG = _hex(BG_COLOR)
FRAME = _hex(CONTAINER_COLOR)
EMPTY = _hex(EMPTY_CELL_COLOR)
DARK = _hex(TEXT_COLOR)
LIGHT = _hex(BRIGHT_TEXT)
SUPER = _hex(SUPER_COLOR)
MUTED = _hex(_blend(TEXT_COLOR, BG_COLOR, 0.72))   # softer body text
ARROW = _hex(_blend(SUPER_COLOR, BG_COLOR, 0.55))  # connector arrows
BOX = _hex(TILE_COLORS[2][0])                      # panel fill (tile "2")

# value -> (fill, text), re-keyed to log2 codes like the boards in-game.
TILE_BY_CODE = {int(math.log2(v)): (_hex(fill), _hex(text))
                for v, (fill, text) in TILE_COLORS.items()}

# Family colors for the n-tuple layout diagram: muted hues, distinct at a
# glance, harmonious with the 2048 palette.
FAM = {"row": "#6c9cd0", "col": "#7bb260", "block": "#d9a453",
       "diag": "#a878c8"}


def _tile_style(code: int):
    """(fill, text) for a log2 code, mirroring ``ui.tile_style``."""
    if code == 0:
        return EMPTY, DARK
    fill, tcol = TILE_BY_CODE.get(code, (SUPER, LIGHT))
    return fill, tcol


# ------------------------------------------------------------- helpers


def _open(w: int, h: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="Arial, sans-serif">',
        f'<rect width="100%" height="100%" fill="{BG}"/>',
        '<defs><marker id="arr" markerWidth="10" markerHeight="10" refX="9" '
        'refY="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" '
        f'fill="{ARROW}"/></marker></defs>',
    ]


def _title(svg: list[str], text: str, w: int):
    svg.append(f'<text x="{w // 2}" y="30" font-size="17" text-anchor="middle" '
               f'fill="{DARK}" font-weight="bold">{text}</text>')


def _line(svg: list[str], x1, y1, x2, y2, dashed=False):
    dash = ' stroke-dasharray="5,4"' if dashed else ""
    svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{ARROW}" '
               f'stroke-width="2" marker-end="url(#arr)"{dash}/>')


def _label(svg: list[str], x, y, text, size=11, color=DARK, anchor="middle",
           bold=False, mono=False):
    """One SVG text run; *bold*/*mono* map to font-weight / font-family."""
    attrs = ""
    if bold:
        attrs += ' font-weight="bold"'
    if mono:
        attrs += ' font-family="Consolas, monospace"'
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}"'
               f' fill="{color}"{attrs}>{text}</text>')


def _box(svg: list[str], x, y, w, h, title, subs=(), fill=BOX,
         dashed=False, size=13):
    """Rounded panel with a bold title and muted sub-lines."""
    dash = ' stroke-dasharray="5,4"' if dashed else ""
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" '
               f'fill="{fill}" stroke="{FRAME}" stroke-width="1.5"{dash}/>')
    _label(svg, x + w / 2, y + 22, title, size=size, color=DARK)
    for i, sub in enumerate(subs):
        _label(svg, x + w / 2, y + 40 + i * 16, sub, size=11, color=MUTED)


def board(svg: list[str], x, y, cell, gap, codes, label_mode="none",
          highlight=None, hcolor=None, rings=(), show_values=False):
    """Draw a 4x4 board.

    *label_mode*: ``"none"`` | ``"all"`` (flat index on every cell) |
    ``"highlight"`` (flat index only on highlighted cells).
    *rings*: ``(cell_index, color)`` outlines drawn on top (e.g. spawn/merge).
    """
    hl = set(highlight or ())
    for i in range(16):
        r, c = divmod(i, 4)
        cx, cy = x + c * (cell + gap), y + r * (cell + gap)
        code = codes[i]
        if i in hl:
            fill = hcolor or FAM["row"]
            tcol = LIGHT
        else:
            fill, tcol = _tile_style(code)
        svg.append(f'<rect x="{cx}" y="{cy}" width="{cell}" height="{cell}" '
                   f'rx="4" fill="{fill}"/>')
        if label_mode == "all" or (label_mode == "highlight" and i in hl):
            _label(svg, cx + cell / 2, cy + cell / 2 + 4, str(i),
                   size=max(9, cell // 3), color=tcol)
        elif show_values and code:
            _label(svg, cx + cell / 2, cy + cell / 2 + 5, str(2 ** code),
                   size=max(10, int(cell * 0.42)), color=tcol)
    for i, color in rings:
        r, c = divmod(i, 4)
        cx, cy = x + c * (cell + gap), y + r * (cell + gap)
        svg.append(f'<rect x="{cx - 1.5}" y="{cy - 1.5}" width="{cell + 3}" '
                   f'height="{cell + 3}" rx="5" fill="none" stroke="{color}" '
                   f'stroke-width="2.5"/>')
    return 4 * cell + 3 * gap


def _family(t: int) -> str:
    if t < 4:
        return "row"
    if t < 8:
        return "col"
    if t < 17:
        return "block"
    return "diag"


def _tuple_label(t: int) -> str:
    if t < 4:
        return f"row {t}"
    if t < 8:
        return f"col {t - 4}"
    if t < 17:
        b = t - 8
        return f"2x2 @ r{b // 3}c{b % 3}"
    return "main diagonal" if t == 17 else "anti-diagonal"


# ------------------------------------------------------------- diagrams


def architecture_svg() -> str:
    svg = _open(980, 500)
    _title(svg, "Architecture — one engine, many consumers", 980)

    # Entry points.
    _box(svg, 40, 56, 220, 60, "play.py", ["play · Watch AI · hints"])
    _box(svg, 380, 56, 220, 60, "train.py", ["two-stage TD training"])
    _box(svg, 700, 56, 240, 60, "evaluate.py", ["shared-seed comparison"])

    # Core modules.
    _box(svg, 40, 170, 220, 60, "tile2048/ui.py",
         ["pygame window · anims · undo"])
    _box(svg, 340, 170, 280, 60, "tile2048/agents.py",
         ["random · greedy · n-tuple · expectimax"])
    _box(svg, 680, 170, 260, 60, "models/ntuple_v1.npz",
         ["committed weights", "load_checkpoint()"], dashed=True)

    # Rules layer.
    _box(svg, 180, 290, 260, 60, "tile2048/engine.py",
         ["the rules — single source of truth", "pure NumPy · seedable RNG"])
    _box(svg, 540, 290, 280, 60, "tile2048/fast.py",
         ["Numba simulator", "log2 codes · splitmix64 RNG"])

    # Connectors.
    _line(svg, 150, 116, 150, 166)                    # play -> ui
    _line(svg, 252, 104, 368, 166)                    # play -> agents (watch/hints)
    _line(svg, 490, 116, 490, 166)                    # train -> agents
    _line(svg, 722, 104, 602, 166)                    # evaluate -> agents
    _line(svg, 676, 200, 626, 200, dashed=True)       # models -> agents
    _label(svg, 651, 190, "loads", size=10)
    _line(svg, 150, 230, 258, 286)                    # ui -> engine
    _line(svg, 478, 230, 598, 286)                    # agents -> fast
    _line(svg, 536, 320, 446, 320, dashed=True)       # fast ~validated~ engine
    _label(svg, 491, 308, "validated: same rules (tests)", size=10)

    # Supporting directories.
    _box(svg, 40, 380, 440, 52, "tests/ — 118 pytest tests",
         ["engine contract · fast-vs-engine equivalence · agent invariants · UI"],
         fill=BG)
    _box(svg, 520, 380, 420, 52, "tools/ — dev harnesses",
         ["UI smoke · screenshot + diagram renderers · curve plotter"],
         fill=BG)
    return "".join(svg) + "</svg>"


def ntuple_layout_svg() -> str:
    w, h = 980, 680
    svg = _open(w, h)
    _title(svg, "The 19 n-tuples — every 4-cell pattern the value function reads", w)

    # Left panel: index board + formula + legend.
    size = board(svg, 40, 56, 46, 6, [0] * 16, label_mode="all")
    _label(svg, 40 + (4 * 46 + 3 * 6) / 2, 56 + size + 20,
           "flat row-major index:  cell (r, c) = 4r + c", size=12)

    svg.append(f'<rect x="30" y="300" width="250" height="140" rx="8" '
               f'fill="{BOX}" stroke="{FRAME}" stroke-width="1.5"/>')
    lines = [("V(b)  —  the value function", True),
             ("mean over 19 tuples x 8", False),
             ("orientations of  W[t, index]", False),
             ("index = 4 cell codes packed", False),
             ("base-16  (codes clamped to 14)", False),
             ("= 152 table reads per board", False)]
    for i, (text, bold) in enumerate(lines):
        _label(svg, 50, 322 + i * 20, text, size=12, bold=bold, anchor="start")

    legend = [("row", "rows  (t00–t03)"), ("col", "cols  (t04–t07)"),
              ("block", "2x2 blocks  (t08–t16)"), ("diag", "diagonals  (t17–t18)")]
    for i, (fam, text) in enumerate(legend):
        y = 478 + i * 24
        svg.append(f'<rect x="40" y="{y - 10}" width="12" height="12" rx="2" '
                   f'fill="{FAM[fam]}"/>')
        _label(svg, 60, y, text, size=12, color=MUTED, anchor="start")

    _label(svg, 40, 600, "Tuple order is fixed (rows, cols, blocks,",
           size=11, anchor="start")
    _label(svg, 40, 618, "diagonals) so saved models stay reproducible.",
           size=11, anchor="start")

    # Right panel: 19 mini-boards, t00..t18 in model order.
    cell, gap = 24, 3
    mini = 4 * cell + 3 * gap
    x0, y0 = 320, 56
    for t, cells in enumerate(TUPLES):
        col, row = t % 5, t // 5
        bx = x0 + col * (mini + 16)
        by = y0 + row * (mini + 30)
        board(svg, bx, by, cell, gap, [0] * 16, label_mode="highlight",
              highlight=cells, hcolor=FAM[_family(t)])
        _label(svg, bx + mini / 2, by + mini + 16, f"t{t:02d} · {_tuple_label(t)}",
               size=10)
    return "".join(svg) + "</svg>"


def td_update_svg() -> str:
    w, h = 980, 560
    svg = _open(w, h)
    _title(svg, "One TD(0) update — the afterstate learning loop", w)

    cell, gap = 36, 5
    size = 4 * cell + 3 * gap            # 159
    ys = 70
    # A: two 2s side by side.  Spawn adds a 2 at cell 9.  LEFT merges + shifts.
    a_codes = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    p_codes = list(a_codes)
    p_codes[9] = 1
    a2_codes = [2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    xs = [30, 375, 720]                  # 186 px of room for labels between boards
    board(svg, xs[0], ys, cell, gap, a_codes, show_values=True)
    board(svg, xs[1], ys, cell, gap, p_codes, show_values=True,
          rings=[(9, FAM["row"])])
    board(svg, xs[2], ys, cell, gap, a2_codes, show_values=True,
          rings=[(0, FAM["block"])])
    names = ["A — afterstate", "P' — after spawn", "A' — next afterstate"]
    for x, name in zip(xs, names):
        _label(svg, x + size / 2, ys + size + 22, name, size=12, color=DARK)

    # Arrow labels sit in the 186 px gap between boards.
    y_mid = ys + size / 2
    _line(svg, xs[0] + size + 10, y_mid, xs[1] - 10, y_mid)
    m1 = (xs[0] + size + xs[1]) / 2
    _label(svg, m1, y_mid - 30, "spawn: random empty cell", size=11)
    _label(svg, m1, y_mid + 34, "2 w.p. 0.9, else 4", size=11)
    _label(svg, m1, y_mid + 54, "(seeded RNG)", size=10, color=MUTED)

    # Arrow 2: behaviour-policy move.
    _line(svg, xs[1] + size + 10, y_mid, xs[2] - 10, y_mid)
    m2 = (xs[1] + size + xs[2]) / 2
    _label(svg, m2, y_mid - 30, "policy moves LEFT", size=11)
    _label(svg, m2, y_mid + 34, "r' = +4  (merge 2+2)", size=11, color=DARK)

    # Formula box.
    svg.append(f'<rect x="30" y="290" width="920" height="136" rx="8" '
               f'fill="{BOX}" stroke="{FRAME}" stroke-width="1.5"/>')
    _label(svg, 50, 314, "The update      gamma = 1  (the afterstate MDP is "
           "undiscounted)      alpha = 0.003", size=13, anchor="start", bold=True)
    for i, text in enumerate([
        "delta  =  r' + gamma * V(A')  -  V(A)          at game end "
        "(P' has no moves):  delta = -V(A)",
        "W[t, index]  +=  alpha * delta     on all 152 (tuple, orientation) "
        "reads of A",
        "V is the mean of those 152 reads, so every update shifts V by "
        "exactly alpha * delta.",
        "behaviour policy:  stage 1 uniform-random moves  ·  stage 2 the "
        "learned n-tuple policy",
    ]):
        _label(svg, 50, 340 + i * 21, text, size=11, color=MUTED, anchor="start")

    # Index-packing inset.
    svg.append(f'<rect x="30" y="452" width="920" height="72" rx="8" '
               f'fill="{BG}" stroke="{FRAME}" stroke-width="1.5" '
               f'stroke-dasharray="5,4"/>')
    _label(svg, 50, 474, "How the index is computed — row-0 tuple "
           "(cells 0, 1, 2, 3), codes clamped to 14, packed base-16:",
           size=11, anchor="start")
    _label(svg, 50, 498, "A  row-0 codes [1, 1, 0, 0]   ->   1 | 1&lt;&lt;4  =  "
           "0x11 = 17        A'  row-0 codes [2, 0, 0, 0]   ->   0x02 = 2",
           size=11, color=MUTED, anchor="start", mono=True)
    return "".join(svg) + "</svg>"


def pipeline_svg() -> str:
    w, h = 980, 460
    svg = _open(w, h)
    _title(svg, "Training pipeline — one command, two TD stages", w)

    main = [
        (30, "Stage 1 — TD(0)", ["uniform-random behaviour data",
                                 "seeds block 1e8"]),
        (270, "Stage 2 — TD(0) on-policy", ["the learned policy plays",
                                            "seeds 9e8 · alpha 0.003 · gamma 1"]),
        (510, "models/ntuple_v1.npz", ["1,000,000 games · 3.84 h",
                                       "72.3 games/s measured"]),
        (750, "evaluate.py", ["1,000 shared seeds", "block 7e9 · paired"]),
    ]
    for x, title, subs in main:
        _box(svg, x, 56, 210, 72, title, subs)
    for x1, x2 in [(240, 270), (480, 510), (720, 750)]:
        _line(svg, x1 + 4, 92, x2 - 4, 92)

    # Checkpoint / probe side boxes.
    _box(svg, 270, 180, 210, 72, "atomic checkpoint",
         ["every 8,192 games", "--resume continues exactly"])
    _box(svg, 510, 180, 210, 72, "512-game probe",
         ["every batch · seeds 5e9", "-> learning-curve row"])
    _line(svg, 135, 132, 340, 176, dashed=True)
    _line(svg, 375, 132, 375, 176, dashed=True)
    _line(svg, 445, 132, 575, 176, dashed=True)

    # Notes box.
    svg.append(f'<rect x="30" y="290" width="920" height="120" rx="8" '
               f'fill="{BOX}" stroke="{FRAME}" stroke-width="1.5"/>')
    _label(svg, 50, 312, "Two details that made the shipped model work",
           size=13, color=DARK, anchor="start")
    notes = [
        "1.  Traceless TD(0) on-policy stage 2 — measured TD(lambda) runs "
        "self-degraded once on-policy (peak p2048 0.686, sliding back under",
        "     0.35); TD(0) held above 0.5 from 200k games on.  Full "
        "evidence in DECISIONS.md.",
        "2.  Disjoint seed blocks — training (1e8 / 9e8), probes (5e9) and "
        "final evaluation (7e9) never overlap, so no evaluation game is",
        "     ever seen during training.",
    ]
    for i, text in enumerate(notes):
        _label(svg, 50, 336 + i * 20, text, size=12, color=MUTED, anchor="start")
    return "".join(svg) + "</svg>"


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    diagrams = {
        "architecture.svg": architecture_svg(),
        "ntuple_layout.svg": ntuple_layout_svg(),
        "td_update.svg": td_update_svg(),
        "pipeline.svg": pipeline_svg(),
    }
    for name, svg in diagrams.items():
        path = os.path.join(OUT, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(svg)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
