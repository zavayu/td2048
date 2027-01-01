"""Pygame front-end for 2048 (Phase 2).

All game rules come from :mod:`tile2048.engine`; this module only draws,
animates and routes input.  Design notes:

* The window is resizable: every layout number is recomputed from the
  current window size each frame (:meth:`GameUI._layout`), so nothing is
  hard-coded to one resolution.
* Animations follow the original game's timings — tiles slide for 100 ms,
  then merged tiles pop and the spawned tile appears over 200 ms.  Slide
  targets come from :func:`tile2048.engine.slide_row_with_map`, so the UI
  never re-implements merge logic.
* Best score is persisted to a small JSON file (``tile2048_best.json``).
* Undo uses the engine's snapshot/restore, which captures the RNG state,
  so undoing and replaying stays deterministic.
* Palette and animation constants are taken from the original 2048 source
  (``style/main.css``): page ``#faf8ef``, board and score boxes
  ``#bbada0``, empty cells ``rgba(#eee4da, .35)`` over the board, tile
  colours ``#eee4da … #edc22e`` with super tiles ``#3c3a32``, buttons
  ``#8f7a66``.
* Phase 4 additions: an optional ``agent`` — any object with
  ``act(board) -> Direction`` and ``option_values(board) -> (dirs, vals)``
  (e.g. :class:`tile2048.agents.NTupleAgent`) — powers the Hint feature and
  Watch AI mode.  The UI stays decoupled from the agents module and only
  duck-types the agent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame

from tile2048.engine import (
    BOARD_SIZE,
    Direction,
    Game,
    slide_row_with_map,
)

# --------------------------------------------------------------- constants

SLIDE_MS = 100      # original: "transition: 100ms ease-in-out"
POP_MS = 200        # original: pop / appear animations run 200 ms (after the slide)
SCORE_POP_MS = 600  # original: the score-addition floats up for 600 ms
ANIM_TOTAL_MS = SLIDE_MS + POP_MS

DEFAULT_BEST_PATH = "tile2048_best.json"

# Original palette (gabrielecirulli/2048, style/main.css)
BG_COLOR = (250, 248, 239)          # #faf8ef — page background
CONTAINER_COLOR = (187, 173, 160)   # #bbada0 — board + score boxes
TEXT_COLOR = (119, 110, 101)        # #776e65 — dark text
BRIGHT_TEXT = (249, 246, 242)       # #f9f6f2 — light text
BUTTON_COLOR = (143, 122, 102)      # #8f7a66 — buttons
SUPER_COLOR = (60, 58, 50)          # #3c3a32 — tiles above 2048


def _blend(fg, bg, alpha):
    """Alpha-composite *fg* over *bg* (browser ``rgba()`` semantics)."""
    return tuple(int(f * alpha + b * (1.0 - alpha)) for f, b in zip(fg, bg))


# rgba(238, 228, 218, 0.35) painted on the #bbada0 board
EMPTY_CELL_COLOR = _blend((238, 228, 218), CONTAINER_COLOR, 0.35)
# Overlay tints, also from the original CSS (.game-message / .game-won)
OVER_GAMEOVER_BG = _blend((238, 228, 218), CONTAINER_COLOR, 0.5)
OVER_WIN_BG = _blend((237, 194, 46), CONTAINER_COLOR, 0.5)

# value -> (tile background, tile text)
TILE_COLORS: Dict[int, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    2: ((238, 228, 218), TEXT_COLOR),
    4: ((237, 224, 200), TEXT_COLOR),
    8: ((242, 177, 121), BRIGHT_TEXT),
    16: ((245, 149, 99), BRIGHT_TEXT),
    32: ((246, 124, 95), BRIGHT_TEXT),
    64: ((246, 94, 59), BRIGHT_TEXT),
    128: ((237, 207, 114), BRIGHT_TEXT),
    256: ((237, 204, 97), BRIGHT_TEXT),
    512: ((237, 200, 80), BRIGHT_TEXT),
    1024: ((237, 197, 63), BRIGHT_TEXT),
    2048: ((237, 194, 46), BRIGHT_TEXT),
}


def tile_style(value: int):
    """Colors for a tile of *value*; everything above 2048 is the super tile."""
    if value in TILE_COLORS:
        return TILE_COLORS[value]
    return (SUPER_COLOR, BRIGHT_TEXT)


# Arrow keys and WASD, per the spec.
MOVE_KEYS = {
    pygame.K_UP: Direction.UP,
    pygame.K_w: Direction.UP,
    pygame.K_RIGHT: Direction.RIGHT,
    pygame.K_d: Direction.RIGHT,
    pygame.K_DOWN: Direction.DOWN,
    pygame.K_s: Direction.DOWN,
    pygame.K_LEFT: Direction.LEFT,
    pygame.K_a: Direction.LEFT,
}


# --------------------------------------------------------- best-score file

def load_best(path: str) -> int:
    """Read the persisted best score; 0 when missing or corrupt."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return max(0, int(json.load(fh)["best"]))
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def save_best(path: str, best: int) -> None:
    """Persist the best score; a failed write is not fatal."""
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"best": int(best)}, fh)
    except OSError:
        pass


# ------------------------------------------------------- animation planning

@dataclass
class Animation:
    """Everything the renderer needs to replay one move.

    ``slides``  : (src_cell, dst_cell, value) per tile that moved; merged
                  tiles appear twice, both pointing at the merge cell.
    ``merges``  : dst_cell -> merged value, for the pop animation.
    ``spawn``   : (row, col, value) of the new tile, or None.
    """

    start: int  # pygame.time.get_ticks() when the animation began
    slides: List[Tuple[Tuple[int, int], Tuple[int, int], int]]
    merges: Dict[Tuple[int, int], int]
    spawn: Optional[Tuple[int, int, int]]


def plan_move(old_board: np.ndarray, direction: Direction) -> Tuple[
    List[Tuple[Tuple[int, int], Tuple[int, int], int]],
    Dict[Tuple[int, int], int],
]:
    """Where every tile of *old_board* goes when *direction* is played.

    Uses the engine's own orientation and :func:`slide_row_with_map`, so
    the animation can never disagree with the rules.  Returns
    ``(slides, merges)`` as described on :class:`Animation`.
    """
    n = BOARD_SIZE
    if direction is Direction.LEFT:
        work, inv = old_board, lambda rp, cp: (rp, cp)
    elif direction is Direction.RIGHT:
        work = old_board[:, ::-1]
        inv = lambda rp, cp: (rp, n - 1 - cp)
    elif direction is Direction.UP:
        work = old_board.T
        inv = lambda rp, cp: (cp, rp)
    else:  # Direction.DOWN
        work = old_board.T[:, ::-1]
        inv = lambda rp, cp: (n - 1 - cp, rp)

    slides: List[Tuple[Tuple[int, int], Tuple[int, int], int]] = []
    landing: Dict[Tuple[int, int], List[int]] = {}
    for rp in range(n):
        _, _, dest = slide_row_with_map(work[rp])
        for cp in range(n):
            v = int(work[rp, cp])
            if v == 0:
                continue
            src, dst = inv(rp, cp), inv(rp, dest[cp])
            slides.append((src, dst, v))
            landing.setdefault(dst, []).append(v)
    merges = {dst: sum(vals) for dst, vals in landing.items() if len(vals) > 1}
    return slides, merges


@dataclass
class _Button:
    """A clickable rectangle with a label and an action name."""

    rect: Tuple[int, int, int, int]  # x, y, w, h (layout is recomputed)
    label: str
    action: str  # "undo" | "new" | "keep_going" | "hint"


# ------------------------------------------------------------- the UI class

class GameUI:
    """Interactive 2048 window.  All rules are delegated to the engine.

    Parameters
    ----------
    seed:
        Optional RNG seed (``play.py --seed``); ``None`` uses OS entropy.
    best_path:
        JSON file the best score is read from / written to.
    agent:
        Optional AI agent — anything with ``act(board) -> Direction`` and
        ``option_values(board) -> (dirs, vals)``.  When attached, the H key
        (and Hint button) shows the agent's recommended move with every
        option's value, and T starts Watch AI mode (the agent plays by
        itself at an adjustable speed, with pause and step).
    """

    def __init__(self, seed: Optional[int] = None, best_path: str = DEFAULT_BEST_PATH,
                 agent: Optional[object] = None):
        self._game = Game(seed=seed)
        self.best_path = best_path
        self.best = load_best(best_path)
        self._undo_stack: List[dict] = []
        self._anim: Optional[Animation] = None
        self._win_dismissed = False
        self._score_pop: Optional[Tuple[int, int]] = None  # (amount, start)
        self._mouse = (0, 0)
        self._quit = False
        self._tile_cache: Dict[Tuple[int, int], pygame.Surface] = {}
        self._font_cache: Dict[Tuple[int, bool], pygame.font.Font] = {}
        # Phase 4: AI integration.  ``agent`` is duck-typed (see module
        # docstring); watch state is plain scalars so tests can drive it.
        self._agent = agent
        self._watch = False
        self._watch_paused = False
        self._watch_speed = 8          # AI moves per second (1..60)
        self._watch_due = 0            # tick when the next AI move may fire
        self._hint = None              # (dirs, vals) of the last computed hint

    # ---------------------------------------------------------------- clock

    def _now(self) -> int:
        """Animation clock; overridable in tests to fast-forward time."""
        return pygame.time.get_ticks()

    def anim_done(self) -> bool:
        """True when no animation is running (input is accepted then)."""
        return self._anim is None or self._now() - self._anim.start >= ANIM_TOTAL_MS

    # ------------------------------------------------------------- actions

    def new_game(self, seed: Optional[int] = None) -> None:
        """Start a fresh game (N key / "New Game" button)."""
        self._anim = None
        self._undo_stack.clear()
        self._win_dismissed = False
        self._score_pop = None
        self._hint = None
        self._game.reset(seed)

    def undo(self) -> bool:
        """Step back one move; False when there is nothing to undo."""
        if not self._undo_stack:
            return False
        self._anim = None
        self._score_pop = None
        self._hint = None  # values were computed for the newer board
        self._game.restore(self._undo_stack.pop())
        if not self._game.won:
            self._win_dismissed = False  # winning again should re-show the banner
        return True

    def keep_going(self) -> None:
        """Dismiss the win banner and keep playing (button on the overlay)."""
        self._win_dismissed = True

    def try_move(self, direction: Direction) -> bool:
        """Play *direction* if legal and no animation is running.

        Returns True when the move was applied.  Updates score, best score,
        the undo stack and the animation state.
        """
        if not self.anim_done():
            return False
        return self._apply_move(direction)

    def _apply_move(self, direction: Direction) -> bool:
        """Apply *direction* without the animation gate (Watch AI path).

        Watch AI may interrupt a running animation so the requested speed
        is honoured; the new animation simply restarts from the current
        board, which keeps rendering consistent.
        """
        snap = self._game.snapshot()  # state *before* the move (undo target)
        result = self._game.move(direction)
        if not result.changed:
            return False
        self._undo_stack.append(snap)
        slides, merges = plan_move(snap["board"], direction)
        self._anim = Animation(
            start=self._now(),
            slides=slides,
            merges=merges,
            spawn=result.spawn,
        )
        if result.gained:
            self._score_pop = (result.gained, self._now())
        if self._game.score > self.best:
            self.best = self._game.score
            save_best(self.best_path, self.best)
        self._hint = None  # any hint for the old board is now stale
        return True

    # ------------------------------------------------------------ AI helpers

    def show_hint(self) -> Optional[Tuple]:
        """Store the agent's option values for the current board (H key).

        The renderer shows every legal move with its value and highlights
        the best one; the hint is cleared by the next move.  Returns
        ``(dirs, vals)`` or None when no agent is attached / game is over.
        """
        if self._agent is None or self._game.is_game_over():
            self._hint = None
            return None
        self._hint = self._agent.option_values(self._game.board)
        return self._hint

    def toggle_watch(self) -> bool:
        """T key: start / stop Watch AI.  False when no agent is attached."""
        if self._agent is None:
            return False
        self._watch = not self._watch
        if self._watch:
            self._watch_paused = False
            self._watch_due = self._now()  # first move fires immediately
        return self._watch

    def toggle_pause(self) -> bool:
        """Space / P keys: pause / resume Watch AI."""
        self._watch_paused = not self._watch_paused
        return self._watch_paused

    def set_watch_speed(self, value: int) -> int:
        """Set the Watch AI speed in moves per second, clamped to 1..60."""
        self._watch_speed = max(1, min(60, int(value)))
        return self._watch_speed

    def adjust_speed(self, delta: int) -> int:
        """- / = keys: change Watch AI speed by *delta* moves per second."""
        return self.set_watch_speed(self._watch_speed + delta)

    def step_watch(self) -> bool:
        """Play a single AI move (. key); works even while paused."""
        if self._agent is None or self._game.is_game_over():
            return False
        direction = self._agent.act(self._game.board)
        applied = self._apply_move(direction)
        self._watch_due = self._now() + max(1, int(1000 / self._watch_speed))
        return applied

    def ai_step(self) -> bool:
        """One Watch-AI tick, called every frame by :meth:`run`.

        Applies the agent's move when one is due (speed-gated by the
        clock).  Watch mode stops by itself when the game ends.
        """
        if self._agent is None or not self._watch or self._watch_paused:
            return False
        if self._game.is_game_over():
            self._watch = False  # auto-stop: nothing left to play
            return False
        if self._now() < self._watch_due:
            return False
        return self.step_watch()

    def show_win_overlay(self) -> bool:
        """Whether the "You win!" banner should be drawn right now."""
        return self._game.won and not self._win_dismissed and self.anim_done()

    def show_game_over(self) -> bool:
        """Whether the game-over screen should be drawn right now."""
        return self._game.is_game_over() and self.anim_done()

    # ------------------------------------------------------- pygame plumbing

    def _setup(self, size: Tuple[int, int] = (640, 760)) -> None:
        """Initialise pygame and open a resizable window."""
        pygame.init()
        pygame.display.set_mode(size, pygame.RESIZABLE)
        pygame.display.set_caption("2048")
        self._font_cache.clear()
        self._tile_cache.clear()

    def run(self) -> None:
        """Main loop: events in, frames out, until the window is closed."""
        self._setup()
        clock = pygame.time.Clock()
        while not self._quit:
            for event in pygame.event.get():
                self._handle_event(event)
            self.ai_step()  # Watch AI: no-op unless watching (Phase 4)
            self._draw()
            clock.tick(60)
        save_best(self.best_path, self.best)  # belt-and-braces
        pygame.quit()

    def _handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self._quit = True
        elif event.type == pygame.VIDEORESIZE:
            # Keep RESIZABLE so the user can keep dragging the corner.
            pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)
        elif event.type == pygame.MOUSEMOTION:
            self._mouse = event.pos
        elif event.type == pygame.MOUSEBUTTONDOWN:
            self._handle_click()
        elif event.type == pygame.KEYDOWN:
            self._handle_key(event.key)

    def _handle_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self._quit = True
        elif key in MOVE_KEYS:
            self.try_move(MOVE_KEYS[key])
        elif key in (pygame.K_u, pygame.K_BACKSPACE):
            self.undo()
        elif key == pygame.K_n:
            self.new_game()
        elif key == pygame.K_h:
            self.show_hint()
        elif key == pygame.K_t:
            self.toggle_watch()
        elif key in (pygame.K_SPACE, pygame.K_p):
            self.toggle_pause()
        elif key == pygame.K_PERIOD:
            self.step_watch()
        elif key in (pygame.K_MINUS, pygame.K_EQUALS):
            self.adjust_speed(-1 if key == pygame.K_MINUS else 1)

    def _handle_click(self) -> None:
        layout = self._layout()
        # Overlay buttons win over the persistent row (they cover the board).
        for button in self._overlay_buttons(layout):
            if self._hit(button, layout):
                self._press(button)
                return
        for button in layout.buttons:
            if self._hit(button, layout):
                self._press(button)
                return

    def _hit(self, button: _Button, layout) -> bool:
        x, y, w, h = button.rect
        return layout.rect(x, y, w, h).collidepoint(self._mouse)

    def _press(self, button: _Button) -> None:
        if button.action == "undo":
            self.undo()
        elif button.action == "new":
            self.new_game()
        elif button.action == "keep_going":
            self.keep_going()
        elif button.action == "hint":
            self.show_hint()

    # ---------------------------------------------------------------- layout

    @dataclass
    class Layout:
        """Every rectangle the renderer needs, in pixels."""

        w: int
        h: int
        cell: int
        gap: int
        board: Tuple[int, int, int, int]  # x, y, size, size
        title: Tuple[int, int, int, int]
        score_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
        best_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
        buttons: List[_Button] = field(default_factory=list)
        help_rect: Tuple[int, int, int, int] = (0, 0, 0, 0)

        def rect(self, x: int, y: int, w: int, h: int) -> pygame.Rect:
            return pygame.Rect(x, y, w, h)

        def cell_rect(self, r: int, c: int) -> pygame.Rect:
            x, y, size, _ = self.board
            return pygame.Rect(
                x + self.gap + c * (self.cell + self.gap),
                y + self.gap + r * (self.cell + self.gap),
                self.cell, self.cell,
            )

    def _layout(self) -> "GameUI.Layout":
        """Compute the layout from the *current* window size (resize-safe).

        The board is the fundamental unit: gaps are ~14% of a cell (the
        original uses 15 px on ~106 px tiles), the header ~0.9 cells, the
        button row ~0.55 cells, the help band two ~0.42-cell lines (long
        key lists wrap instead of running off the window).  Solving
        ``2*pad + 7.4*cell <= h`` and ``4.7*cell + 2*pad <= w`` for the
        cell size keeps everything proportional at any window shape.
        """
        surface = pygame.display.get_surface()
        w, h = surface.get_size() if surface is not None else (640, 760)
        pad = max(10, min(w, h) // 40)
        # 4.7 cells across incl. gaps; ~7.4 cells of vertical budget
        cell = max(16, min(int((w - 2 * pad) / 4.7), int((h - 2 * pad) / 7.4)))
        gap = max(3, round(cell * 0.14))
        header_h = max(28, round(cell * 0.9))
        buttons_h = max(24, round(cell * 0.55))
        help_h = 2 * max(13, round(cell * 0.42))
        board_size = 4 * cell + 5 * gap
        total_h = header_h + 2 * gap + board_size + buttons_h + help_h
        y0 = max(pad, (h - total_h) // 2)
        x0 = (w - board_size) // 2

        lay = self.Layout(
            w=w, h=h, cell=cell, gap=gap,
            board=(x0, y0 + header_h + gap, board_size, board_size),
            title=(x0, y0, board_size, header_h),
            # The help strip spans the full window width (not just the
            # board's): it is centred text and needs room to wrap.
            help_rect=(pad, y0 + header_h + gap + board_size + buttons_h + 4,
                       w - 2 * pad, help_h),
        )

        # Score / best boxes, right-aligned in the header (original layout).
        box_w = min(int(board_size * 0.21), (board_size - gap) // 2)
        box_h = int(header_h * 0.62)
        by = y0 + (header_h - box_h) // 2
        lay.best_box = (x0 + board_size - box_w, by, box_w, box_h)
        lay.score_box = (lay.best_box[0] - box_w - gap, by, box_w, box_h)

        bx, byy = x0, lay.board[1] + board_size + gap
        # "Hint" only exists when an agent is attached; the row always
        # spans the board width (the last button absorbs the rounding).
        specs = (("Undo", "undo"), ("Hint", "hint"), ("New Game", "new")) \
            if self._agent is not None else (("Undo", "undo"), ("New Game", "new"))
        k = len(specs)
        unit = (board_size - (k - 1) * gap) // k
        lay.buttons = []
        x = bx
        for i, (label, action) in enumerate(specs):
            w = unit if i < k - 1 else board_size - (x - bx)
            lay.buttons.append(_Button((x, byy, w, buttons_h), label, action))
            x += unit + gap
        return lay

    def _overlay_buttons(self, layout: "GameUI.Layout") -> List[_Button]:
        """Buttons drawn inside the win / game-over banner (empty if none)."""
        x, y, size, _ = layout.board
        bw = int(size * 0.42)
        bh = max(24, round(layout.cell * 0.5))
        by = y + size - int(size * 0.30)
        if self.show_game_over():
            return [
                _Button((x + (size - 2 * bw - layout.gap) // 2, by, bw, bh),
                        "Undo", "undo"),
                _Button((x + (size - 2 * bw - layout.gap) // 2 + bw + layout.gap,
                         by, bw, bh), "New Game", "new"),
            ]
        if self.show_win_overlay():
            return [
                _Button((x + (size - 2 * bw - layout.gap) // 2, by, bw, bh),
                        "Keep going", "keep_going"),
                _Button((x + (size - 2 * bw - layout.gap) // 2 + bw + layout.gap,
                         by, bw, bh), "New Game", "new"),
            ]
        return []

    # ------------------------------------------------------------ font cache

    def _font(self, size: int, bold: bool = False) -> pygame.font.Font:
        """Cached system font; tries the original's typeface first."""
        key = (size, bold)
        if key not in self._font_cache:
            self._font_cache[key] = pygame.font.SysFont(
                ["clearsans", "arial", "verdana"], size, bold=bold
            )
        return self._font_cache[key]

    # --------------------------------------------------------- tile surfaces

    def _tile_surface(self, value: int, cell: int) -> pygame.Surface:
        """Cached rounded-rect tile with its number, keyed by (value, cell)."""
        key = (value, cell)
        if key not in self._tile_cache:
            if len(self._tile_cache) > 256:  # resize storms could grow it
                self._tile_cache.clear()
            bg, fg = tile_style(value)
            surf = pygame.Surface((cell, cell), pygame.SRCALPHA)
            pygame.draw.rect(surf, bg, pygame.Rect(0, 0, cell, cell),
                             border_radius=max(2, cell // 18))
            digits = len(str(value))
            fs = int(cell * (0.55 if digits <= 2 else 0.45 if digits == 3 else 0.36))
            text = self._font(fs, bold=True).render(str(value), True, fg)
            text_rect = text.get_rect(center=(cell // 2, cell // 2))
            surf.blit(text, text_rect)
            self._tile_cache[key] = surf
        return self._tile_cache[key]

    # ------------------------------------------------------------- rendering

    def _draw(self) -> None:
        """Render one frame.  Safe to call repeatedly; cheap when idle."""
        screen = pygame.display.get_surface()
        if screen is None:
            return
        layout = self._layout()
        screen.fill(BG_COLOR)
        self._draw_header(screen, layout)
        self._draw_board(screen, layout)
        self._draw_buttons(screen, layout)
        self._draw_help(screen, layout)
        self._draw_overlays(screen, layout)
        self._draw_score_pop(screen, layout)
        pygame.display.flip()

    def _draw_header(self, screen, layout: "GameUI.Layout") -> None:
        tx, ty, tw, th = layout.title
        title = self._font(int(th * 0.72), bold=True).render("2048", True, TEXT_COLOR)
        screen.blit(title, (tx, ty + (th - title.get_height()) // 2))
        for box, label, value in (
            (layout.score_box, "SCORE", self._game.score),
            (layout.best_box, "BEST", self.best),
        ):
            bx, by, bw, bh = box
            pygame.draw.rect(screen, CONTAINER_COLOR,
                             pygame.Rect(bx, by, bw, bh), border_radius=max(2, bh // 8))
            lh = max(10, bh // 4)
            lab = self._font(lh).render(label, True, BRIGHT_TEXT)
            screen.blit(lab, lab.get_rect(center=(bx + bw // 2, by + lh // 2 + 2)))
            val = self._font(bh - lh, bold=True).render(str(value), True, BRIGHT_TEXT)
            screen.blit(val, val.get_rect(
                center=(bx + bw // 2, by + lh + (bh - lh) // 2 + 2)))

    def _pop_scale(self, p: float) -> float:
        """Scale factor following the original ``pop`` keyframes (0→1.2→1)."""
        if p < 0.5:
            return 2.4 * p
        return 1.2 - 0.4 * (p - 0.5)  # 1.2 at p=0.5, settles at 1.0

    def _blit_scaled(self, screen, surf, center, scale, alpha=255) -> None:
        """Blit *surf* centred at *center*, uniformly scaled and faded."""
        if scale <= 0.0:
            return
        w = max(1, int(round(surf.get_width() * scale)))
        h = max(1, int(round(surf.get_height() * scale)))
        scaled = pygame.transform.scale(surf, (w, h))
        if alpha < 255:
            scaled.set_alpha(alpha)
        screen.blit(scaled, scaled.get_rect(center=center))

    def _draw_board(self, screen, layout: "GameUI.Layout") -> None:
        bx, by, bsize, _ = layout.board
        pygame.draw.rect(screen, CONTAINER_COLOR, pygame.Rect(bx, by, bsize, bsize),
                         border_radius=max(3, layout.cell // 16))
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                pygame.draw.rect(screen, EMPTY_CELL_COLOR, layout.cell_rect(r, c),
                                 border_radius=max(2, layout.cell // 18))

        anim = self._anim
        if anim is None or self.anim_done():
            # Idle: draw the live board.
            for r in range(BOARD_SIZE):
                for c in range(BOARD_SIZE):
                    v = int(self._game.board[r, c])
                    if v:
                        screen.blit(self._tile_surface(v, layout.cell),
                                    layout.cell_rect(r, c))
            return

        t = self._now() - anim.start
        if t < SLIDE_MS:
            # Slide phase: every tile lerps from its old cell to its new one.
            p = t / SLIDE_MS
            for (src, dst, v) in anim.slides:
                s_rect = layout.cell_rect(*src)
                d_rect = layout.cell_rect(*dst)
                cx = s_rect.center[0] + (d_rect.center[0] - s_rect.center[0]) * p
                cy = s_rect.center[1] + (d_rect.center[1] - s_rect.center[1]) * p
                surf = self._tile_surface(v, layout.cell)
                screen.blit(surf, surf.get_rect(center=(cx, cy)))
            return

        # Pop phase: the settled board (spawn removed), merged tiles popping
        # in, and the new tile appearing — matching the original's timings.
        base = self._game.board.copy()
        if anim.spawn is not None:
            base[anim.spawn[0], anim.spawn[1]] = 0
        p = (t - SLIDE_MS) / POP_MS
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                v = int(base[r, c])
                if not v:
                    continue
                cell = layout.cell_rect(r, c)
                if (r, c) in anim.merges:
                    self._blit_scaled(screen, self._tile_surface(v, layout.cell),
                                      cell.center, self._pop_scale(p))
                else:
                    screen.blit(self._tile_surface(v, layout.cell), cell)
        if anim.spawn is not None:
            sr, sc, sv = anim.spawn
            self._blit_scaled(screen, self._tile_surface(sv, layout.cell),
                              layout.cell_rect(sr, sc).center, p, int(255 * p))

    def _draw_buttons(self, screen, layout: "GameUI.Layout") -> None:
        for button in layout.buttons:
            x, y, w, h = button.rect
            rect = pygame.Rect(x, y, w, h)
            hovered = rect.collidepoint(self._mouse)
            color = _blend(BRIGHT_TEXT, BUTTON_COLOR, 0.18) if hovered else BUTTON_COLOR
            pygame.draw.rect(screen, color, rect, border_radius=max(3, h // 8))
            label = self._font(int(h * 0.42), bold=True).render(button.label, True, BRIGHT_TEXT)
            screen.blit(label, label.get_rect(center=rect.center))

    def _help_text(self) -> str:
        """The bottom-strip text for the current state (watch or idle)."""
        if self._watch:
            state = ("paused" if self._watch_paused
                     else f"{self._watch_speed} moves/s")
            return f"watch AI · {state} · Space/P pause · . step · -/= speed · T stop"
        if self._agent is not None:
            return "Arrows / WASD move · U undo · H hint · N new · T watch AI · Esc quit"
        return "Arrows / WASD move · U undo · N new game · Esc quit"

    @staticmethod
    def _wrap_lines(text: str, font: pygame.font.Font, max_w: int) -> List[str]:
        """Greedy wrap of `` · ``-separated units into lines of <= *max_w* px.

        The units are the "key action" pairs, so they stay intact — a line
        never splits "N new" in half.  A unit wider than the strip is kept
        on its own line anyway (it simply overflows; only reachable on
        absurdly small windows).
        """
        sep = " · "
        lines: List[str] = []
        current = ""
        for unit in text.split(sep):
            candidate = f"{current}{sep}{unit}" if current else unit
            if not current or font.size(candidate)[0] <= max_w:
                current = candidate
            else:
                lines.append(current)
                current = unit
        if current:
            lines.append(current)
        return lines

    def _fit_help_lines(self, text: str, layout: "GameUI.Layout",
                        base_fs: int) -> Tuple[pygame.font.Font, List[str]]:
        """Largest font (base_fs..10) whose wrapped lines fit the help strip.

        Returns the font and the (<= 2) wrapped lines; on absurdly small
        windows where even 10 px overflows, the best effort at the floor
        is returned rather than nothing.
        """
        w, h = layout.help_rect[2], layout.help_rect[3]
        for fs in range(base_fs, 9, -1):
            font = self._font(fs)
            lines = self._wrap_lines(text, font, w)
            if len(lines) <= 2 and len(lines) * font.get_height() <= h:
                return font, lines
        return font, lines

    def _draw_help(self, screen, layout: "GameUI.Layout") -> None:
        """Bottom strip: hint line > watch status > default help text.

        The key lists are long, so the text is wrapped into (at most) two
        centred lines and the font is shrunk until every line fits the
        strip's width *and* height — nothing runs off the window at any
        size (the strip is two lines tall and spans the full width).
        """
        base_fs = max(12, int(layout.cell * 0.30))
        if self._hint is not None:
            self._draw_hint(screen, layout, base_fs)
            return
        font, lines = self._fit_help_lines(self._help_text(), layout, base_fs)
        x, y, w, h = layout.help_rect
        gap = max(2, layout.gap // 2)
        block = len(lines) * font.get_height() + gap * (len(lines) - 1)
        cy = y + (h - block) // 2
        for line in lines:
            surf = font.render(line, True, TEXT_COLOR)
            screen.blit(surf, surf.get_rect(
                center=(x + w // 2, cy + font.get_height() // 2)))
            cy += font.get_height() + gap

    def _draw_hint(self, screen, layout: "GameUI.Layout", fs: int) -> None:
        """One centred line: every legal move with its value, best in bold.

        Highest value first, using the agent's own ordering (values come
        pre-sorted or not — we highlight ``argmax``, ties go to the first).
        The font shrinks toward a 10 px floor until the whole line fits
        the strip's width (agent values stay board-scale, so the floor
        is never reached in practice).
        """
        dirs, vals = self._hint
        if len(dirs) == 0:
            self._hint = None
            return
        best = int(np.argmax(vals))
        # Shrink the font until the centred line fits; step keeps the
        # segments visually separated.
        for f in range(fs, 9, -1):
            norm, bold = self._font(f), self._font(f, bold=True)
            segs = [("Hint: ", norm, TEXT_COLOR)]
            for i, d in enumerate(dirs):
                # Marker for the best move: U+25CF renders in every font
                # the chain can resolve to (the fancier U+2605 is tofu
                # in the pygame fallback font on some systems).
                star = " ●" if i == best else ""
                segs.append((f"{Direction(int(d)).name} {float(vals[i]):.2f}{star}",
                             bold if i == best else norm,
                             SUPER_COLOR if i == best else TEXT_COLOR))
            step = max(8, layout.gap)
            widths = [font.size(text)[0] for text, font, _ in segs]
            total = sum(widths) + step * (len(segs) - 1)
            if total <= layout.help_rect[2]:
                break
        # Centre the whole line: measured widths, blit segment by segment.
        x = layout.help_rect[0] + (layout.help_rect[2] - total) // 2
        y = layout.help_rect[1] + layout.help_rect[3] // 2
        for (text, font, color), w in zip(segs, widths):
            screen.blit(font.render(text, True, color), (x, y - font.get_height() // 2 + 2))
            x += w + step

    def _draw_overlays(self, screen, layout: "GameUI.Layout") -> None:
        bx, by, bsize, _ = layout.board
        area = pygame.Rect(bx, by, bsize, bsize)
        if self.show_game_over():
            veil = pygame.Surface((bsize, bsize), pygame.SRCALPHA)
            veil.fill((238, 228, 218, 127))  # rgba(238,228,218,.5), as in the original
            screen.blit(veil, area)
            msg = self._font(int(bsize * 0.11), bold=True).render("Game over!", True, TEXT_COLOR)
            screen.blit(msg, msg.get_rect(center=(area.centerx, by + int(bsize * 0.30))))
            sub = self._font(int(bsize * 0.06)).render(f"Score: {self._game.score}", True, TEXT_COLOR)
            screen.blit(sub, sub.get_rect(center=(area.centerx, by + int(bsize * 0.42))))
        elif self.show_win_overlay():
            veil = pygame.Surface((bsize, bsize), pygame.SRCALPHA)
            veil.fill((237, 194, 46, 127))  # rgba(237,194,46,.5), as in the original
            screen.blit(veil, area)
            msg = self._font(int(bsize * 0.11), bold=True).render("You win!", True, TEXT_COLOR)
            screen.blit(msg, msg.get_rect(center=(area.centerx, by + int(bsize * 0.30))))
            sub = self._font(int(bsize * 0.06)).render(
                "2048 reached — keep going for a higher score!", True, TEXT_COLOR
            )
            screen.blit(sub, sub.get_rect(center=(area.centerx, by + int(bsize * 0.42))))
        # Overlay buttons are drawn by the same routine as the main row.
        for button in self._overlay_buttons(layout):
            x, y, w, h = button.rect
            rect = pygame.Rect(x, y, w, h)
            hovered = rect.collidepoint(self._mouse)
            color = _blend(BRIGHT_TEXT, BUTTON_COLOR, 0.18) if hovered else BUTTON_COLOR
            pygame.draw.rect(screen, color, rect, border_radius=max(3, h // 8))
            label = self._font(int(h * 0.42), bold=True).render(button.label, True, BRIGHT_TEXT)
            screen.blit(label, label.get_rect(center=rect.center))

    def _draw_score_pop(self, screen, layout: "GameUI.Layout") -> None:
        """"+N" floating above the score box for 600 ms (original behaviour)."""
        if self._score_pop is None:
            return
        amount, start = self._score_pop
        t = self._now() - start
        if t >= SCORE_POP_MS:
            self._score_pop = None
            return
        p = t / SCORE_POP_MS
        text = self._font(max(12, int(layout.cell * 0.34)), bold=True).render(
            f"+{amount}", True, BRIGHT_TEXT
        )
        text.set_alpha(int(255 * (1.0 - p)))
        y = layout.score_box[1] - 4 - int(26 * p)
        screen.blit(text, text.get_rect(midtop=(layout.score_box[0] + layout.score_box[2] // 2, y)))