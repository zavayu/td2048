"""Render README screenshots of the real UI into docs/img/.

Usage:
    python tools/render_docs.py

Everything here uses the shipped model (models/ntuple_v1.npz) and the real
engine, so the screenshots show what the game actually looks like:

    docs/img/game_mid.png    mid-game board, played by the trained agent
    docs/img/game_hint.png   the same position with the AI hint overlay (H)
    docs/img/game_watch.png  Watch AI mode frame (T key)
    docs/img/game_over.png   game-over overlay, after playing out a full game

Headless: SDL runs on the dummy video driver and frames are grabbed from the
display surface.  The best-score file is redirected into a temp directory so
tile2048_best.json is never touched.
"""

import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402  (must come after the video-driver switch)

from play import _load_agent  # the real agent-loading path  # noqa: E402
from tile2048.ui import GameUI  # noqa: E402

OUT_DIR = os.path.join(REPO, "docs", "img")
MODEL = os.path.join(REPO, "models", "ntuple_v1.npz")

# Deterministic seeds, one per shot; chosen so every board looks alive.
SEED_MID = 2048
SEED_HINT = 4096
SEED_WATCH = 8192
SEED_OVER = 262144

MID_MOVES = 110         # moves played before the mid-game / hint shots
                        # (score grows super-linearly; ~110 moves shows
                        # 64s and 128s on the board)
WATCH_MOVES = 88        # moves played before the watch-mode shot
MAXGameOver = 200_000   # safety cap while playing out to game over


def play_moves(ui, agent, count, until_over=False):
    """Apply up to *count* agent moves through the real UI state.

    Illegal moves (agent tie-breaks are deterministic, but a dead board can
    still reject one) fall back to the first legal direction.  Stops early
    when *until_over* and the board has no legal moves left.
    """
    played = 0
    while played < count:
        if until_over and ui._game.is_game_over():
            break
        legal = ui._game.legal_moves()
        if not legal:
            break
        d = agent.act(ui._game.board)
        if d not in legal:
            d = legal[0]
        ui._apply_move(d)
        played += 1
    return played


def settle_and_draw(ui):
    """Drop any running animation, then render a static frame."""
    ui._anim = None
    ui._score_pop = None
    ui._draw()


def save(ui, name):
    path = os.path.join(OUT_DIR, name)
    pygame.image.save(pygame.display.get_surface(), path)
    print("wrote", path)


def main():
    agent = _load_agent(MODEL)
    if agent is None:
        raise SystemExit(f"no model at {MODEL}; cannot render AI screenshots")

    os.makedirs(OUT_DIR, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        best_path = os.path.join(tmp, "best.json")

        # 1. mid-game: the trained agent plays MID_MOVES moves
        ui = GameUI(seed=SEED_MID, best_path=best_path, agent=agent)
        ui._setup((640, 760))
        play_moves(ui, agent, MID_MOVES)
        settle_and_draw(ui)
        save(ui, "game_mid.png")

        # 2. hint overlay on a fresh, similar position
        ui.new_game(seed=SEED_HINT)
        play_moves(ui, agent, MID_MOVES)
        ui.show_hint()
        settle_and_draw(ui)
        save(ui, "game_hint.png")

        # 3. watch mode: AI is driving, hint strip off
        ui.new_game(seed=SEED_WATCH)
        play_moves(ui, agent, WATCH_MOVES)
        ui.toggle_watch()
        ui._hint = None
        settle_and_draw(ui)
        save(ui, "game_watch.png")

        # 4. game over: fresh UI (watch mode off), play the same model out
        ui = GameUI(seed=SEED_OVER,
                    best_path=os.path.join(tmp, "best_over.json"), agent=agent)
        ui._setup((640, 760))
        play_moves(ui, agent, MAXGameOver, until_over=True)
        settle_and_draw(ui)
        save(ui, "game_over.png")


if __name__ == "__main__":
    main()