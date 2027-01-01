"""Headless smoke test for the Phase 2 UI.

Exercises the *rendering* path that unit tests skip: real pygame display
(dummy SDL driver), frame drawing in both animation phases, a window
resize, and the win/game-over overlays.  Exits non-zero on any error.
"""

import os
import sys
import tempfile

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame

from tile2048.engine import Direction, apply_move
from tile2048.ui import ANIM_TOTAL_MS, GameUI


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        ui = GameUI(seed=7, best_path=os.path.join(tmp, "best.json"))
        clock = [0]
        ui._now = lambda: clock[0]
        ui._setup((640, 760))

        # Play a game to exhaustion, drawing every animation phase.
        moves = 0
        for _ in range(5000):
            legal = ui._game.legal_moves()
            if not legal:
                break
            d = legal[moves % len(legal)]
            assert ui.try_move(d), f"legal move {d} rejected"
            # draw mid-slide, mid-pop, and after the animation
            for t in (0, 50, 100, 200, ANIM_TOTAL_MS):
                clock[0] += t if t else 0
                ui._draw()
            moves += 1
        print(f"played {moves} moves, score={ui._game.score}, "
              f"max_tile={ui._game.max_tile()}, best_file={ui.best}")

        # Resize: layout must recompute and frames must still draw.
        pygame.display.set_mode((320, 900), pygame.RESIZABLE)
        ui._draw()
        pygame.display.set_mode((900, 320), pygame.RESIZABLE)
        ui._draw()

        # Overlays: force a win and a game-over, draw each.
        ui._anim = None
        ui._game.board[:] = np.array(
            [[1024, 1024, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            dtype=np.int32)
        ui.try_move(Direction.LEFT)
        clock[0] += ANIM_TOTAL_MS
        assert ui.show_win_overlay(), "win overlay missing"
        ui._draw()

        ui._game.board[:] = np.array(
            [[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]],
            dtype=np.int32)
        assert ui._game.is_game_over()
        ui._draw()
        print("overlays drawn OK")

        # Phase 4: AI mode renders — hint row, watch status, three buttons,
        # and watch frames that interrupt each other's animations.
        class DuckAgent:
            DIRS = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)

            def act(self, board):
                for d in self.DIRS:
                    if apply_move(board, d)[2]:
                        return d
                raise SystemExit("no legal move")

            def option_values(self, board):
                dirs = [d for d in self.DIRS if apply_move(board, d)[2]]
                return (np.array(dirs, dtype=np.int64),
                        np.arange(len(dirs), dtype=float) + 0.5)

        ai = GameUI(seed=8, best_path=os.path.join(tmp, "ai_best.json"),
                    agent=DuckAgent())
        ai._now = lambda: clock[0]
        ai._setup((640, 760))
        ai.show_hint()
        ai._draw()                       # hint row with highlighted best
        ai._hint = None
        ai.toggle_watch()
        ai._draw()                       # watch status row
        for _ in range(8):
            clock[0] += 125
            assert ai.ai_step(), "watch step failed"
            ai._draw()                   # frames mid-animation (interrupted)
        print("watch AI + hint rendered OK")

        pygame.quit()
    print("UI smoke test OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
