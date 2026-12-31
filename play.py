"""Play 2048 — the single command for the human player.

Usage:
    python play.py            # normal game (random seed)
    python play.py --seed 7   # reproducible game (same seed => same spawns)
    python play.py --best other.json   # custom best-score file

Controls: arrow keys or WASD to move, U/Backspace to undo, N for a new
game, Esc to quit.  The window is resizable.
"""

import argparse
import sys

from tile2048.ui import DEFAULT_BEST_PATH, GameUI


def main(argv=None):
    parser = argparse.ArgumentParser(description="Play 2048.")
    parser.add_argument("--seed", type=int, default=None,
                        help="RNG seed for a reproducible game")
    parser.add_argument("--best", default=DEFAULT_BEST_PATH,
                        help=f"best-score file (default: {DEFAULT_BEST_PATH})")
    args = parser.parse_args(argv)

    ui = GameUI(seed=args.seed, best_path=args.best)
    ui.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())