"""Play 2048 — the single command for the human player (and the AI).

Usage:
    python play.py            # normal game (random seed)
    python play.py --seed 7   # reproducible game (same seed => same spawns)
    python play.py --best other.json   # custom best-score file
    python play.py --watch    # watch the trained AI play by itself
    python play.py --watch --speed 20  # ...faster (moves per second)
    python play.py --model models/other.npz   # a different checkpoint

Controls: arrow keys or WASD to move, U/Backspace to undo, N for a new
game, Esc to quit.  With an agent attached (``--watch`` or a model that
loads): H shows the AI's suggested move with every option's value, T
starts/stops Watch AI, Space/P pauses it, ``.`` steps one move and -/=
change its speed.  The window is resizable.
"""

import argparse
import os
import sys

from tile2048.ui import DEFAULT_BEST_PATH, GameUI

MODEL_DEFAULT = os.path.join("models", "ntuple_v1.npz")


def _load_agent(path: str):
    """Build an NTupleAgent from a checkpoint, or None if unavailable.

    Never crashes the game: a missing / corrupt model just means "no AI",
    and the UI degrades to the plain human player.
    """
    if not os.path.exists(path):
        print(f"no model at {path!r}; playing without AI")
        return None
    try:
        import tile2048.agents as A
        ck = A.load_checkpoint(path)
        return A.NTupleAgent(ck["weights"])
    except Exception as exc:  # corrupt file, missing numba, ...
        print(f"could not load {path!r}: {exc}; playing without AI")
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Play 2048.")
    parser.add_argument("--seed", type=int, default=None,
                        help="RNG seed for a reproducible game")
    parser.add_argument("--best", default=DEFAULT_BEST_PATH,
                        help=f"best-score file (default: {DEFAULT_BEST_PATH})")
    parser.add_argument("--model", default=MODEL_DEFAULT,
                        help=f"n-tuple checkpoint to use (default: {MODEL_DEFAULT})")
    parser.add_argument("--watch", action="store_true",
                        help="start Watch AI mode immediately")
    parser.add_argument("--speed", type=int, default=8,
                        help="Watch AI speed in moves per second, 1..60 (default: 8)")
    args = parser.parse_args(argv)

    agent = _load_agent(args.model)
    ui = GameUI(seed=args.seed, best_path=args.best, agent=agent)
    if agent is not None:
        ui.set_watch_speed(args.speed)  # clamped to 1..60
        if args.watch:
            ui.toggle_watch()
    ui.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
