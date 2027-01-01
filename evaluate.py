"""One-command evaluation driver (Phase 3/4).

Usage
-----
::

    python evaluate.py                      # 1000 shared seeds, n-tuple + expectimax depth 2
    python evaluate.py --games 500          # smaller budget
    python evaluate.py --expectimax-depth 3 --expectimax-games 8

Every agent is evaluated on the *same* fixed game seeds (a splitmix64
seed block; game *g* has state ``base + 7919*g``), so the comparison is
paired and fully reproducible.  Expectimax is much slower per move, so it
gets a smaller game budget *by default* — the exact count is reported in
the output and JSON (and the total moves played are reported too).

Agents
------
* ``random``      — uniform random legal move (baseline)
* ``greedy``      — one-ply merge-greedy with empties tiebreak (baseline)
* ``ntuple``      — trained n-tuple network, no search (the product)
* ``expectimax``  — depth-limited expectimax with the trained V as leaf
  evaluator (the stretch mode)

Outputs
-------
* ``results/eval_log.json``  — machine-readable measured summary
* ``results/eval_table.md``  — the comparison table (paste into README)
* stdout                    — the same table plus timing
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Optional

import numpy as np

import tile2048.fast as fast
import tile2048.agents as A

# ---------------------------------------------------------------- constants
EVAL_BASE = 7_000_000_000     # final-evaluation seed block (disjoint from
                              # both training blocks and the training probes)
DEFAULT_GAMES = 1000          # spec: every agent on the same 1000 seeds
DEFAULT_EXPE_GAMES = 32       # depth-2 expectimax ~4 games/sec -> keep small
DEFAULT_EXPE_DEPTH = 2
MODEL_DEFAULT = os.path.join("models", "ntuple_v1.npz")

LOG_JSON = os.path.join("results", "eval_log.json")
TABLE_MD = os.path.join("results", "eval_table.md")

THRESHOLDS = (512, 1024, 2048, 4096, 8192)


# ------------------------------------------------------------------ helpers

def _stats(scores: np.ndarray, max_tiles: np.ndarray, steps: np.ndarray,
           dt: float) -> dict:
    """Measured summary for one agent's game batch."""
    tiles = np.asarray(max_tiles, dtype=np.int64)
    return {
        "games": int(len(scores)),
        "games_per_sec": round(len(scores) / dt, 3) if dt > 0 else None,
        "avg_score": float(scores.mean()),
        "max_score": int(scores.max()),
        "std_score": float(scores.std()),
        "avg_steps": float(steps.mean()),
        **{f"p{t}": float((tiles >= t).mean()) for t in THRESHOLDS},
    }


def _run_fast_agents(n_games: int, base: int, weights: Optional[np.ndarray],
                     have_model: bool) -> dict:
    """random + greedy (+ ntuple when a model exists).  All on *base*."""
    out: dict = {}
    for name, policy in (("random", "random"), ("greedy", "greedy")):
        t0 = time.perf_counter()
        r = A.play_games(policy, n_games, base)
        dt = time.perf_counter() - t0
        out[name] = _stats(r["scores"], r["max_tiles"], r["steps"], dt)
        out[name]["seed_base"] = base
    if have_model:
        t0 = time.perf_counter()
        r = A.play_games("ntuple", n_games, base, weights=weights)
        dt = time.perf_counter() - t0
        out["ntuple"] = _stats(r["scores"], r["max_tiles"], r["steps"], dt)
        out["ntuple"]["seed_base"] = base
    return out


def _run_expectimax(n_games: int, base: int, weights: np.ndarray,
                    depth: int) -> dict:
    """Expectimax on the *first* n_games seeds of the shared block."""
    src = np.ascontiguousarray(A.TUPLE_SRC)
    seeds = A.derive_seeds(base, n_games)
    t0 = time.perf_counter()
    scores, steps, mc = A._expectimax_batch(weights, src, seeds, n_games,
                                            np.int64(depth))
    dt = time.perf_counter() - t0
    # _stats expects *tile values*; the batch kernel reports log2 codes,
    # so convert here (same 1 << code mapping play_games uses internally).
    out = _stats(scores, (1 << mc.astype(np.int64)), steps, dt)
    out["seed_base"] = base
    out["max_depth"] = depth
    out["moves_played"] = int(steps.sum())       # total moves across games
    return out


# ------------------------------------------------------------------- report

def _fmt_row(name: str, s: dict) -> str:
    return (f"| {name:<22} | {s['games']:>5} | {s['games_per_sec']:>7.2f} "
            f"| {s['avg_score']:>7.0f} | {s['max_score']:>6} "
            + "".join(f" | {100 * s[f'p{t}']:>5.1f}%" for t in THRESHOLDS)
            + " |")


def _markdown_table(results: dict) -> str:
    order = ["random", "greedy", "ntuple", "expectimax"]
    lines = [
        "| agent | games | games/s | avg score | max | 512 | 1024 | 2048 | 4096 | 8192 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in order:
        if name in results:
            lines.append(_fmt_row(name, results[name]))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------- driver

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--games", type=int, default=DEFAULT_GAMES)
    ap.add_argument("--expectimax-games", type=int, default=DEFAULT_EXPE_GAMES)
    ap.add_argument("--expectimax-depth", type=int, default=DEFAULT_EXPE_DEPTH,
                    choices=(1, 2, 3))
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--seed-base", type=int, default=EVAL_BASE)
    ap.add_argument("--out", default=None,
                    help="override results dir for json/md")
    args = ap.parse_args()

    results: dict = {}
    have_model = os.path.exists(args.model)
    weights = None
    if have_model:
        ck = A.load_checkpoint(args.model)
        weights = ck["weights"]

    # --- fast agents (random / greedy / ntuple), identical seeds ----------
    results.update(_run_fast_agents(args.games, args.seed_base, weights,
                                    have_model))

    # --- expectimax (smaller budget, count stated) -------------------------
    if have_model and args.expectimax_games > 0:
        results["expectimax"] = _run_expectimax(args.expectimax_games,
                                                args.seed_base, weights,
                                                args.expectimax_depth)
    if not have_model:
        print(f"warning: no model at {args.model}; ran random/greedy only")

    print()
    print(_markdown_table(results))

    out_json = args.out if args.out else LOG_JSON
    out_md = os.path.join(os.path.dirname(out_json), "eval_table.md") \
        if args.out else TABLE_MD
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({"seed_base": args.seed_base, "games": args.games,
                   "expectimax_games": args.expectimax_games,
                   "expectimax_depth": args.expectimax_depth,
                   "model": args.model if have_model else None,
                   "results": results}, f, indent=2)
    with open(out_md, "w") as f:
        f.write(_markdown_table(results))
    print(f"\nwrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()
