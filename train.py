"""One-command training driver for the n-tuple network (Phase 3).

Usage
-----
::

    python train.py                  # full default run (see STAGES below)
    python train.py --games 20000    # quick run (total game budget)
    python train.py --resume         # continue from results/checkpoints
    python train.py --no-traces      # TD(0)-only experiment
    python train.py --td0-onpolicy   # stage 2 TD(0), on-policy, no traces

The run is two TD stages (see DECISIONS.md):

1. **TD(0)**, uniform-random behaviour data — broad coverage of the
   afterstate space while V is still poor.
2. **TD(lambda)** with replacing traces and **on-policy** behaviour data:
   the learned n-tuple policy itself plays the training games, through the
   same kernel the evaluator uses, so the data distribution follows the
   improving policy.  The earlier greedy-data variant was *measured* to
   degrade the stage-1 policy (off-policy TD(lambda) on narrow greedy data
   pulls V toward greedy's value) — see DECISIONS.md.  ``--td0-onpolicy``
   swaps stage 2 to **TD(0)** (no traces), the configuration the n-tuple
   literature uses after TD(lambda) was *measured* to slide V downward on
   this architecture at both step sizes (DECISIONS.md, run-1/run-2 notes).
   No hand-coded strategy ever enters the value function; the only
   non-learned data generator is stage 1's uniform random.

Everything is deterministic and resumable:

* training games come from disjoint fixed seed blocks (``derive_seeds``);
* the state (weights, traces, stamps, global step counter, batch cursor)
  is checkpointed atomically after every batch, so a crash loses at most
  one batch and ``--resume`` continues exactly where it stopped;
* a fixed *evaluation* seed block (disjoint from training) is probed every
  batch and written to the learning-curve CSV.

Outputs
-------
* ``results/checkpoints/train.npz``  — resumable state (git-ignored)
* ``results/curves/train_curve.csv`` — one row per batch (learning curve)
* ``results/train_log.json``         — final measured summary
* ``models/ntuple_v1.npz``           — final weights (committed artifact)

Only *measured* numbers are written anywhere.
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
BATCH = 8192            # games per training batch (checkpoint granularity)
EVAL_GAMES = 512        # learning-curve probe size (policy = learned n-tuple)
TRAIN_BASE_1 = 100_000_000     # stage 1 seed block base
TRAIN_BASE_2 = 900_000_000     # stage 2 seed block base (disjoint)
EVAL_BASE = 5_000_000_000      # evaluation probe base (disjoint from both)
GAMMA = 1.0             # afterstate MDP, undiscounted (spec default)
LAMBDA = 0.8            # TD(lambda) trace decay
ALPHA = 0.01            # TD step size (tuned empirically, see train_log.json)

CKPT_DIR = os.path.join("results", "checkpoints")
CURVE_CSV = os.path.join("results", "curves", "train_curve.csv")
LOG_JSON = os.path.join("results", "train_log.json")
MODEL_OUT = os.path.join("models", "ntuple_v1.npz")

CSV_HEADER = ("stage,batch,games_done,games_per_sec,avg_score,max_score,"
              "p512,p1024,p2048,p4096,p8192,eval_avg,eval_max,"
              "eval_p512,eval_p1024,eval_p2048,eval_p4096,eval_p8192\n")


# ------------------------------------------------------------------ helpers

def _block_seeds(base: int, batch_index: int, n: int) -> np.ndarray:
    """Deterministic, disjoint seed block *batch_index* of block *base*."""
    return A.derive_seeds(base + batch_index * np.uint64(7919 * n), n)


def _save_ckpt(path: str, weights: np.ndarray,
               traces: Optional[np.ndarray], stamps: Optional[np.ndarray],
               **scalars) -> None:
    """Atomic checkpoint write (tmp file + os.replace).

    ``None`` traces/stamps are *omitted* (a ``None`` saved into np.savez
    becomes an object array that fails to load with ``allow_pickle=False``).
    """
    arrays = {"weights": np.ascontiguousarray(weights, dtype=np.float32)}
    if traces is not None:
        arrays["traces"] = np.ascontiguousarray(traces, dtype=np.float32)
    if stamps is not None:
        arrays["stamps"] = np.ascontiguousarray(stamps, dtype=np.int64)
    arrays.update(scalars)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _load_ckpt(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    return A.load_checkpoint(path)


def _probe(w: np.ndarray) -> dict:
    """Evaluate current weights on the fixed eval block (no updates)."""
    src = np.ascontiguousarray(A.TUPLE_SRC)
    seeds = _block_seeds(EVAL_BASE, 0, EVAL_GAMES)
    scores, steps, mc = A._play_batch(w, src, seeds, EVAL_GAMES, 2)
    tiles = (1 << mc.astype(np.int64))
    return {
        "eval_avg": float(scores.mean()),
        "eval_max": int(scores.max()),
        "eval_p512": float((tiles >= 512).mean()),
        "eval_p1024": float((tiles >= 1024).mean()),
        "eval_p2048": float((tiles >= 2048).mean()),
        "eval_p4096": float((tiles >= 4096).mean()),
        "eval_p8192": float((tiles >= 8192).mean()),
    }


# ------------------------------------------------------------------- driver

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--games", type=int, default=200_000,
                    help="total training-game budget (default 200000)")
    ap.add_argument("--stage1", type=int, default=None,
                    help="override stage-1 game count (TD(0) random data)")
    ap.add_argument("--stage2", type=int, default=None,
                    help="override stage-2 game count (TD(lambda), on-policy)")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--no-traces", action="store_true",
                    help="run TD(0) for the whole budget (experiment)")
    ap.add_argument("--td0-onpolicy", action="store_true",
                    help="stage 2 learns with TD(0) (no traces) on "
                         "on-policy data (see DECISIONS.md run-3 note)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from results/checkpoints/train.npz")
    ap.add_argument("--model-out", default=MODEL_OUT)
    args = ap.parse_args()
    if args.no_traces and args.td0_onpolicy:
        raise SystemExit("--no-traces and --td0-onpolicy are mutually "
                         "exclusive: the former is stage-1-only TD(0), the "
                         "latter keeps stage 2 (TD(0), on-policy)")

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CURVE_CSV), exist_ok=True)
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    ckpt_path = os.path.join(CKPT_DIR, "train.npz")

    src = np.ascontiguousarray(A.TUPLE_SRC)
    decay = A._build_decay_table(LAMBDA * GAMMA)      # 4097-entry power table

    # ---- state: fresh or resumed -----------------------------------------
    if args.resume:
        ck = _load_ckpt(ckpt_path)
        if ck is None:
            raise SystemExit("--resume given but no checkpoint found at "
                             f"{ckpt_path}")
        w = ck["weights"]
        traces = ck["traces"]
        stamps = ck["stamps"]
        gstep = ck["global_step"]
        stage = ck["stage"]
        done_in_stage = ck["games_done_stage"]
        done_total = ck["games_done"]
        batch_idx = done_in_stage // BATCH
        print(f"resumed: stage {stage}, {done_total} games done total, "
              f"global_step {gstep}")
    else:
        w = np.zeros((A.N_TUPLES, A.TABLE_SIZE), np.float32)
        traces = None
        stamps = None
        gstep = np.int64(0)
        stage = 1
        done_in_stage = 0
        done_total = 0
        batch_idx = 0
        # truncate the curve so a fresh run doesn't mix with stale rows
        if os.path.exists(CURVE_CSV):
            os.remove(CURVE_CSV)

    # stage budgets
    total = args.games
    s1 = args.stage1 if args.stage1 is not None else min(total, 30_000)
    s2 = args.stage2 if args.stage2 is not None else max(0, total - s1)
    if args.no_traces:
        s1, s2 = total, 0

    # (stage id, games, mode, behaviour policy; 0=random 1=greedy 2=n-tuple)
    s2_mode = 0 if args.td0_onpolicy else 1
    stages = [(1, s1, 0, 0), (2, s2, s2_mode, 2)]   # stage 2 is on-policy
    print(f"config: total {total} games | stage1 {s1} (TD(0) random) | "
          f"stage2 {s2} ({'TD(0)' if s2_mode == 0 else 'TD(lambda)'} "
          f"on-policy) | alpha {args.alpha} gamma {GAMMA}", flush=True)
    # on resume: skip stages already completed (checkpoint's stage onward)
    stages = [t for t in stages if t[0] >= stage]
    curve_file = open(CURVE_CSV, "a")
    if done_total == 0:
        curve_file.write(CSV_HEADER)

    t_start = time.perf_counter()
    games_this_run = 0
    for (st, budget, st_mode, st_policy) in stages:
        if st != stage:
            # entering a new stage: traces start empty, counter keeps running
            if st_mode == 1:
                traces = np.zeros((A.N_TUPLES, A.TABLE_SIZE), np.float32)
                stamps = np.full((A.N_TUPLES, A.TABLE_SIZE), np.int64(-1),
                                 dtype=np.int64)
            stage = st
            done_in_stage = 0
            batch_idx = 0
        if st_mode == 1 and traces is None:
            # resuming a TD(0) checkpoint into a TD(lambda) stage: trace
            # state was never persisted, so restart traces from empty.
            # Weights, global step and the batch cursor carry over exactly.
            traces = np.zeros((A.N_TUPLES, A.TABLE_SIZE), np.float32)
            stamps = np.full((A.N_TUPLES, A.TABLE_SIZE), np.int64(-1),
                             dtype=np.int64)
        remaining = budget - done_in_stage
        while remaining > 0:
            n = int(min(BATCH, remaining))
            seeds = _block_seeds(TRAIN_BASE_1 if st == 1 else TRAIN_BASE_2,
                                 batch_idx, n)
            t0 = time.perf_counter()
            scores, steps, mc, gstep = A._train_batch(
                w, traces if st_mode == 1 else np.zeros((1, 1), np.float32),
                stamps if st_mode == 1 else np.zeros((1, 1), np.int64),
                decay if st_mode == 1 else np.zeros(1, np.float32),
                src, seeds, n, np.int64(gstep), np.float64(args.alpha),
                np.float64(GAMMA), np.int64(st_mode), np.int64(st_policy))
            dt = time.perf_counter() - t0
            gstep = np.int64(gstep)      # returned counter is authoritative
            done_in_stage += n
            done_total += n
            games_this_run += n
            batch_idx += 1
            remaining -= n

            probe = _probe(w)
            tiles = (1 << mc.astype(np.int64))
            row = (f"{st},{batch_idx},{done_total},{n / dt:.1f},"
                   f"{scores.mean():.0f},{scores.max()},"
                   f"{(tiles >= 512).mean():.3f},{(tiles >= 1024).mean():.3f},"
                   f"{(tiles >= 2048).mean():.3f},{(tiles >= 4096).mean():.3f},"
                   f"{(tiles >= 8192).mean():.3f},"
                   f"{probe['eval_avg']:.0f},{probe['eval_max']},"
                   f"{probe['eval_p512']:.3f},{probe['eval_p1024']:.3f},"
                   f"{probe['eval_p2048']:.3f},{probe['eval_p4096']:.3f},"
                   f"{probe['eval_p8192']:.3f}\n")
            curve_file.write(row)
            curve_file.flush()
            print(f"[stage {st} batch {batch_idx}] {done_total} games | "
                  f"{n / dt:.0f} games/s | train avg {scores.mean():.0f} "
                  f"max {scores.max()} | eval avg {probe['eval_avg']:.0f} "
                  f"p2048 {probe['eval_p2048']:.2f}")

            # atomic checkpoint after every batch
            _save_ckpt(ckpt_path, w,
                       traces if st_mode == 1 else None,
                       stamps if st_mode == 1 else None,
                       global_step=np.int64(gstep),
                       games_done=np.int64(done_total),
                       games_done_stage=np.int64(done_in_stage),
                       stage=np.int64(st))

        if st == 2 and s2 == 0:
            break
        if done_total >= total:
            break

    curve_file.close()

    # ---- final model + measured summary ------------------------------------
    final = _probe(w)
    A.save_checkpoint(args.model_out, w, None, None,
                      global_step=int(gstep), games_done=done_total,
                      alpha=np.float32(args.alpha), gamma=np.float32(GAMMA),
                      lam=np.float32(LAMBDA))
    summary = {
        "games_trained_total": done_total,
        "games_this_run": games_this_run,
        "global_step": int(gstep),
        "wall_seconds": round(time.perf_counter() - t_start, 1),
        "games_per_sec_overall": round(games_this_run /
                                       max(time.perf_counter() - t_start, 1e-9), 1),
        "alpha": args.alpha, "gamma": GAMMA, "lambda": LAMBDA,
        "stage2_mode": s2_mode,
        "traces_used": ((not args.no_traces) and s2 > 0
                        and not args.td0_onpolicy),
        "eval_games": EVAL_GAMES,
        "eval_seed_base": EVAL_BASE,
        **final,
        "model_out": args.model_out,
    }
    os.makedirs(os.path.dirname(LOG_JSON), exist_ok=True)
    with open(LOG_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()