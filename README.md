# 2048 — engine, UI, and a learned AI that beats itself

A complete desktop 2048 in Python: the exact rules engine, a faithful pygame
clone of the original game (palette, animations, undo included), and a
reinforcement-learning agent — an n-tuple network trained with temporal
difference (TD(0)) on afterstates — that plays on its own, explains its
moves, and reaches the 2048 tile in 82% of games without any search.

Everything runs on a normal CPU desktop: no GPU, no deep-learning framework.
Just NumPy + Numba.

```
tile2048/
  engine.py    the rules (one source of truth, used by UI and agents alike)
  ui.py        the pygame window
  fast.py      Numba-jitted simulator for training/evaluation throughput
  agents.py    random / greedy baselines, n-tuple network, expectimax
train.py       one command to train
evaluate.py    one command to evaluate every agent on shared seeds
play.py        one command to play
models/        the trained weights (committed — playable with no retraining)
tools/         smoke tests, curve plotter, train-vs-play divergence harness
tests/         111 pytest tests (engine, UI, agents, fast simulator)
docs/          learning curves (SVG, dependency-free)
results/       generated: checkpoints, learning curves, eval reports (git-ignored)
```

## Setup

Python 3.11+ (developed and tested on 3.14), Windows or anywhere that runs
pygame.

```bat
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

(`requirements.txt` pins pygame-ce 2.5.9, numpy, numba, pytest — exactly five
packages. pygame-ce is an API-compatible pygame fork; it imports as `pygame`.)

Run the test suite to verify the install:

```bat
.venv\Scripts\python -m pytest -q
```

## Play

```bat
.venv\Scripts\python play.py
```

Controls: **arrow keys** or **WASD** to move, **U**/Backspace to undo,
**N** for a new game, **Esc** to quit. Slide and pop animations, the score
float, the win overlay with "Keep going", and the game-over screen all match
the original game's timings and palette. The best score persists between
runs (`tile2048_best.json`). The window is resizable.

### With the AI attached

A trained model is committed at `models/ntuple_v1.npz`, so AI features are
available out of the box (a missing/corrupt model degrades to plain human
play, with a notice):

```bat
.venv\Scripts\python play.py --watch           # watch the AI play by itself
.venv\Scripts\python play.py --watch --speed 20
.venv\Scripts\python play.py --model models\other.npz
```

With an agent attached the extra keys appear:

| key | effect |
|---|---|
| **T** | start/stop Watch AI (auto-stops on game over) |
| **Space** / **P** | pause / resume the watching AI |
| **.** | step one AI move (works while paused) |
| **−** / **=** | slow down / speed up (1..60 moves per second) |
| **H** | hint: every legal move with its value, best one highlighted |

## Train

```bat
.venv\Scripts\python train.py --games 1000000 --td0-onpolicy
```

Two stages, both learning from the network's own afterstates only — no
hand-coded strategy anywhere in the value function:

1. **TD(0) on uniform-random data** — broad afterstate coverage while the
   value function is poor.
2. **TD(0) on on-policy data** (`--td0-onpolicy`) — the learned n-tuple
   policy itself plays the games. γ=1 (the afterstate MDP is undiscounted),
   α=0.003.

Without `--td0-onpolicy`, stage 2 uses TD(λ) with replacing traces instead
(the default: λ=0.8, α=0.01).  The shipped weights use the traceless
configuration: measured TD(λ) runs on this architecture self-degraded once
on-policy (peak p2048 0.686, sliding back under 0.35), while TD(0) held
above 0.5 p2048 from 200k games on and never degraded — full evidence in
`DECISIONS.md`.

Every 8,192 games the driver writes an **atomic** checkpoint
(`results/checkpoints/train.npz`) plus a 512-game learning-curve row, so the
run is interruption-proof: after a crash,

```bat
.venv\Scripts\python train.py --games 500000 --resume
```

continues from exactly where it stopped (same seeds, same stream — the seed
sequence is a pure function of the game index). Pass `--games` on resume too:
the budget is a command-line argument, and omitting it would silently shrink
the run.

Useful flags: `--alpha`, `--stage1`/`--stage2` (split the budget),
`--td0-onpolicy` (traceless stage 2 — the shipped configuration),
`--no-traces` (TD(0) end to end), `--model-out`.

Plot the learning curves (dependency-free SVG writer, no matplotlib):

```bat
.venv\Scripts\python tools\plot_curves.py   # -> docs/learning_curves.svg
```

## Evaluate

```bat
.venv\Scripts\python evaluate.py
```

Every agent plays the **same** 1,000 fixed game seeds (paired, reproducible:
game *g* uses `7,000,000,000 + 7919·g`), reported in
`results/eval_table.md` / `results/eval_log.json`. Expectimax is ~2 orders
of magnitude slower per move, so it gets a smaller budget *by default* —
the exact game count and the total moves played are stored in the JSON.

### Measured results

Model: `models/ntuple_v1.npz`, trained on 1,000,000 games (3.84 h wall,
72.3 games/s measured overall; final training probe avg 44,645, p2048
84.8% on its own 512-game seed block).  Final evaluation on the 1,000
shared seeds:

| agent | games | games/s | avg score | max | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|---|---|
| random                 |  1000 | 4204.39 |    1084 |   3040  |   0.0% |   0.0% |   0.0% |   0.0% |   0.0% |
| greedy                 |  1000 | 1294.84 |    3102 |  11568  |  14.3% |   0.1% |   0.0% |   0.0% |   0.0% |
| ntuple                 |  1000 |   98.11 |   43356 | 117060  |  99.5% |  95.1% |  82.0% |  43.7% |   0.2% |
| expectimax             |    32 |    0.85 |   77718 | 148148  | 100.0% | 100.0% |  96.9% |  87.5% |  15.6% |

The n-tuple network alone reaches **2048 in 82.0%** of games with no search
(criterion: ≥80%).  The depth-2 expectimax stretch — 32 games, 112,591 moves
played, stated because it runs ~100× slower per move — pushes to 87.5%
p4096 and 15.6% p8192.

## Design decisions

The full reasoning lives in `DECISIONS.md` (environment, engine contract,
animations, the two Numba dispatch traps found and fixed, the probe-buffer
aliasing bug caught by the train-vs-play diff harness, the n-tuple + D4
symmetry design, TD details, checkpointing, and the Phase 4 Watch-AI
animation deviation). Highlights:

- **One engine, many consumers.** The UI and every agent go through the same
  rules; the fast simulator is validated for rule equivalence against it,
  not by RNG-stream identity (its splitmix64 stream differs by design).
- **Afterstates as the MDP.** V is learned on boards *after* the move but
  before the spawn; TD corrections arrive one step later. This is the
  standard n-tuple-2048 formulation and halves the branching factor vs
  state-based RL.
- **D4 symmetry by augmentation.** 19 n-tuples (4 rows, 4 cols, 9 2×2 blocks,
  2 diagonals) share one 65,536-entry table evaluated on all 8 orientations,
  so V is exactly invariant to rotating/flipping the board — 8× the data per
  update with 8× fewer parameters to store.
- **Determinism everywhere.** Every number reported in this README comes
  from a fixed seed block; training, probes, and final evaluation use
  disjoint blocks, so training never sees an evaluation game.

## Limitations

- The network is deliberately small (19 tables × 8 orientations of shared
  weights): it reaches 2048 in 82% of games but, without search, rarely
  pushes past 8192 (measured: 43.7% reach 4096, 0.2% reach 8192) —
  expectimax (the `--expectimax-*` flags in `evaluate.py`) is the tool for
  that (measured on its 32-game budget: 96.9% p2048, 87.5% p4096, 15.6%
  p8192).
- Training throughput is CPU-bound and drops as the policy strengthens
  (games get longer): measured 72.3 games/s overall on the shipped 1M-game
  run — 3.84 h wall. The jitted kernels share compiled code across games;
  this project does not use multiprocessing.
- The UI animation system is single-player-focused: Watch AI interrupts
  animations by restarting them from the current board (documented in
  `DECISIONS.md`) rather than queueing frames.
- `pygame-ce` is used instead of upstream pygame because the pinned Python
  (3.14) has no upstream-pygame wheel; the API surface used here is identical.