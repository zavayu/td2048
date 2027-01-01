# 2048 — engine, UI, and a learned AI that beats itself

A complete desktop 2048 in Python: the exact rules engine, a faithful pygame
clone of the original game (palette, animations, undo included), and a
reinforcement-learning agent — an **n-tuple network trained with temporal
difference learning on afterstates** — that plays on its own, explains its
moves, and reaches the 2048 tile in **82% of games without any search**.

Everything runs on a normal CPU desktop: no GPU, no deep-learning framework.
Just NumPy + Numba.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14-blue" alt="Python 3.14">
  <img src="https://img.shields.io/badge/tests-118%20passing-brightgreen" alt="118 tests passing">
  <img src="https://img.shields.io/badge/hardware-CPU%20only-blue" alt="CPU only">
  <img src="https://img.shields.io/badge/2048%20rate-82.0%25%20(no%20search-orange)" alt="82% reach 2048 without search">
</p>

## Screenshots

<table>
  <tr>
    <td align="center"><img src="docs/img/game_mid.png" width="320" alt="Mid-game board"><br><em>Mid-game, played by the trained agent (110 moves in)</em></td>
    <td align="center"><img src="docs/img/game_hint.png" width="320" alt="AI hint overlay"><br><em><b>H</b> — the AI's suggested move, every option's value shown</em></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/img/game_watch.png" width="320" alt="Watch AI mode"><br><em><b>T</b> — Watch AI: the agent plays unattended</em></td>
    <td align="center"><img src="docs/img/game_over.png" width="320" alt="Game over at 4096"><br><em>Game over — the shipped model reached 4096 (score 52,464)</em></td>
  </tr>
</table>

## Contents

- [Quick start](#quick-start)
- [Controls](#controls)
- [How it works](#how-it-works)
  - [Architecture](#architecture)
  - [The AI in one picture](#the-ai-in-one-picture)
- [Results](#results)
- [Training](#training)
- [Evaluation](#evaluation)
- [Project layout](#project-layout)
- [Tests](#tests)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [References](#references)

## Quick start

Requires Python 3.11+ (built and measured on 3.14.0; `requirements.txt` pins
that environment).  From a clean checkout:

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate       # macOS / Linux
python -m pip install -r requirements.txt

python play.py                    # play — hints and Watch AI load automatically
```

The trained model ships in the repo (`models/ntuple_v1.npz`, ~4.8 MB), so
the AI works with zero training.  A missing or corrupt checkpoint degrades
gracefully to the plain human game — it never crashes.

Other useful invocations:

```bash
python play.py --watch --speed 20   # start Watch AI immediately, 20 moves/s
python play.py --seed 7             # reproducible game (same seed => same spawns)
python train.py                     # quick 200k-game training run
python evaluate.py                  # benchmark all agents on shared seeds
```

## Controls

| Key | Action |
|---|---|
| Arrow keys / `W` `A` `S` `D` | Move |
| `U` / Backspace | Undo (full state, including RNG — replays identically) |
| `N` | New game |
| `Esc` | Quit |
| `H` | AI hint: every legal move with its value, best one bolded + `●` |
| `T` | Toggle Watch AI (the agent plays by itself) |
| `Space` / `P` | Pause Watch AI |
| `.` | Step Watch AI one move |
| `-` / `=` | Watch AI speed, 1–60 moves/s |

Mouse: **Undo / Hint / New Game** buttons, and **Keep going** on the win
overlay.  The window is resizable; the whole layout scales with it.

## How it works

### Architecture

One engine, many consumers — game logic is never duplicated:

<p align="center">
  <img src="docs/img/architecture.svg" alt="Architecture: engine, UI, fast simulator, agents" width="900">
</p>

| Module | Role |
|---|---|
| `tile2048/engine.py` | The rules: pure NumPy, seedable, zero UI imports.  Single source of truth for the UI *and* the agents. |
| `tile2048/ui.py` | The pygame window: original palette and animation timings, slide/merge/pop animations planned *by the engine*, undo, overlays, hint and Watch-AI strips. |
| `tile2048/fast.py` | Numba-jitted simulator over log2-code boards for training/evaluation throughput (~4,000 games/s); validated for rule equivalence against the engine. |
| `tile2048/agents.py` | The agents: random and greedy baselines, the n-tuple network (learned), and expectimax search on the learned value. |
| `play.py` / `train.py` / `evaluate.py` | The three one-command entry points. |

### The AI in one picture

2048 is modeled as an **afterstate MDP**: a state is the board right after a
move but *before* the random spawn, the reward is the merge score, γ = 1, and
a dead board is terminal.  The value function is an **n-tuple network** — 19
four-cell patterns (4 rows, 4 columns, 9 2×2 blocks, 2 diagonals), each an
exhaustive 65,536-entry table, evaluated in all 8 board orientations (D4
symmetry, exact by construction) and averaged:

<p align="center">
  <img src="docs/img/ntuple_layout.svg" alt="The 19 tuple patterns" width="900">
</p>

Learning is **temporal difference on afterstates**: play games, and per
transition nudge the tables by `delta = r' + V(A') − V(A)`
(`delta = −V(A)` at game end).  Training runs in two stages — first TD(0) on
uniform-random play for broad coverage, then the learned policy plays
on-policy.  The shipped configuration is traceless **TD(0) at α = 0.003**,
chosen after TD(λ) was *measured* to degrade this architecture (details and
numbers in [docs/ai_methodology.md](docs/ai_methodology.md) and
[DECISIONS.md](DECISIONS.md)):

<p align="center">
  <img src="docs/img/td_update.svg" alt="One TD update across all 152 slots" width="900">
</p>

At play time the agent needs **no search**: the optimal policy for this MDP
is a one-ply look at afterstates, `argmax over d of  r_d + V(A_d)` — one
table lookup per option, deterministic, ~98 games/s.  Depth-2 expectimax on
the same learned value is available as a stretch mode (~0.85 games/s, see
[Results](#results)).  The full end-to-end pipeline:

<p align="center">
  <img src="docs/img/pipeline.svg" alt="From seeds to shipped model" width="900">
</p>

## Results

`python evaluate.py` — every agent on the **same 1,000 game seeds**
(splitmix64 block `base = 7×10⁹`, game *g* = `base + 7919·g`), shipped model,
one CPU core:

| agent | games | games/s | avg score | max | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|---|---|
| random | 1,000 | 4,204 | 1,084 | 3,040 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| greedy | 1,000 | 1,295 | 3,102 | 11,568 | 14.3% | 0.1% | 0.0% | 0.0% | 0.0% |
| **ntuple (shipped)** | 1,000 | 98.1 | **43,356** | 117,060 | 99.5% | 95.1% | **82.0%** | 43.7% | 0.2% |
| expectimax (depth 2) | 32 | 0.85 | 77,718 | 148,148 | 100.0% | 100.0% | 96.9% | 87.5% | 15.6% |

The success criterion — *the trained model reaches 2048 in ≥ 80% of
evaluation games without search* — is **met: 82.0%**.  Expectimax on the
learned value pushes the stretch targets further (4096: 87.5%, 8192: 15.6%).

The 1,000,000-game training run that produced the shipped weights took
13,832.5 s (3.84 h) on one core.  The learning curve — probe average score
and per-tile reach rates, probed every 8,192 games on a fixed 512-seed block
disjoint from training:

<p align="center">
  <img src="docs/img/learning_curves.svg" alt="Learning curves: scores and 2048 reach rate" width="900">
</p>

> Regenerate with `python tools/plot_curves.py` (reads
> `results/curves/train_curve.csv`, writes the SVG — no matplotlib).

## Training

```bash
python train.py                                        # default: 200k games
python train.py --games 1000000 --td0-onpolicy --alpha 0.003   # the shipped config (~3.8 h)
python train.py --resume                               # continue from results/checkpoints
```

Two stages over disjoint seed blocks (stage 1: TD(0) on uniform-random data;
stage 2: on-policy data from the learned policy, TD(0) with `--td0-onpolicy`).
Everything is deterministic and crash-safe: games come from fixed seed blocks,
checkpoints are written atomically after every 8,192-game batch, and `--resume`
regenerates the exact same seed stream.  Outputs: `results/checkpoints/`,
`results/curves/train_curve.csv`, `results/train_log.json`, and the final
weights at `models/ntuple_v1.npz`.  Only measured numbers are written
anywhere.

## Evaluation

```bash
python evaluate.py                                      # 1,000 shared seeds + 32 expectimax games
python evaluate.py --games 500 --expectimax-depth 3 --expectimax-games 8
```

All fast agents (random / greedy / n-tuple) play the *same* seed block, so
the comparison is paired; expectimax is ~2 orders of magnitude slower per
move and gets a smaller, *stated* game budget.  Writes `results/eval_table.md`
(the table above) and `results/eval_log.json`.

## Project layout

```text
.
├── play.py                 # play: human game, hints, Watch AI
├── train.py                # train: two-stage TD curriculum
├── evaluate.py             # evaluate: all agents on shared seeds
├── requirements.txt        # pinned deps (Python 3.14 / Windows x64)
├── DECISIONS.md            # running log of design decisions + measurements
├── tile2048/
│   ├── engine.py           # the rules — single source of truth
│   ├── ui.py               # pygame window: palette, animations, undo, overlays
│   ├── fast.py             # Numba-jitted simulator (training/eval throughput)
│   └── agents.py           # random / greedy / n-tuple network / expectimax
├── models/
│   └── ntuple_v1.npz       # shipped weights (committed — playable as-is)
├── docs/
│   ├── ai_methodology.md   # the full AI write-up (start here)
│   └── img/                # README screenshots + diagrams (PNG + SVG)
├── tools/
│   ├── smoke_test.py       # dependency/JIT smoke test
│   ├── ui_smoke.py         # headless UI render exercise
│   ├── diff_train_play.py  # train-vs-play divergence harness
│   ├── smoke_expectimax.py # expectimax smoke check
│   ├── smoke_expectimax_ref.py  # expectimax vs pure-Python reference tree
│   ├── plot_curves.py      # learning-curve SVG from the training CSV
│   ├── render_diagrams.py  # regenerate the docs/img/*.svg diagrams
│   └── render_docs.py      # regenerate the README screenshots (headless)
├── tests/                  # 118 pytest tests (engine, fast, agents, UI)
└── results/                # generated artifacts (git-ignored)
```

## Tests

```bash
python -m pytest -q        # 118 tests, ~3 s, fully headless
```

Coverage includes: engine merge/slide semantics and undo replay; fast
simulator rule-equivalence, spawn-distribution statistics, and Numba
replay-parity; agent geometry (D4 closure, tuple packing), TD update modes,
train-vs-play policy parity, and expectimax against a pure-Python reference
tree; and the UI headlessly (animations, overlays, button hit-testing, help
text fitting at five window sizes).  `tools/ui_smoke.py` additionally
exercises real rendering of every animation phase; `tools/diff_train_play.py`
pins training and evaluation to the same move-selection kernel.

## Documentation

| Document | What it covers |
|---|---|
| [docs/ai_methodology.md](docs/ai_methodology.md) | The AI end to end: afterstate MDP, n-tuple networks, TD(0)/TD(λ) with the measured evidence, expectimax, the fast simulator, and the evaluation protocol. |
| [DECISIONS.md](DECISIONS.md) | Every design decision in order, with the measurements that drove it — including the two training runs that *failed* before the shipped configuration was chosen. |

## Limitations

- **CPU-only by design.**  No GPU, no deep RL; the n-tuple tables (~4.8 MB)
  are the whole model.  Training takes hours, not minutes — but it needs
  nothing but a laptop.
- **Pattern-level generalization only.**  The network generalizes across
  positions by sharing tables across the 8 symmetries; there is no
  learning *between* tuples.  This is the standard n-tuple design, and it
  works — 2048's structure is almost entirely local.
- **Code clamping.**  Tiles above 2¹⁴ share the top packing slot for pattern
  purposes; unreachable in the measured games (max tile seen: 8192+ in 0.2%
  of 1,000-game evaluation).
- **Expectimax is a stretch mode, not the product.**  Depth 2 costs ~1.2 s
  per move; depth 3 multiplies the tree again.  The no-search agent is the
  deliverable.
- **Timings are from one machine** (Ryzen 7 7800X3D, Windows).  Relative
  agent strengths are hardware-independent; absolute games/s are not.

## References

1. Szubert, I., & Li, W. K. (2014). *Temporal Difference Learning of N-Tuple
   Networks for the Game of 2048.* IEEE CIG 2014. — The formulation this
   project follows.
2. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An
   Introduction* (2nd ed.). MIT Press. — TD(0), TD(λ), eligibility traces.
3. Cirulli, G. (2014). *2048.* — The original game; palette, animation
   timings, and spawn distribution extracted from its source.