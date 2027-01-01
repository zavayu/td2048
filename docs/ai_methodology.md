# How the AI works — methodology

This document explains, end to end, how the 2048 agents in this repository are
built and trained: the problem formulation, the value function, the learning
algorithm, the search mode, and the evaluation protocol.  Every number quoted
here is *measured* on this repository (see [DECISIONS.md](../DECISIONS.md) for
the full decision trail); nothing is estimated or borrowed from elsewhere.

The short version: **2048 is modeled as an afterstate Markov decision
process, the value function is a hand-built n-tuple network (19 four-cell
patterns × 8 symmetries, learned by temporal-difference updates on a
CPU), and the shipped agent plays it with a single argmax — no search.**
Depth-2 expectimax on top of the same value function is the stretch mode.

<p align="center">
  <img src="img/pipeline.svg" alt="Training and play pipeline" width="900">
</p>

---

## 1. Problem formulation: the afterstate MDP

A 2048 game alternates two deterministic-ish stages: the player slides the
board (fully deterministic given board + direction), then the game spawns one
new tile at a uniformly random empty cell (2 with probability 0.9, 4 with
probability 0.1 — the original game's distribution, encoded as
`SPAWN_PROB_SMALL = 0.9` in `tile2048/agents.py`).

Instead of learning a value over *boards*, this project learns a value over
**afterstates**: the board *after* a move is applied but *before* the random
spawn (`Game.afterstate(direction)` in `tile2048/engine.py` exposes exactly
this).  Three reasons:

1. **The player's decision only concerns afterstates.**  From a board, the
   player picks a direction; the result of that pick is an afterstate.  The
   spawn that follows is outside the player's control, so evaluating "board +
   pending spawn" mixes decision and chance in one quantity.  Splitting them
   keeps the Bellman backup clean.
2. **Half the state space.**  A board with a pending spawn is a strictly
   larger object than the afterstate that produced it; afterstate TD learning
   (Szubert & Li, 2014) sidesteps modeling the spawn-then-move composite
   transition explicitly.
3. **Merges are the only thing that matters locally.**  All the structure a
   move needs — which tiles collide, what score they earn — is visible in the
   afterstate itself.

The MDP, as implemented in `_train_batch` / `_play_batch`
(`tile2048/agents.py`):

| Element | Definition |
|---|---|
| State | afterstate *A* (16 cells, log2 tile codes) |
| Action | direction *d* ∈ {UP, RIGHT, DOWN, LEFT} (legal only) |
| Transition | *A* —move *d*→ *P'* (deterministic merge), then *P'* —spawn→ *A'*: uniform empty cell, tile 2 w.p. 0.9 / 4 w.p. 0.1.  No spawn if the move changed nothing. |
| Reward | *r'* = score earned by the move into *A'* (sum of merged tile values); 0 for a no-merge move |
| Discount | γ = 1.0 (`train.py: GAMMA`) — the MDP is finite-horizon (games end), so no discounting |
| Terminal | *P'* has no legal moves.  Treated as V(terminal) = 0, which makes the terminal TD error simply `delta = −V(A)` |

Because the transition is "deterministic move, then one random spawn", the
optimal policy for this MDP is a **one-ply look at afterstates**:

> choose  *d = argmax<sub>d legal</sub>  [ r_d + V(A_d) ]*

where *r_d* is the merge score of direction *d* and *V* is the learned value
of the resulting afterstate.  That is literally the play rule implemented in
`NTupleAgent.act` (§4) — the learned *V* is the entire policy.

## 2. The value function: an n-tuple network

`V(A)` is an **n-tuple network**: a sum of small, exhaustive lookup tables,
one per *pattern* of cells.  It is the classic function approximator for
2048 (Szubert & Li, 2014) and fits this project's CPU-only, no-deep-learning
constraint perfectly: no gradient descent through a network, no backprop —
just table updates.

### 2.1 Pattern geometry

<p align="center">
  <img src="img/ntuple_layout.svg" alt="The 19 tuple patterns on the 4x4 board" width="900">
</p>

There are **19 tuples** (`_build_tuples`, `tile2048/agents.py`), in a fixed
order so saved models are reproducible:

- 4 rows
- 4 columns
- 9 2×2 blocks (top-left corners, row-major)
- 2 main diagonals

Why four cells?  A 4-cell pattern has 16⁴ = **65,536** possible contents,
which is small enough to tabulate *exhaustively* — no hashing, no function
approximation error, no generalization needed *within* a pattern.  And four
cells are exactly enough to see everything that governs a merge: two equal
adjacent tiles.  Rows and columns capture "line" merges, 2×2 blocks capture
"corner" merges, diagonals catch the diagonal-adjacent structures that
blocks miss.

### 2.2 Encoding: log2 codes packed into one 16-bit index

Boards are stored as log2 codes (0 = empty, *k* = tile 2^k).  For each tuple,
the four cell codes are clamped at 14 and packed base-16 into one index
(`_pack`):

```text
codes [1, 2, 3, 4]  ->  index = 1 | 2<<4 | 3<<8 | 4<<12 = 0x4321 = 17,185
```

Tiles above 2¹⁴ (code > 14) share the top slot.  This never mattered in
practice: across the 1,000-game evaluation the network's games never needed
to distinguish 2¹⁵ from 2¹⁶ for *pattern* purposes (the fast simulator clamps
much higher, at code 17, for arithmetic safety).

Each tuple therefore owns a `65536`-entry `float32` table.  Total model size:
19 × 65,536 × 4 bytes ≈ **4.75 MiB** — the shipped
`models/ntuple_v1.npz` is 4,982,260 bytes.

### 2.3 Exact D4 symmetry by shared-table augmentation

A 2048 board and its rotations/reflections are the same position.  Rather
than training eight tables (8× the parameters, 8× the data needed to fill
them), the network stores **one table per tuple** and evaluates it in **all 8
orientations** of the board (`_build_orientations`):

- The 8 orientations are generated by composing two index-map generators —
  rot90 clockwise and mirror — into the full dihedral group D4.
- The tuple *family* is closed under this group: rows map to columns, 2×2
  blocks map to 2×2 blocks, diagonals map to diagonals
  (verified in `tests/test_agents.py`).  Closure is what makes the
  augmentation exact rather than approximate.
- Every read *and* every TD update touches the same `W[t]` table in all 8
  orientations, so `V` is **exactly** D4-invariant by construction, and
  every observed position reinforces its symmetric twins 8 times over.

### 2.4 The value itself

`_value` sums 152 table reads (19 tuples × 8 orientations) and returns the
mean as `float32` (accumulated in `float64`):

```text
V(b) = (1 / 152) · Σ over (orientation o, tuple t) of  W[t, pack(orient_o(b))]
```

The mean keeps values on a stable scale regardless of board contents, which
is what lets a single global step size α work uniformly across all slots.

## 3. Learning: temporal differences on afterstates

<p align="center">
  <img src="img/td_update.svg" alt="One TD update: delta from the next afterstate, applied to all 152 slots" width="900">
</p>

### 3.1 The update

Training plays whole games and applies one TD correction per transition.
For an interior transition *A* →(spawn) *P'* →(move *d*) *A'* earning score
*r'*:

```text
delta = r' + γ·V(A') − V(A)          (γ = 1)
```

At game end (*P'* has no legal moves), V(terminal) = 0 gives:

```text
delta = −V(A)
```

`delta` is then applied to afterstate *A* — all 152 of its (tuple,
orientation) slots (`_touch_update`):

| Mode | Update rule | Used in |
|---|---|---|
| TD(0) | `W += α · delta` | stage 1, and the shipped stage 2 |
| TD(λ) | online *replacing traces*: per slot, `trace = trace·(λγ)^age + 1` (age from a last-touch stamp table, decay read from a precomputed power table `DECAY[k] = (λγ)^k`, λ = 0.8), then `W += α · delta · trace` | experimental (measured to degrade — see §3.3) |

The trace machinery is timestamp-based rather than per-game arrays: a single
monotonic `global_step` counter shared by every game stamps each touched
slot, so ages are just differences — no trace decay loop over history.

### 3.2 The two-stage curriculum

`train.py` runs two stages over disjoint seed blocks:

1. **Stage 1 — TD(0), uniform-random behaviour data** (30,000 games by
   default).  While *V* is near-zero, random play wanders the whole
   afterstate space and fills tables broadly.  This is the standard cold-start
   for n-tuple 2048.
2. **Stage 2 — on-policy data from the learned policy.**  The n-tuple agent
   itself plays the training games, through the *same* `_select_move` kernel
   the evaluator uses (pinned by a regression test), so the data distribution
   follows the improving policy instead of fighting it.

The **shipped model** (`models/ntuple_v1.npz`) was trained with stage 2 in
**TD(0), α = 0.003** (`--td0-onpolicy`): 1,000,000 games total, 13,832.5 s
wall (3.84 h, 72.3 games/s overall).

### 3.3 Why TD(0) and not TD(λ) — the measured evidence

TD(λ) is the textbook default, and this project measured it before shipping
anything.  Two runs trained stage 2 with TD(λ) + replacing traces:

| Run | Stage-2 config | Outcome (p2048 on 512-game probes) |
|---|---|---|
| Run 2 | TD(λ), α = 0.01 | peaked **0.686** at 136k games, then slid monotonically-with-noise to **0.334** by 1M |
| Run 3a | TD(λ), α = 0.003 | held ~0.45–0.51 through batch 48, then slid to **0.28–0.33** |

Both slid; the trace kernels audited clean and the tables are exact (no
hash collisions possible), which left the *regime* as the suspect.  The
n-tuple 2048 literature converges with plain TD(0) on afterstates — the
CPU-only reference implementation (Aaronc123814/2048, same architecture
family) reports no traces and 85.0% p2048 at 50k episodes, 98.5% at 700k.

So run 3 switched stage 2 to traceless TD(0) on the same on-policy data
(`--td0-onpolicy`, config-only change; kernels, seeds, and eval blocks
untouched).  Measured result: p2048 held above 0.5 from 200k games on (batch
21: 0.508) and **never degraded again**, finishing at probe p2048 0.848.
Side effect: stage 2 ran ~2.2× faster without traces (245 vs ~110 games/s at
launch — trace decay/eligibility over 19 × 65,536 float32 cells was
dominating memory bandwidth).

An earlier variant also failed measurement and was dropped: feeding
*greedy* (hand-heuristic) data into stage 2 pulled *V* toward greedy's own
value distribution — a 200k-game run's eval average fell 12,541 → ~4,504
monotonically through stage 2.  **No hand-coded strategy ever enters the
value function**; the only non-learned data generator is stage 1's uniform
random.

### 3.4 Determinism, checkpoints, seed hygiene

- Game *g* of a block is driven by splitmix64 state `base + 7919·g`
  (`derive_seeds`) — a pure function of `(base, index)`, so `--resume`
  regenerates the exact same stream after a crash.
- Checkpoints are written **atomically** (tmp + `os.replace`) after every
  batch of 8,192 games; a crash loses at most one batch.
- Four disjoint fixed seed blocks keep training, probing, and evaluation
  statistically independent: stage 1 `1×10⁸`, stage 2 `9×10⁸`, learning-curve
  probes `5×10⁹` (512 games), final evaluation `7×10⁹` (1,000 games).
  Training never sees an evaluation game.
- A learning-curve probe (512 fixed seeds, learned policy) runs every batch
  and appends one row to `results/curves/train_curve.csv` — the source of
  the plot embedded in the README.

## 4. Playing: the policy without search

`NTupleAgent.act` implements the MDP's optimal one-ply rule directly:

```text
d = argmax over legal moves of  Q(d) = r_d + V(A_d)
```

- Ties (within 1e-9) break on direction order (UP, RIGHT, DOWN, LEFT),
  matching the batch evaluator exactly.
- The agent is deterministic: same board ⇒ same move, no sampling, no
  per-game state (`reset` is a no-op).
- `option_values` exposes the same Q-values for the UI's hint strip
  (press **H**): every legal move with its value, best one bolded with a ●
  marker — see `docs/img/game_hint.png`.

This is why the shipped agent needs no search at all: the learned table *is*
the policy.  Measured on 1,000 shared seeds: **82.0% of games reach the 2048
tile**, average score 43,356, at ~98 games/s on one CPU core.

## 5. The stretch mode: expectimax on the learned value

`ExpectimaxAgent` layers depth-limited expectimax search on top of the same
trained *V* — search amplifies the learned evaluation rather than replacing
it:

- **MAX nodes** are player boards, **CHANCE nodes** are afterstates.  Each
  CHANCE node expands every empty cell × {2, 4} (weights 0.9 / 0.1); with 14
  empties that is 28 children.
- Player moves are expanded `max_depth` levels below the root; **leaves sit
  at level 2·max_depth − 1** and are scored by `r + V` (dead afterstates
  score 0, consistent with the terminal convention from §1).
- The tree is built **level-by-level in flat preallocated arrays inside one
  Numba kernel** — no recursion, no per-move allocation; one buffer set is
  shared across every game and every call.
- **Node cap 262,144** (`EXPECTIMAX_CAP`).  Worst case at depth 3 — the
  initial board can leave 14 empties — grows 1 → 4 → 4·28 → ·4 → ·28 → ·4 ≤
  **63,285 nodes**, so the cap leaves ~4× headroom; a node that would
  overflow degrades to a leaf instead of crashing.
- Deterministic: root options keep `legal_moves` order and the kernel uses
  strict `>`, so the first maximum wins.
- Validated against a pure-Python reference tree
  (`tools/smoke_expectimax_ref.py`, 24 boards × depths 1–2, all match).

Cost, measured: depth 2 runs ~0.85 games/s (~1.2 s per move).  The 32-game
evaluation played 112,591 moves total.  Depth is selectable
(`evaluate.py --expectimax-depth 3`) but each extra player level multiplies
the tree by ~(branching)² and is meant for spot-checks, not bulk evaluation.

## 6. The fast simulator behind all of this

Reference rules live in `tile2048/engine.py` (NumPy, seedable, used by the
UI).  Training and evaluation need ~4,000 games/s, so
`tile2048/fast.py` re-implements the rules as Numba-jitted kernels over
`int32[16]` log2-code boards:

- **Codes make everything cheap**: a merge is `+1` in code space; n-tuple
  packing is nibble ORs; scores stay in value space (`2**code`) so they match
  the engine exactly.
- **splitmix64 RNG inside the JIT**: NumPy's PCG64 cannot cross the Numba
  boundary cheaply, so games use a seedable splitmix64 stream that lives
  entirely in compiled code.  Spawn *distributions* are identical to the
  engine; *streams* differ, so validation is **rule-equivalence** based
  (same board + direction ⇒ same result board, score, legality —
  `tests/test_fast.py`), plus statistical checks of the spawn distribution.
- **Two Numba dispatch traps were found and fixed** (both would have
  corrupted games silently): (1) int64 re-dispatch on state-carrying kernels
  — fixed by pinning `(uint64,)` signatures; (2) `uint64 % int32` routing
  through int64, giving negative remainders for draws ≥ 2⁶³ (about half of
  all outputs) — fixed by explicit `uint64` divisor casts.  Both were caught
  by a replay-parity test (jitted loop vs exact Python arithmetic diverged
  at step 87 vs 133).
- **A probe-buffer aliasing bug** (greedy games silently deflated from
  ~3,154 to ~1,717 average score) was found by the train-vs-play divergence
  harness (`tools/diff_train_play.py`) and fixed by routing policy selection
  through a single shared `_select_move` kernel used by both the evaluator
  and the training data generator — the two can no longer drift apart.
  Two regression tests pin it.

Throughput, measured on this machine (Ryzen 7 7800X3D, one core): random
policy ~4,200 games/s, greedy ~1,300, n-tuple ~98, expectimax depth 2 ~0.85
(see the results table below).

## 7. Measured results

Final evaluation — `python evaluate.py`, 1,000 shared seeds
(`base = 7×10⁹`, game *g* = `base + 7919·g`), shipped model:

| agent | games | games/s | avg score | max | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|---|---|
| random | 1,000 | 4,204 | 1,084 | 3,040 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| greedy | 1,000 | 1,295 | 3,102 | 11,568 | 14.3% | 0.1% | 0.0% | 0.0% | 0.0% |
| **ntuple (shipped)** | 1,000 | 98.1 | **43,356** | 117,060 | 99.5% | 95.1% | **82.0%** | 43.7% | 0.2% |
| expectimax (depth 2) | 32 | 0.85 | 77,718 | 148,148 | 100.0% | 100.0% | 96.9% | 87.5% | 15.6% |

Success criterion: *the trained model reaches 2048 in ≥ 80% of evaluation
games without search* — **met, 82.0%**.  The stretch mode (4096/8192 via
expectimax) works as measured: 87.5% / 15.6% at depth 2.

Training cost of the shipped model: 1,000,000 games in 13,832.5 s (3.84 h,
72.3 games/s overall), on one CPU core, no GPU.  The learning curve
(probe average and per-tile reach rates, every 8,192 games) is plotted in
the README and regenerable with `python tools/plot_curves.py`.

## 8. Reproducing everything

```bash
# play with the shipped model (hints + watch AI come from it automatically)
python play.py

# retrain from scratch (the exact shipped configuration; ~3.8 h on one core)
python train.py --games 1000000 --td0-onpolicy --alpha 0.003

# re-measure the table above (1,000 shared seeds + 32-game expectimax)
python evaluate.py
```

All three are deterministic given the seed blocks: same commands ⇒ same
games ⇒ same numbers (up to floating-point non-associativity across
thread/library versions, which the evaluation round to 3 decimals absorbs).

## 9. Where to look in the code

| Concept | Where |
|---|---|
| Rules (single source of truth) | `tile2048/engine.py` — `Game`, `afterstate`, `move`, `Direction` |
| Fast simulator | `tile2048/fast.py` — codes, splitmix64, jitted move/spawn |
| Tuple geometry + D4 group | `tile2048/agents.py` — `TUPLES`, `ORIENTATIONS`, `TUPLE_SRC` |
| Packing / value / update | `tile2048/agents.py` — `_pack`, `_value`, `_touch_update` |
| Training loop + checkpoints | `tile2048/agents.py` — `_train_batch`, `save/load_checkpoint`; `train.py` driver |
| Play policy | `tile2048/agents.py` — `NTupleAgent.act`, `option_values` |
| Expectimax | `tile2048/agents.py` — `_expectimax_root_direction`, `ExpectimaxAgent` |
| Evaluation protocol | `evaluate.py` — shared seed block, paired comparison |
| Baselines | `tile2048/agents.py` — `play_games("random"/"greedy", ...)` |
| Decision trail | `DECISIONS.md` — every choice above, with the measurements behind it |

## References

1. Szubert, I., & Li, W. K. (2014). *Temporal Difference Learning of N-Tuple
   Networks for the Game of 2048.* IEEE Conference on Computational
   Intelligence and Games (CIG). — The afterstate-MDP + n-tuple-TD formulation
   this project follows.
2. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An
   Introduction* (2nd ed.). MIT Press. — TD(0), TD(λ), eligibility traces.
3. Cirulli, G. (2014). *2048* (github.com/gabrielecirulli/2048). — The
   original game; the UI palette, timings, and spawn distribution in this
   project were extracted from its `style/main.css` and source.