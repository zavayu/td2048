# Design decisions log

Running log of decisions made while building this project, per the task's
"make reasonable decisions and record them" requirement.

## Environment (Phase 0)

- **OS/hardware**: Windows 11 Home, AMD Ryzen 7 7800X3D (8C/16T), 32 GB RAM,
  ~833 GB free disk. No GPU is used: all compute is CPU-only via NumPy/Numba,
  as the task requires ("must run on a normal desktop/laptop without a GPU").
- **Python**: 3.14.0 is the only interpreter installed (`py -0p` shows nothing
  else), so it is used inside a virtualenv at `.venv` rather than installing a
  second Python. The spec asked for "Python 3.11+"; 3.14 satisfies that.

## Dependencies

- **pygame → pygame-ce 2.5.9**: official pygame 2.6.1 ships no cp314 wheel and
  its sdist fails to build on Python 3.14 (distutils was removed from the
  stdlib). pygame-ce is an actively maintained, API-compatible fork that
  imports as `pygame` and publishes cp314 wheels. No other pygame option
  exists for this interpreter.
- **numpy 2.5.5**: numba 0.68.1 requires `numpy<2.6`, so numpy is pinned just
  below that cap (2.6.0 is the newest release but incompatible with numba).
- **numba 0.68.1**: has cp314 win_amd64 wheels; used for the RL hot loops
  (Phase 3) after benchmarking.
- **pytest 9.2.0**: test runner.
- Exact versions pinned in `requirements.txt`; JIT smoke-tested on this machine
  (`tools/smoke_test.py`).

## Architecture

- **One engine, many consumers** (`tile2048/engine.py`): pure NumPy game logic
  with no UI imports. The pygame UI (Phase 2) and the agents (Phase 3) both go
  through this module, so game logic is never duplicated.
- **Afterstates exposed**: `Game.afterstate(direction)` returns board+score
  after a move but *before* the random spawn — exactly what TD learning and
  expectimax need.
- **Seedable RNG**: `Game(seed=...)` uses `numpy.random.Generator`; same seed +
  same move sequence ⇒ byte-identical game, spawns included. Undo snapshots
  capture the RNG state as well, so undo stays replayable.
- **Move semantics**: merges resolve from the side the tiles move toward and
  each tile merges at most once per move (`[2,2,2,2]→[4,4,0,0]`,
  `[2,2,2,0]→[4,2,0,0]` moving left). Score += sum of merged tile values.
  A spawn happens only when the move actually changed the board.
- **One merge primitive for all directions**: `apply_move` orients the board
  (transpose / column- or row-reverse) so every direction becomes "slide rows
  left", then un-orients. `Direction` is an `IntEnum` (UP=0 … LEFT=3) so agents
  can index arrays with moves directly. `Game.move` *replaces* `game.board`
  with a fresh array instead of mutating it, and returns the pre-spawn board
  in `MoveResult` so the UI can animate slides/merges before the spawn appears.
- **Phase 3 fast path**: training adds a Numba-jitted simulator for speed; it
  is validated against the reference engine for *rule equivalence* (same board
  + direction ⇒ same result board, score, and legality) rather than identical
  RNG streams — see the Phase 3 section for why. The engine remains the single
  source of truth for correctness.
- **Project layout**: package `tile2048/` (engine, ui, agents, train, evaluate),
  root entry scripts `play.py` / `train.py` / `evaluate.py` (the "one command
  each to play, train, evaluate" requirement), `tests/`, `results/`
  (generated artifacts, git-ignored), `models/` (final trained weights
  committed so the AI is playable without retraining).

## UI (Phase 2)

- **Animations come from the engine, not re-derived rules**: `slide_row_with_map`
  was added to the engine (same merge semantics as `slide_row_left`, plus a
  `dest` map telling where each tile went). The UI plans slides/merges with it
  using the engine's own orientation code, so the animation can never disagree
  with the rules. `Game.move`'s replace-never-mutate board contract lets the UI
  hold the pre-move board for slide sources while the game state advances.
- **Original timings** (from upstream `style/main.css`, extracted in Phase 1
  research): slide 100 ms, merged-tile pop 200 ms and new-tile appear 200 ms
  (scale 0→1.2→1 and 0→1 with fade), score "+N" floats for 600 ms. Input is
  locked while an animation runs (`anim_done()`), matching the original's feel.
- **Original palette** (exact values from the same CSS): page `#faf8ef`, text
  `#776e65`, bright text `#f9f6f2`, board/score boxes `#bbada0`, empty cells
  `rgba(238,228,218,.35)` composited over the board, tiles `#eee4da … #edc22e`
  with super tiles `#3c3a32`, buttons `#8f7a66`, win overlay tint
  `rgba(237,194,46,.5)`.
- **Resizable window**: layout is recomputed from the surface size every frame
  (`GameUI._layout`), driven by `pygame.VIDEORESIZE` + `set_mode(..., RESIZABLE)`
  (pygame-ce 2.5.9 has no `pygame.event.VideoResize` class; the raw event type
  `pygame.VIDEORESIZE` = 32769 is used). The board is the fundamental unit:
  cell size solves `4.7·cell ≤ width` and `6.8·cell ≤ height` so every element
  (header, boxes, buttons, help line) scales proportionally at any window shape.
- **Best score** persists to `tile2048_best.json` (git-ignored) after every
  move that beats it; a missing/corrupt file degrades to 0, a failed write is
  not fatal.
- **Undo** pops engine snapshots (board, score, win flag, RNG state) taken
  *before* each legal move, so replaying the same moves after an undo yields
  the identical game — covered by a dedicated test.
- **Keys**: arrows + WASD to move, U/Backspace undo, N new game, Esc quit;
  mouse buttons for Undo / New Game / "Keep going" on the overlays.
- **Headless testing**: unit tests use `SDL_VIDEODRIVER=dummy` and a fake
  animation clock (instant, deterministic); `tools/ui_smoke.py` additionally
  exercises real rendering — every animation phase, both resize directions,
  and the win/game-over overlays.
- **Phase 4 hooks kept open**: `GameUI` delegates all rules to the engine and
  keeps move application in one method (`try_move`), so Watch-AI auto-play and
  hint overlays can drive the same path later.

## Learning agents (Phase 3)

- **Fast simulator representation** (`tile2048/fast.py`): boards are flat
  `int32[16]` arrays of *log2 codes* (0 = empty, k = tile 2^k). Codes make
  n-tuple pattern encoding a base-16 digit pack and merges a `+1`; scores stay
  in value space (`2**code`) so they match the engine exactly. Codes above
  `MAX_CODE = 17` are clamped — unreachable in real games (a 2^17 tile needs
  ~65k spawned tiles) and it keeps int32 arithmetic safe.
- **Splitmix64 RNG inside Numba**: numpy's PCG64 cannot cross the JIT
  boundary cheaply, so games use a seedable splitmix64 stream that lives
  entirely in compiled code. Spawn *distributions* are identical to the engine
  (uniform empty cell, 2 w.p. 0.9 / 4 w.p. 0.1) but *streams* differ, so
  validation is rule-equivalence based (`tests/test_fast.py`), plus statistical
  checks of the spawn distribution.
- **Two Numba dispatch traps found and fixed** (both would have corrupted
  games silently):
  1. *int64 re-dispatch*: a pinned `(uint64,)` signature on every
     state-carrying kernel (`splitmix64`, `spawn`, `initial_board`) — without
     it, numba retypes the Python `int` it returns as `int64` on the way back
     in, switching to signed arithmetic mid-stream.
  2. *uint64 % int32*: numba follows numpy promotion and routes through
     int64, so draws ≥ 2^63 (about half of all splitmix64 outputs) yield
     negative C-style remainders. Every modulus now casts the divisor to
     `uint64` explicitly. Caught by a replay-parity test (jitted loop vs
     exact Python arithmetic diverged at 87 vs 133 steps).
- **Aliasing-safe `apply_move`**: `changed` is computed in *work* space
  (before un-orienting into `out`), so `out` may alias `board` — the game
  loops reuse one buffer for both.
- **Probe-buffer aliasing bug (found by the train-vs-play diff harness)**:
  `_play_batch`'s greedy path reused its board buffer `tmp` as `_pick_move`'s
  probe scratch — and since `board = tmp` from move 2 on, probe #1 overwrote
  the very board probes #2..n read, silently deflating every greedy game
  (avg ~1717 instead of the correct ~3154 on the same 512 seeds).  Fixed with
  a dedicated `scratch` buffer; policy selection now lives in a single shared
  kernel (`_select_move`) used by both the evaluator and the training data
  generator, so the two can never drift apart again.  Pinned by
  `tools/diff_train_play.py` and two regression tests (greedy-vs-reference
  and train-vs-play at α=0).
- **n-tuple network**: 19 tuples (4 rows, 4 cols, 9 2×2 blocks, 2 diagonals),
  each a `65536`-entry float32 table indexed by the tuple's four cell codes
  packed base-16 (codes clamped to ≤ 14 for the network). D4 symmetry via
  8-way augmentation: the shared table is evaluated and updated on all 8
  orientations of every board, which makes V exactly D4-invariant.
- **TD learning on afterstates**: V is defined on afterstates (board right
  after a move, before spawn). The policy is greedy on afterstates
  (`argmax V`); the TD(0) correction for afterstate A_k is applied one step
  later, when A_{k+1} is reached: `delta = r_{k+1} + γ·V(A_{k+1}) − V(A_k)`
  (r = score gained by the move into A_{k+1}). TD(λ) ("temporal coherence")
  adds eligibility traces on top of the same schedule. No hand-coded strategy
  anywhere in the value function — the only hand-coded policy is the
  explicitly-labelled *baseline* greedy heuristic.
- **Throughput**: ~4,500 random-policy games/sec through the Python boundary;
  training/evaluation batch games inside jitted chunk kernels to amortize it.
- **Expectimax on the learned V**: level-by-level tree in flat arrays (no
  recursion); MAX nodes on player boards, CHANCE nodes on afterstates,
  leaves at `2·depth−1` scored by `r + V` (V = 0 on dead boards). Node cap
  262,144 (worst-case depth-3 tree is ~63k, so ~4× headroom; an overflowing
  node degrades to a leaf instead of crashing). Deterministic: root options
  keep `legal_moves` order and the kernel uses strict `>`, so the first max
  wins. The whole root choice (build + back-prop + argmax) runs in one njit
  helper over scratch buffers that are fully overwritten per call — one
  buffer set, shared across games. Validated against a pure-Python
  reference tree (`tools/smoke_expectimax_ref.py`, 24 boards × depths 1–2,
  all match).
- **Checkpointing**: `save_checkpoint`/`load_checkpoint` (npz). `None`
  traces/stamps are *omitted*, not saved as `None` — a `None` array in npz
  becomes an object array that cannot load with `allow_pickle=False` (this
  bit once; the fix is the `{} if None else {...}` idiom in the savez call).
  `train.py` writes checkpoints atomically (tmp + `os.replace`) after every
  batch, so a crash loses at most one batch and `--resume` regenerates the
  exact same seed stream (`derive_seeds` is a pure function of
  `(base, game_index)`).
- **Seed hygiene**: three disjoint fixed blocks — training stage 1
  (100,000,000), stage 2 (900,000,000), eval probes/final eval
  (5,000,000,000 probes / 7,000,000,000 final). Training never sees eval
  games; every reported number is reproducible from `(seed_base, n)`.
- **Training stages** (`train.py`): TD(0) on uniform-random behaviour data
  first (broad afterstate coverage while V is poor), then TD(λ) with
  replacing traces on **on-policy** data — the learned n-tuple policy itself
  plays the training games (the same `_select_move` kernel the evaluator
  uses, pinned by a regression test), with the target bootstrapping from V
  in both stages, so no hand-coded strategy ever enters the value function.
  The earlier greedy-behaviour variant was *measured* to degrade the
  stage-1 policy: a 200k-game run's eval average fell 12,541 → ~4,504
  monotonically through stage 2, because off-policy TD(λ) on narrow greedy
  data pulls V toward greedy's own value distribution.  γ=1 (afterstate MDP
  is undiscounted), λ=0.8, α tuned empirically. Learning curve = one probe
  (512 fixed eval games, learned policy) per batch, appended to
  `results/curves/train_curve.csv`.
- **Evaluation** (`evaluate.py`): all fast agents share one 1000-game seed
  block (paired comparison); expectimax gets a smaller, *stated* game count
  (it is ~2 orders of magnitude slower per move) and the table also reports
  board states visited. Only measured numbers are written anywhere.
