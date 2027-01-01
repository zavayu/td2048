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

## Training run 2 (Phase 4) — α pivot after measured degradation

- The first 500k run (α=0.01, TD(λ) on-policy) **peaked at p2048 0.686**
  (batch 13, 136k games) and then degraded monotonically-with-noise to
  ~0.46 by batch 28 — the classic on-policy overshoot signature (bootstrap
  target chases its own updates; probe swing ±0.03 rules out noise).
- Stopped it at batch 31 (283,952 games; atomic checkpoint kept all of it)
  and **resumed with `--alpha 0.003` and a 1,000,000-game budget** —
  `train.py` re-reads α from argv every batch, so only the *remaining*
  ~716k games train at the gentler rate, on the same uninterrupted seed
  stream (stage-2 seed block, batch index continues).
- Consequence for the artifact: the committed model is the product of two
  α values; the curve CSV shows both regimes.  Only the second α produced
  numbers anywhere near the 80% target, and the final weights are the
  product of the last regime — reported as measured, no cherry-picking.

## Watch AI, hints, docs (Phase 4)

- **Duck-typed agent attachment**: `GameUI(agent=...)` only calls `act` /
  `option_values`; `ui.py` never imports `agents.py`, so the UI keeps working
  (and its tests stay fast) without numba installed. `play.py --model` does
  the import and degrades gracefully: a missing or corrupt checkpoint prints
  a notice and plays without AI rather than crashing.
- **Watch animation deviation**: moves made by Watch AI go through a new
  `_apply_move` (the ungated core of `try_move`) instead of waiting for the
  animation to finish. The original animation-gated design would cap watch
  speed at ~3.3 moves/s (animation is 300 ms), making the speed knob
  (1..60 moves/s) a lie. `_apply_move` restarts the animation from the
  *current* board when a move lands mid-animation, so rendering stays
  consistent (interrupted slides snap to their target, pop/appear replay on
  the new spawn); the human path keeps its animation gate unchanged.
- **Hint lifecycle**: hints are cleared whenever the position they were
  computed for is stale — next move, undo, or new game. The hint line shows
  every legal move with its value, best option in bold + a star (the UI
  re-derives `argmax` from the agent's own values, ties to first).
- **UI keys** (with an agent attached): T toggles Watch AI, Space/P pause,
  `.` steps one move, -/= change speed (clamped 1..60), H hint. All are
  no-ops without an agent. Watch stops itself on game over. With no agent
  the button row stays Undo / New Game (two buttons); with one it becomes
  Undo / Hint / New Game, still spanning the board width exactly.
- **Learning-curve plots without matplotlib**: `tools/plot_curves.py` reads
  the training CSV and writes a hand-rolled SVG (`docs/learning_curves.svg`)
  — scores on a log-x axis and per-tile reach rates with the 80% target
  drawn as a dashed line. Keeps the pinned dependency list at five packages.

## Training run 3 — stage 2 switches to TD(0) on-policy

Runs 1 and 2 both trained stage 2 with TD(λ) + replacing traces, and both
*degraded* after an initial climb: α=0.01 peaked at p2048 0.686 (136k
games) and slid to ~0.46; α=0.003 held ~0.45–0.51 through batch 48, then
slid to 0.28–0.33 (final 1M-game model: eval avg 15,532, p2048 0.334;
the train avg itself fell 22k → 14.8k — genuine on-policy self-degradation,
not probe noise).  A kernel audit found the trace machinery correct, and
the tables are *exact* (19 four-cell tuples × 16^4 = 65,536 slots — every
pattern owns its slot, so the hash-collision hypothesis is dead).  That
left the learning regime itself: TD(λ) slid at *both* step sizes, while
the n-tuple 2048 literature converges with plain TD(0) on afterstates —
the CPU-only reference Aaronc123814/2048 (same family) reports no traces
and 85.0% p2048 at 50k episodes, 98.5% at 700k.  We had never measured
TD(0) on-policy.

Decision — config only; kernel, seeds, and eval blocks untouched:

- New `train.py --td0-onpolicy`: stage 2 becomes TD(0) (mode 0) on the
  same on-policy data (policy 2).  The kernel already treated mode and
  policy as independent axes, and the existing test
  `test_train_batch_policy2_matches_play_batch` already pins the mode-0 +
  policy-2 path.  The driver gained a flushed config banner, an accurate
  `stage2_mode`/`traces_used` in `train_log.json`, mutual exclusion with
  `--no-traces`, and a resume guard (a traceless TD(0) checkpoint resumed
  into TD(λ) now restarts traces from empty instead of passing `None`
  into the kernel).  Full suite: 111 passed.
- Fresh 1,000,000-game run from zero weights: stage 1 = 30k TD(0) random
  (unchanged), stage 2 = TD(0) on-policy at α=0.003 (the reference's
  per-weight rate), stage-2 seed block 9e8 restarts at batch 0.
  Runs 1–2 evidence archived first (`results/curves/train_curve_runs1-2.csv`,
  `results/train_log_run2.json`) because a fresh run truncates the curve.
- Measured side effect of dropping traces: stage 2 runs ~2.2× faster
  (245 games/s vs ~110) — trace decay/eligibility over 19×65,536 float32
  cells was dominating memory bandwidth.  1M games ≈ 70–80 min wall.
- Smoke run before launch (24,576 games, α=0.003, model to a scratch
  path): stage-2 TD(0) climbed train avg 7,912 → 11,626 and eval p2048
  0.02 → 0.06 in two batches, no degradation; log recorded
  `stage2_mode: 0`, `traces_used: false`.
- Monitoring plan: the 512-game probe runs every 8,192 games.  If p2048
  is still < ~0.25 by ~200k games, kill and restart at α=0.01 (run 1
  proved that rate climbs fast on this architecture — the slide was
  trace-specific, not rate-specific).  Otherwise run to 1M for margin
  and a no-degradation check before the final 1,000-seed evaluation.
- Decision point, measured: at 202,032 stage-2 games (batch 21) the probe
  read avg 25,418, p2048 0.508, p4096 0.041 — far above the 0.25 restart
  threshold, and the train avg still climbs (23.5k → 25.2k across the
  last 8 batches; no TD(λ)-style slide anywhere in the curve).  Run
  continues to 1M.
- Throughput note: games/s fell from 245 (smoke) to ~93 by 200k games as
  the policy strengthened and games got longer, so the remaining ~768k
  games project ~2–2.5h wall rather than the launch-time estimate.
- Outcome (measured): 1,000,000 games in 13,832.5s wall (3.84h, 72.3
  games/s overall).  Final 512-game probe: avg 44,645, max 129,684, p512
  0.994, p1024 0.967, p2048 0.848, p4096 0.449, p8192 0.006 — p2048
  cleared the 0.25 restart threshold by batch 21 and never degraded
  afterwards.  Final 1,000-seed evaluation: ntuple p2048 0.820 (criterion
  ≥0.80 met with no search), p4096 0.437, p8192 0.002, avg 43,356;
  depth-2 expectimax (32 games, 112,591 moves) p2048 0.969, p4096 0.875,
  p8192 0.156, avg 77,718.
- Eval bug found and fixed on the way: `evaluate.py` passed the expectimax
  kernel's log2 *codes* into the tile-value reach check, so every expectimax
  reach rate read 0.0% while avg score looked healthy (a max tile of 148,148
  with zero 512/2048 tiles is not plausible — the tell).  Fixed with the
  same `1 << code` mapping `play_games` uses internally.

## UI polish (post-Phase 4) — player-perspective fixes

- **Click handler bug**: `_handle_click` iterated `self._main_buttons(layout)`
  — a method that never existed (buttons live on the `Layout` object as
  `layout.buttons`) — so every main-row button click raised `AttributeError`
  at runtime; the test suite missed it because no test clicked a button.
  Fixed to iterate `layout.buttons` directly; three regression tests now
  click Undo / New Game / Hint through the real handler, plus one asserting
  an overlay button still wins the click test when it sits on the board.
- **Help strip overflow**: the bottom key-list strip was one centred line
  inside the board's width, so the long agent variant
  ("Arrows / WASD move · U undo · H hint · N new · T watch AI · Esc quit")
  ran off the window at the default 640×760.  The strip now spans the full
  window width and holds *two* lines (budget divisor 6.8 → 7.4 so `total_h`
  still fits at every size); text wraps greedily on ` · ` units — a "key
  action" pair is never split across lines — and the font shrinks (floor
  10 px) until both width and height fit.  The hint line likewise shrinks
  toward the same floor instead of assuming a fixed size.  Verified with
  rendered frames at 640×760, 480×600, 320×400, 420×520 and 1200×300, and
  pinned by tests on every help-text variant.
- **Hint marker glyph**: the best-move marker was `★` (U+2605), which the
  pygame fallback font on this machine renders as a placeholder box (checked
  bitmap-for-bit against an unassigned code point).  `●` (U+25CF) renders in
  every font the chain can resolve to and is kept in the same SUPER colour,
  so the visual emphasis is unchanged.
- **Test ergonomics**: headless UI tests must call `pygame.font.init()`
  themselves (`ensure_fonts` helper — normally `_setup()`'s `set_mode` does
  it, and tests skip that); button hit-testing goes through a
  `button_center()` helper because `_Button.rect` is a plain tuple, not a
  `pygame.Rect`.  Suite: 118 passing.
