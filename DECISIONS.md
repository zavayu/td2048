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
  is validated against the reference engine (same seed ⇒ same games) so the
  engine remains the single source of truth for correctness.
- **Project layout**: package `tile2048/` (engine, ui, agents, train, evaluate),
  root entry scripts `play.py` / `train.py` / `evaluate.py` (the "one command
  each to play, train, evaluate" requirement), `tests/`, `results/`
  (generated artifacts, git-ignored), `models/` (final trained weights
  committed so the AI is playable without retraining).
