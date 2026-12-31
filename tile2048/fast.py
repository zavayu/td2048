"""Numba-accelerated 2048 simulator for the Phase 3 learning agents.

A fast re-implementation of the Phase 1 rules in :mod:`tile2048.engine`,
built for the training / evaluation hot loop.  ``tests/test_fast.py`` proves
the two agree: for every random board and every direction the fast simulator
and the reference engine produce the same board, the same score gained and
the same legality verdict.

Design choices
--------------
* **Board representation**: a flat ``int32[16]`` of *log2 codes* — ``0`` is
  empty, ``k`` is the tile ``2**k``.  Codes make n-tuple pattern encoding a
  trivial base-16 digit pack and merges a simple ``+1``.  Scores stay in
  *value* space (``2**code``) so they match the engine exactly.
* **RNG**: splitmix64, a seedable integer RNG that lives entirely inside
  Numba (numpy's PCG64 cannot cross the JIT boundary cheaply).  Games are
  reproducible per seed; the spawn *stream* differs from the numpy engine's
  (recorded in DECISIONS.md) because agents only ever run against this
  simulator during training / evaluation.  The spawn *distribution* is
  identical (uniform empty cell, 2 w.p. 0.9 / 4 w.p. 0.1).
* **Clamping**: codes above :data:`MAX_CODE` are clamped so the simulator can
  never overflow int32.  Real games never come close (a 2**18 tile would need
  ~260k spawned tiles), and the reference engine itself overflows int32 above
  2**30, so this divergence is unreachable in practice.

The heavy lifting — move generation, spawning, game loops — is Numba-jitted.
Python wrappers keep the module usable from plain scripts and tests.
"""

from __future__ import annotations

import numpy as np
import numba as nb

# ---------------------------------------------------------------- constants

BOARD_SIZE = 4
N_CELLS = BOARD_SIZE * BOARD_SIZE

#: Codes above this are clamped (see module docstring).
MAX_CODE = 17

#: Largest cell code the n-tuple network distinguishes (2**14 = 16384).
#: Anything bigger is encoded as this code, keeping patterns inside 4 bits.
MAX_CODE_NET = 14

# Direction codes match the engine's ``Direction`` IntEnum:
#   UP = 0, RIGHT = 1, DOWN = 2, LEFT = 3

# ------------------------------------------------------------- Numba kernels


def _splitmix64(state: nb.uint64):
    """One splitmix64 step: returns ``(output, new_state)``.

    Exposed below under a *pinned* ``(uint64,)`` signature: numba would
    otherwise re-type a Python ``int`` state (which is what it returns to
    Python) as ``int64`` on the way back in, silently switching to signed
    arithmetic and corrupting the stream.  Always call :data:`splitmix64`.
    """
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31), state


splitmix64 = nb.njit("(uint64,)", cache=True)(_splitmix64)


@nb.njit(cache=True)
def _slide_row_left(a: nb.int32, b: nb.int32, c: nb.int32, d: nb.int32):
    """Slide/merge four codes toward the left; returns ``(out[4], gained)``.

    Code-space mirror of :func:`tile2048.engine.slide_row_left`: equal
    adjacent tiles merge once (code + 1) and the score gained is the merged
    tile's value ``2**code``.
    """
    tiles = np.empty(4, dtype=np.int32)
    n = 0
    for v in (a, b, c, d):
        if v != 0:
            tiles[n] = v
            n += 1
    out = np.empty(4, dtype=np.int32)
    gained = 0
    m = 0
    i = 0
    while i < n:
        if i + 1 < n and tiles[i] == tiles[i + 1]:
            merged = tiles[i] + 1
            if merged > MAX_CODE:
                merged = MAX_CODE
            out[m] = merged
            gained += 1 << merged
            i += 2
        else:
            out[m] = tiles[i]
            i += 1
        m += 1
    while m < 4:
        out[m] = 0
        m += 1
    return out, gained


@nb.njit(cache=True)
def apply_move(board: nb.int32[:], direction: nb.int64, out: nb.int32[:]):
    """Write *board* moved in *direction* into *out*; return ``(gained, changed)``.

    ``direction`` uses the engine's Direction ints (UP=0, RIGHT=1, DOWN=2,
    LEFT=3).  ``out`` is an int32[16] buffer callers reuse to avoid
    allocation in the hot loop; it may safely alias ``board`` (the board is
    snapshotted into ``work`` before ``out`` is written, and ``changed`` is
    computed in work space).  Mirrors :func:`tile2048.engine.apply_move`:
    orient so the move becomes "slide rows left", merge, un-orient.

    Orientation maps (flat row-major indices), verified cell-for-cell against
    the engine in ``tests/test_fast.py``:

    ====================  ==============================  =====================
    direction             orient (into work)             un-orient (to out)
    ====================  ==============================  =====================
    LEFT   (3)            work[i] = board[i]             out[i] = rows[i]
    RIGHT  (1)            work[r*4+c] = board[r*4+3-c]   out[r*4+c] = rows[r*4+3-c]
    UP     (0)            work[r*4+c] = board[c*4+r]     out[r*4+c] = rows[c*4+r]
    DOWN   (2)            work[r*4+c] = board[(3-c)*4+r] out[r*4+c] = rows[c*4+3-r]
    ====================  ==============================  =====================
    """
    work = np.empty(16, dtype=np.int32)
    rows = np.empty(16, dtype=np.int32)
    if direction == 3:       # LEFT
        for i in range(16):
            work[i] = board[i]
    elif direction == 1:     # RIGHT
        for r in range(4):
            for c in range(4):
                work[r * 4 + c] = board[r * 4 + (3 - c)]
    elif direction == 0:     # UP
        for r in range(4):
            for c in range(4):
                work[r * 4 + c] = board[c * 4 + r]
    else:                    # DOWN
        for r in range(4):
            for c in range(4):
                work[r * 4 + c] = board[(3 - c) * 4 + r]

    gained = 0
    for r in range(4):
        row, g = _slide_row_left(work[r * 4], work[r * 4 + 1],
                                 work[r * 4 + 2], work[r * 4 + 3])
        for c in range(4):
            rows[r * 4 + c] = row[c]
        gained += g

    # ``changed`` is computed in *work* space, before un-orienting into
    # *out*: the orientation maps are bijections, so ``work != rows`` exactly
    # when the original board would change.  Doing it here (instead of
    # comparing out vs board afterwards) also makes the kernel safe when
    # ``out`` aliases ``board`` — the game loop reuses one buffer for both.
    changed = 0
    for i in range(16):
        if work[i] != rows[i]:
            changed = 1
    if direction == 3:
        for i in range(16):
            out[i] = rows[i]
    elif direction == 1:
        for r in range(4):
            for c in range(4):
                out[r * 4 + c] = rows[r * 4 + (3 - c)]
    elif direction == 0:
        for r in range(4):
            for c in range(4):
                out[r * 4 + c] = rows[c * 4 + r]
    else:
        for r in range(4):
            for c in range(4):
                out[r * 4 + c] = rows[c * 4 + (3 - r)]
    return gained, changed


def _spawn(board: nb.int32[:], rng_state: nb.uint64, out: nb.int32[:]):
    """Copy *board* into *out* and spawn one tile (2 w.p. 0.9, else 4).

    Returns the new rng state.  If the board is full, *out* is a plain copy
    and the state is unchanged (this cannot happen mid-game: a full board
    with no legal move is game over).  Exposed below under a pinned
    signature for the same int64-dispatch reason as :func:`splitmix64`.
    """
    for i in range(16):
        out[i] = board[i]
    empties = np.empty(16, dtype=np.int32)
    n = 0
    for i in range(16):
        if out[i] == 0:
            empties[n] = i
            n += 1
    if n == 0:
        return rng_state
    val, rng_state = splitmix64(rng_state)
    # The divisor MUST be cast to uint64: when a uint64 meets an int32,
    # Numba routes through int64, and for draws >= 2**63 (about half of
    # all splitmix64 outputs) the C-style remainder comes out negative.
    cell = empties[int(val % nb.uint64(n))]
    val2, rng_state = splitmix64(rng_state)
    code = 1 if (val2 % nb.uint64(10)) < 9 else 2   # 2 (code 1) w.p. 0.9, else 4
    out[cell] = code
    return rng_state


spawn = nb.njit("(int32[:], uint64, int32[:])", cache=True)(_spawn)


def _initial_board(rng_state: nb.uint64):
    """Two starting tiles (code 1 or 2), like the engine's ``Game.reset``."""
    b0 = np.zeros(16, dtype=np.int32)
    b1 = np.empty(16, dtype=np.int32)
    rng_state = spawn(b0, rng_state, b1)
    b2 = np.empty(16, dtype=np.int32)
    rng_state = spawn(b1, rng_state, b2)
    return b2, rng_state


initial_board = nb.njit("(uint64,)", cache=True)(_initial_board)


@nb.njit(cache=True)
def legal_moves(board: nb.int32[:], buf: nb.int32[:]):
    """Fill *buf* with legal direction codes (0..3); return how many."""
    tmp = np.empty(16, dtype=np.int32)
    n = 0
    for d in range(4):
        _, changed = apply_move(board, d, tmp)
        if changed != 0:
            buf[n] = d
            n += 1
    return n


@nb.njit(cache=True)
def max_code(board: nb.int32[:]) -> nb.int32:
    """Largest tile code on *board* (0 on an empty board)."""
    m = 0
    for i in range(16):
        if board[i] > m:
            m = board[i]
    return m


@nb.njit(cache=True)
def play_random_game(rng_state: nb.uint64):
    """One uniformly-random-policy game; returns ``(score, steps, max_code)``."""
    board, rng_state = initial_board(rng_state)
    tmp = np.empty(16, dtype=np.int32)
    legal = np.empty(4, dtype=np.int32)
    score = 0
    steps = 0
    while True:
        n = legal_moves(board, legal)
        if n == 0:
            break
        val, rng_state = splitmix64(rng_state)
        d = legal[int(val % nb.uint64(n))]   # uint64 cast: see spawn()
        gained, _ = apply_move(board, d, tmp)
        # spawn(tmp, ..., tmp) is safe: its copy loop is a no-op on the same
        # buffer, and apply_move snapshots `board` into `work` before writing.
        rng_state = spawn(tmp, rng_state, tmp)
        board = tmp
        score += gained
        steps += 1
    return score, steps, max_code(board)


# --------------------------------------------------------- Python wrappers

def seed_state(seed: int) -> np.uint64:
    """Turn an arbitrary int seed into a splitmix64 uint64 state."""
    return np.uint64(seed & 0xFFFFFFFFFFFFFFFF)


def values_to_codes(board: np.ndarray) -> np.ndarray:
    """Reference-engine board (values) -> fast-simulator board (log2 codes)."""
    board = np.asarray(board)
    out = np.zeros(board.shape, dtype=np.int32)
    nz = board != 0
    out[nz] = np.frexp(board[nz].astype(np.float64))[1] - 1
    return out.astype(np.int32).reshape(-1)


def codes_to_values(board: np.ndarray) -> np.ndarray:
    """Fast-simulator board (codes) -> reference-engine board (values)."""
    board = np.asarray(board)
    out = np.zeros(board.shape, dtype=np.int64)
    nz = board != 0
    out[nz] = (1 << board[nz].astype(np.int64))
    return out


def random_game(seed: int):
    """One random-policy game from *seed*; returns ``(score, steps, max_tile)``."""
    score, steps, mc = play_random_game(seed_state(seed))
    return score, steps, 1 << int(mc)
