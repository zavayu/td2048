"""Phase 3 learning agents for 2048.

Four agents live here, all built on the validated fast simulator
(:mod:`tile2048.fast`) so training and evaluation share one rule engine:

* :class:`RandomAgent`   — uniform random legal moves (baseline).
* :class:`GreedyAgent`   — hand-coded heuristic baseline (explicitly *not*
  part of the learned value function; see DECISIONS.md).
* :class:`NTupleAgent`   — n-tuple network trained with TD(0), then
  TD(λ) ("temporal coherence"), on afterstates.  D4 board symmetry is
  exploited by *data augmentation*: one shared weight table is evaluated
  and updated on all 8 orientations of every board, which makes V exactly
  D4-invariant with zero extra parameters.
* :class:`ExpectimaxAgent` — depth-limited expectimax that uses a trained
  :class:`NTupleAgent`'s value function as its leaf evaluation (separate
  mode, per the task spec).

The hot loop (game loop + TD updates) is one Numba kernel that runs whole
batches of games in compiled code; Python only crosses the boundary once
per batch to collect statistics and checkpoint.

Value function
--------------
V is defined on **afterstates** (a board right after the player's move,
before the random spawn).  For a board *b*:

    V(b) = mean over 19 tuples x 8 orientations of  W[t, index(b, t, o)]

where ``index(b, t, o)`` packs the four cell codes of tuple *t* in
orientation *o* base-16 (codes clamped to ``MAX_CODE_NET``).  Because the
tuple family (4 rows + 4 cols + 9 2x2 blocks + 2 main diagonals = 19) is
closed under the dihedral group D4, evaluating the same shared table on
all 8 orientations makes V exactly invariant under board rotation/reflection.

TD learning
-----------
The MDP is the **afterstate** MDP: a state is an afterstate *A* (the board
right after a player move, before the spawn), and one step is

    A --spawn--> P'  --player move d'-->  A'      reward r' = merge score of d'

where the spawn picks a uniformly random empty cell (2 w.p. 0.9, else 4)
and *d'* is chosen by the behaviour policy (uniform-random in stage 1; the
learned n-tuple policy itself in stage 2, which makes that stage
on-policy).  So ``V(A) = E[r' + gamma * V(A')]`` and a game ends when the
post-spawn board *P'* has no legal moves — then the true ``V(A)`` is 0.

* **TD(0)**: sample the spawn and the next move, then
  ``delta = r' + gamma * V(A') - V(A)`` (target 0 at game end); every one
  of the 152 (tuple, orientation) entries of *A* gets ``W += alpha * delta``.
  Since V is the *mean* of those entries, the network's prediction shifts by
  exactly ``alpha * delta``.  Because the TD target bootstraps from *V
  itself*, the same weights serve as both behaviour policy (moves) and
  value target (Sutton & Barto ch. 5).  Stage 2 generates its data from
  the learned policy itself (on-policy), which is what makes the schedule
  genuinely self-improving; the earlier greedy-data variant was measured
  to *degrade* the stage-1 policy (off-policy TD(λ) on narrow greedy data
  pulls V toward greedy's value — see DECISIONS.md).
* **TD(λ) / temporal coherence**: the same schedule plus online eligibility
  traces (Sutton & Barto's online TD(λ), replacing traces): each touched
  entry keeps a trace that decays by ``lam * gamma`` per elapsed step
  (exact per-step decay via a precomputed power table + per-entry
  last-touch timestamps, so untouched entries never need to be visited),
  and the weight update is ``W += alpha * delta * trace``.  Traces are
  *not* reset between games — the age-based decay makes stale traces
  vanish within a few dozen steps, and a single global monotonic step
  counter keeps ages correct across game boundaries.

No hand-coded strategy is used anywhere in the value function: weights
start at zero and every number in them comes from TD updates.  The only
hand-coded policy is :class:`GreedyAgent`, which is labelled as a baseline.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import numba as nb

from tile2048 import fast
from tile2048.engine import Direction

# ---------------------------------------------------------------- constants

#: Number of n-tuples: 4 rows + 4 cols + 9 2x2 blocks + 2 main diagonals.
N_TUPLES = 19

#: Tuple table size: 4 codes x 4 bits each = 16 bits.
TABLE_SIZE = 1 << 16

#: Board symmetry group: the 8 orientations of D4.
N_ORIENT = 8

#: Direction codes (engine's ``Direction`` ints): UP=0, RIGHT=1, DOWN=2, LEFT=3.

# ------------------------------------------------------------- tuple geometry


def _build_tuples():
    """All 19 n-tuples as flat (row-major) index quads.

    Order is fixed for reproducibility of saved models: rows, cols, then
    2x2 blocks (top-left corners row-major), then the two main diagonals.
    """
    ts = []
    for r in range(4):                      # 4 rows
        ts.append((4 * r, 4 * r + 1, 4 * r + 2, 4 * r + 3))
    for c in range(4):                      # 4 cols
        ts.append((c, 4 + c, 8 + c, 12 + c))
    for r in range(3):                      # 9 2x2 blocks
        for c in range(3):
            ts.append((4 * r + c, 4 * (r + 1) + c, 4 * (r + 1) + c + 1,
                       4 * r + c + 1))
    ts.append((0, 5, 10, 15))               # main diagonal
    ts.append((3, 6, 9, 12))                # anti-diagonal
    assert len(ts) == N_TUPLES
    return ts


def _build_orientations():
    """The 8 D4 orientations as index maps ``perm`` with ``oriented[i] = b[perm[i]]``.

    Built by composing two generators (rot90 clockwise, mirror) expressed
    as index maps; ``tests/test_agents.py`` verifies the family is closed
    under composition (a group of order 8) and that the tuple family is
    closed under it — rows map to cols, 2x2 blocks to 2x2 blocks,
    diagonals to diagonals.  That closure is exactly what makes the
    shared-table augmentation give an *exact* D4-invariant V.
    """
    def compose(p, q):                      # (p after q)[i] = p[q[i]]
        return np.array([p[q[i]] for i in range(16)], dtype=np.int32)

    ident = np.arange(16, dtype=np.int32)
    # rot90 clockwise: new cell (r, c) takes old cell (3-c, r)
    rot = np.array([(3 - (i % 4)) * 4 + (i // 4) for i in range(16)],
                   dtype=np.int32)
    # mirror: flip columns, new cell (r, c) takes old cell (r, 3-c)
    mir = np.array([i // 4 * 4 + (3 - i % 4) for i in range(16)],
                   dtype=np.int32)

    orients = [ident, rot, compose(rot, rot), compose(rot, compose(rot, rot))]
    orients.extend([compose(mir, o) for o in orients])
    return np.array(orients, dtype=np.int32)          # int32[8, 16]


ORIENTATIONS = _build_orientations()                  # int32[8, 16]
TUPLES = _build_tuples()                              # 19 index quads

#: ``TUPLE_SRC[o, t, k]`` = flat board index read by tuple *t* in
#: orientation *o*, slot *k*.
TUPLE_SRC = np.empty((N_ORIENT, N_TUPLES, 4), dtype=np.int32)
for _o in range(N_ORIENT):
    for _t in range(N_TUPLES):
        cells = TUPLES[_t]
        TUPLE_SRC[_o, _t] = [ORIENTATIONS[_o][cells[0]],
                             ORIENTATIONS[_o][cells[1]],
                             ORIENTATIONS[_o][cells[2]],
                             ORIENTATIONS[_o][cells[3]]]


def _build_decay_table(lam_gamma: float, max_age: int = 4096) -> np.ndarray:
    """``DECAY[k] = (lam*gamma)**k`` for k = 0..max_age (TD(λ) trace decay).

    A table lookup replaces an ``exp`` in the hot loop; ages above *max_age*
    clamp to ``DECAY[max_age]`` (for lam*gamma = 0.8 that is ~1e-410, utterly
    negligible).
    """
    k = np.arange(max_age + 1, dtype=np.int64)
    return np.power(np.float64(lam_gamma), k).astype(np.float32)


# ------------------------------------------------------------- Numba kernels

@nb.njit(cache=True)
def _pack(board: nb.int32[:], src: nb.int32):
    """Pack four cell codes (clamped to 14) base-16 -> a 0..65535 index."""
    idx = 0
    for k in range(4):
        c = board[src[k]]
        if c > 14:
            c = 14
        idx |= c << (4 * k)
    return idx


@nb.njit(cache=True)
def _value(board: nb.int32[:], weights: nb.float32[:, :], src: nb.int32[:, :, :]):
    """V(b): mean of W[t, index] over all 19 tuples x 8 orientations (152 reads)."""
    total = np.float64(0.0)
    for o in range(8):
        for t in range(19):
            idx = _pack(board, src[o, t])
            total += weights[t, idx]
    return np.float32(total / 152.0)


@nb.njit(cache=True)
def _touch_update(weights: nb.float32[:, :], traces: nb.float32[:, :],
                  stamps: nb.int64[:, :], decay: nb.float32[:],
                  board: nb.int32[:], src: nb.int32[:, :, :],
                  delta: np.float64, alpha: np.float64,
                  step: nb.int64, mode: np.int64):
    """One TD update on afterstate *board* (all 152 (tuple, orientation) slots).

    * mode 0 (TD(0)):  ``W += alpha * delta`` on every slot.
    * mode 1 (TD(λ)):  online replacing traces — touch each slot (decay by
      ``(lam*gamma)**age`` using the power table and the slot's last-touch
      timestamp, then ``+1``), then ``W += alpha * delta * trace``.
    """
    for o in range(8):
        for t in range(19):
            idx = _pack(board, src[o, t])
            if mode == 1:
                age = step - stamps[t, idx]
                if age < 0:
                    age = 0
                last = decay.shape[0] - 1          # clamp age to table size
                f = decay[age] if age <= last else decay[last]
                traces[t, idx] = traces[t, idx] * f + np.float32(1.0)
                stamps[t, idx] = step
                add = np.float32(alpha * delta) * traces[t, idx]
            else:
                add = np.float32(alpha * delta)
            weights[t, idx] += add


@nb.njit(cache=True)
def _pick_move(policy: np.int64, board: nb.int32[:], legal: nb.int32[:],
               n: np.int64, rng: nb.uint64, scratch: nb.int32[:]):
    """Choose a direction under *policy*; returns ``(direction, rng)``.

    * policy 0 — uniform random legal move.
    * policy 1 — greedy: maximise the merge score, tie-break on the number
      of empty cells after the move, then on direction order (UP, RIGHT,
      DOWN, LEFT).  Mirrors :class:`GreedyAgent` and eval policy 1.

    *scratch* (int32[16]) is a reusable buffer for the greedy probes.
    """
    if policy == 0:
        val, rng = fast.splitmix64(rng)
        return legal[int(val % np.uint64(n))], rng
    best_g = np.int64(-1)
    best_e = np.int64(-1)
    d = np.int64(-1)
    for m in range(n):
        dd = np.int64(legal[m])
        gg, _ = fast.apply_move(board, dd, scratch)
        e = 0
        for i in range(16):
            if scratch[i] == 0:
                e += 1
        if gg > best_g or (gg == best_g and e > best_e):
            best_g = gg
            best_e = e
            d = dd
    return d, rng


@nb.njit(cache=True)
def _select_move(policy: np.int64, weights: nb.float32[:, :],
                 src: nb.int32[:, :, :], board: nb.int32[:],
                 legal: nb.int32[:], n: np.int64, rng: np.uint64,
                 scratch: nb.int32[:], after: nb.int32[:, :],
                 vals: nb.float32[:], tie: nb.int32[:]):
    """Pick a direction on *board* — the single source of truth for what each
    policy does, shared by data generation (:func:`_train_batch`) and
    evaluation (:func:`_play_batch`) so the two can never drift apart.

    * policy 0 — uniform random legal move (one splitmix64 draw).
    * policy 1 — greedy (see :func:`_pick_move`).
    * policy 2 — n-tuple: ``argmax_d [r_d + V(A_d)]`` over legal moves, where
      *A_d* is the afterstate of move *d*.  V is trained on afterstates with
      ``V(A) = E[r' + gamma V(A')]``, so ``r_d + V(A_d)`` is exactly the MDP
      Q-value of move *d* — no spawn expectation needed.  Exact ties are
      broken at random (one splitmix64 draw) from the game's own RNG stream,
      so policy-2 games are reproducible and *identical* in both kernels.

    *scratch* (int32[16]) is the greedy probe buffer; *after* / *vals* /
    *tie* (int32[4,16], float32[4], int32[4]) are the policy-2 probe buffers.
    All are reusable and **must not alias *board*** — the buffer-aliasing bug
    this project hit had probes overwriting the very board they were reading
    (see DECISIONS.md).
    """
    if policy == 2:
        for m in range(n):
            dd = np.int64(legal[m])
            gg, _ = fast.apply_move(board, dd, after[m])
            vals[m] = np.float32(gg) + _value(after[m], weights, src)
        mx = vals[0]
        for m in range(1, n):
            if vals[m] > mx:
                mx = vals[m]
        nt = 0
        for m in range(n):
            if vals[m] == mx:
                tie[nt] = legal[m]
                nt += 1
        val, rng = fast.splitmix64(rng)
        return np.int64(tie[int(val % np.uint64(nt))]), rng
    return _pick_move(policy, board, legal, n, rng, scratch)


@nb.njit(cache=True)
def _train_batch(weights: nb.float32[:, :], traces: nb.float32[:, :],
                 stamps: nb.int64[:, :], decay: nb.float32[:],
                 src: nb.int32[:, :, :], seeds: nb.uint64[:],
                 n_games: np.int64, global_step: np.int64,
                 alpha: np.float64, gamma: np.float64, mode: np.int64,
                 policy: np.int64):
    """Run *n_games* TD-training games; weights/traces/stamps updated in place.

    Behaviour policy (which moves the *data* games use): 0 = uniform random,
    1 = greedy, 2 = the learned n-tuple policy (on-policy data: behaviour
    moves are ``argmax_d [r_d + V(A_d)]`` under the *current* weights, which
    update in place as the batch proceeds — the same computation
    :func:`_play_batch` evaluates, via :func:`_select_move`).  The **target**
    policy is always the learned one — the TD target bootstraps from V
    itself, so one set of weights serves both roles (see module docstring).

    Per game (the afterstate MDP, module docstring):

    1. move from the player-facing board into an afterstate *A*
       (policy-chosen direction);
    2. spawn *A* -> *P'* on the game's RNG stream;
    3. TD update on *A*: ``delta = r' + gamma*V(A') - V(A)`` where the next
       transition *P'* -> *A'* is sampled the same way; at game end (*P'*
       has no legal moves) ``delta = -V(A)``;
    4. *A <- A'* and loop.

    Game *g* is driven by splitmix64 state ``seeds[g]`` (deterministic and
    resumable: a crash loses at most one batch because the next batch draws
    from the next seed block).  Returns ``(scores, steps, max_codes,
    global_step)``; *global_step* is a single monotonic counter shared by
    every game (it timestamps trace entries, so it must never reset between
    games).
    """
    n_games = int(n_games)
    scores = np.zeros(n_games, dtype=np.int64)
    steps_arr = np.zeros(n_games, dtype=np.int64)
    max_codes = np.zeros(n_games, dtype=np.int32)
    board = np.empty(16, dtype=np.int32)    # player-facing board
    after = np.empty(16, dtype=np.int32)    # current MDP state (afterstate)
    after2 = np.empty(16, dtype=np.int32)   # next afterstate (TD target)
    nxt = np.empty(16, dtype=np.int32)      # spawn board P'
    scratch = np.empty(16, dtype=np.int32)  # greedy probe buffer
    after4 = np.empty((4, 16), dtype=np.int32)  # policy-2 afterstate probes
    vals = np.empty(4, dtype=np.float32)        # policy-2 Q-values
    tie = np.empty(4, dtype=np.int32)           # policy-2 tie candidates
    legal = np.empty(4, dtype=np.int32)
    for g in range(n_games):
        rng = seeds[g]
        board, rng = fast.initial_board(rng)
        # an initial board always has a legal move
        n = fast.legal_moves(board, legal)
        d, rng = _select_move(policy, weights, src, board, legal, n, rng,
                              scratch, after4, vals, tie)
        gained, _ = fast.apply_move(board, d, after)
        score = np.int64(gained)
        steps = np.int64(1)
        while True:
            rng = fast.spawn(after, rng, nxt)          # A -> P'
            v_a = _value(after, weights, src)          # before any update
            if fast.legal_moves(nxt, legal) == 0:
                # game over: the afterstate's true value is 0
                delta = np.float64(0.0) - v_a
                _touch_update(weights, traces, stamps, decay, after, src,
                              delta, alpha, global_step, mode)
                global_step += np.int64(1)
                max_codes[g] = fast.max_code(nxt)
                break
            n2 = fast.legal_moves(nxt, legal)
            d2, rng = _select_move(policy, weights, src, nxt, legal, n2,
                                   rng, scratch, after4, vals, tie)
            r2, _ = fast.apply_move(nxt, d2, after2)   # P' -> A'
            score += np.int64(r2)
            steps += np.int64(1)
            delta = np.float64(r2) + gamma * _value(after2, weights, src) - v_a
            _touch_update(weights, traces, stamps, decay, after, src,
                          delta, alpha, global_step, mode)
            global_step += np.int64(1)
            for i in range(16):                        # A <- A'
                after[i] = after2[i]
        scores[g] = score
        steps_arr[g] = steps
    return scores, steps_arr, max_codes, global_step


# ---------------------------------------------------------- policy play (eval)

#: Policy names accepted by :func:`play_games` -> kernel mode codes.
POLICIES = {"random": 0, "greedy": 1, "ntuple": 2}


def derive_seeds(base: int, n: int) -> np.ndarray:
    """*n* deterministic splitmix64 game states for seed block *base*.

    Game *g* uses state ``base + 7919*g`` (mod 2**64).  The splitmix64
    finalizer mixes neighbouring states thoroughly, so the games are
    independent, and the mapping is a pure function of ``(base, g)`` — a
    resumed run regenerates exactly the same seed stream.
    """
    g = np.arange(n, dtype=np.uint64)
    return np.uint64(base & 0xFFFFFFFFFFFFFFFF) + g * np.uint64(7919)


@nb.njit(cache=True)
def _play_batch(weights: nb.float32[:, :], src: nb.int32[:, :, :],
                seeds: nb.uint64[:], n_games: np.int64, policy: np.int64):
    """Run *n_games* under *policy*; weights are **read-only** (no updates).

    * policy 0 — uniform random legal move (baseline).
    * policy 1 — greedy: maximise the merge score, tie-break on the number
      of empty cells after the move, then on direction order (UP, RIGHT,
      DOWN, LEFT).  This mirrors the hand-coded :class:`GreedyAgent`.
    * policy 2 — n-tuple: ``argmax_d [r_d + V(A_d)]`` over legal moves, where
      *A_d* is the afterstate of move *d*.  V is trained on afterstates with
      ``V(A) = E[r' + gamma V(A')]``, so ``r_d + V(A_d)`` is exactly the MDP
      Q-value of the move — no spawn expectation needed.  Exact ties are
      broken at random from the game's own RNG stream.  All three policies
      are shared with the training data generator (:func:`_select_move`), so
      evaluation is bit-identical to what stage-2 training plays on.

    Returns ``(scores, steps, max_codes)``; game *g* is driven by
    splitmix64 state ``seeds[g]``.
    """
    n_games = int(n_games)
    scores = np.zeros(n_games, dtype=np.int64)
    steps_arr = np.zeros(n_games, dtype=np.int64)
    max_codes = np.zeros(n_games, dtype=np.int32)
    board = np.empty(16, dtype=np.int32)
    tmp = np.empty(16, dtype=np.int32)
    # _pick_move writes its greedy probes into *scratch*.  It must NOT alias
    # the board: ``board = tmp`` below makes board == tmp from move 2 on, so
    # reusing tmp as the probe buffer would let probe #1 overwrite the board
    # that probes #2..n then read (a real bug, see DECISIONS.md).  A dedicated
    # buffer keeps every probe reading the same intact board.
    scratch = np.empty(16, dtype=np.int32)
    after = np.empty((4, 16), dtype=np.int32)
    vals = np.empty(4, dtype=np.float32)
    tie = np.empty(4, dtype=np.int32)
    legal = np.empty(4, dtype=np.int32)
    for g in range(n_games):
        rng = seeds[g]
        board, rng = fast.initial_board(rng)
        score = np.int64(0)
        steps = np.int64(0)
        while True:
            n = fast.legal_moves(board, legal)
            if n == 0:
                break
            # all three policies live in _select_move — the same kernel the
            # training data generator uses, so eval cannot drift from train
            d, rng = _select_move(policy, weights, src, board, legal, n,
                                  rng, scratch, after, vals, tie)
            gained, _ = fast.apply_move(board, d, tmp)
            rng = fast.spawn(tmp, rng, tmp)       # aliasing-safe (see fast.py)
            board = tmp
            score += np.int64(gained)
            steps += np.int64(1)
        scores[g] = score
        steps_arr[g] = steps
        max_codes[g] = fast.max_code(board)
    return scores, steps_arr, max_codes


def play_games(policy: str, n_games: int, seed_base: int,
               weights: Optional[np.ndarray] = None,
               batch_size: int = 8192) -> dict:
    """Run *n_games* under *policy* (``random`` / ``greedy`` / ``ntuple``).

    Games are seeded from the block starting at *seed_base* (see
    :func:`derive_seeds`), so the same ``(policy, seed_base, n_games)``
    always reproduces the same results.  Returns a dict with ``scores``,
    ``steps``, ``max_codes`` and ``max_tiles`` (``1 << code``) arrays.
    """
    p = POLICIES[policy]
    if weights is None:
        weights = np.zeros((N_TUPLES, TABLE_SIZE), dtype=np.float32)
    weights = np.ascontiguousarray(weights, dtype=np.float32)
    src = np.ascontiguousarray(TUPLE_SRC)
    seeds = derive_seeds(seed_base, n_games)
    scores = np.empty(n_games, dtype=np.int64)
    steps = np.empty(n_games, dtype=np.int64)
    max_codes = np.empty(n_games, dtype=np.int32)
    done = 0
    while done < n_games:
        k = min(batch_size, n_games - done)
        s, st, mc = _play_batch(weights, src, seeds[done:done + k], k, p)
        scores[done:done + k] = s
        steps[done:done + k] = st
        max_codes[done:done + k] = mc
        done += k
    return {"scores": scores, "steps": steps, "max_codes": max_codes,
            "max_tiles": (1 << max_codes.astype(np.int64))}


# --------------------------------------------------------------- expectimax

#: Node cap per expectimax tree.  Worst case at ``max_depth = 3``: the
#: initial board can leave 14 empties, so levels grow 1 -> 4 -> 4*28 ->
#: *4 -> *28 -> *4 <= 63,285 nodes; 262,144 leaves ~4x headroom.  A node
#: that would overflow is treated as a leaf (graceful, unreachable here).
EXPECTIMAX_CAP = 262144


@nb.njit(cache=True)
def _expectimax_root_direction(weights: nb.float32[:, :],
                               src: nb.int32[:, :, :],
                               board: nb.int32[:],
                               max_depth: np.int64,
                               boards: nb.int32[:, :],
                               vals: nb.float64[:],
                               cstart: nb.int64[:],
                               ccount: nb.int64[:],
                               ew: nb.float64[:],
                               er: nb.float64[:],
                               edir: nb.int32[:],
                               lstart: nb.int64[:],
                               legal: nb.int32[:],
                               empties: nb.int32[:],
                               child: nb.int32[:],
                               qdirs: nb.int64[:],
                               qvals: nb.float64[:]):
    """Build a depth-limited expectimax tree rooted at *board*; return the
    root's chosen direction.

    The tree alternates **MAX** nodes (player boards, even levels) and
    **CHANCE** nodes (afterstates, odd levels).  ``max_depth`` player moves
    are expanded, so leaves sit at level ``2*max_depth - 1`` — an
    *afterstate*, exactly the domain V was trained on.  Leaf value is
    ``V(board)``, or 0 when the afterstate is dead (no legal moves); a MAX
    node with no legal moves is terminal and also scores 0.

    Combining rules (values are expected *future* score, rewards are not
    double-counted — the merge reward rides the MAX->CHANCE edge):

    * MAX node:   ``V = max_d (r_d + V(child_d))``
    * CHANCE node: ``V = sum_e (p_e * V(child_e))`` over spawn outcomes
      (each empty cell x {2, 4}; 2 w.p. 0.9, 4 w.p. 0.1; cells uniform).

    The tree is built **level by level** into the flat scratch arrays
    (no recursion — Numba forbids it) and back-propagated from the leaves;
    children of a node are always stored contiguously after it, so one
    reverse pass over all nodes combines every parent after its children.
    All scratch buffers are fully overwritten before use, so one set can be
    shared across calls and games (the batch kernel allocates them once).

    Every root option is recorded as ``(qdirs, qvals)`` — the direction and
    ``r_d + V_tree(A_d)`` of each legal move — for the hint UI.  The return
    value is the argmax direction; ties break on *first legal-move order*
    (UP, RIGHT, DOWN, LEFT — the order ``fast.legal_moves`` fills) via a
    strict ``>``, so play is fully deterministic given the seed.  Returns
    -1 only if *board* itself is terminal; the play loop never asks that.
    """
    num_levels = 2 * int(max_depth)
    cap = EXPECTIMAX_CAP
    # ---- build the tree level by level ----
    ncount = 1
    lstart[0] = 0
    boards[0, :] = board
    cstart[0] = 0
    ccount[0] = 0
    for d in range(num_levels - 1):
        lstart[d + 1] = ncount
        lo = lstart[d]
        hi = lstart[d + 1]
        if d % 2 == 0:                    # MAX level: expand moves
            for i in range(lo, hi):
                if ncount + 4 > cap:      # overflow guard (unreachable here)
                    cstart[i] = ncount
                    ccount[i] = 0
                    continue
                n = fast.legal_moves(boards[i], legal)
                if n == 0:                # terminal player board
                    cstart[i] = ncount
                    ccount[i] = 0
                    continue
                cstart[i] = ncount
                ccount[i] = n
                for m in range(n):
                    gg, _ = fast.apply_move(boards[i], legal[m], child)
                    boards[ncount, :] = child
                    er[ncount] = np.float64(gg)
                    ew[ncount] = np.float64(1.0)
                    edir[ncount] = legal[m]
                    cstart[ncount] = 0
                    ccount[ncount] = 0
                    ncount += 1
        else:                             # CHANCE level: expand spawns
            for i in range(lo, hi):
                ne = 0
                for j in range(16):
                    if boards[i, j] == 0:
                        empties[ne] = j
                        ne += 1
                if ne == 0:               # full board: spawn is a no-op
                    cstart[i] = ncount
                    ccount[i] = 1
                    boards[ncount, :] = boards[i]
                    ew[ncount] = np.float64(1.0)
                    er[ncount] = np.float64(0.0)
                    cstart[ncount] = 0
                    ccount[ncount] = 0
                    ncount += 1
                else:
                    if ncount + 2 * ne > cap:
                        cstart[i] = ncount
                        ccount[i] = 0
                        continue
                    cstart[i] = ncount
                    ccount[i] = 2 * ne
                    w2 = np.float64(0.9) / np.float64(ne)
                    w4 = np.float64(0.1) / np.float64(ne)
                    for e in range(ne):
                        cell = empties[e]
                        # code 1 (tile 2)
                        boards[ncount, :] = boards[i]
                        boards[ncount, cell] = 1
                        ew[ncount] = w2
                        er[ncount] = np.float64(0.0)
                        cstart[ncount] = 0
                        ccount[ncount] = 0
                        ncount += 1
                        # code 2 (tile 4)
                        boards[ncount, :] = boards[i]
                        boards[ncount, cell] = 2
                        ew[ncount] = w4
                        er[ncount] = np.float64(0.0)
                        cstart[ncount] = 0
                        ccount[ncount] = 0
                        ncount += 1
    # The leaves (level ``num_levels - 1``) were never expanded; record
    # where they start so the back-propagation pass can see them.
    lstart[num_levels] = ncount
    # ---- back-propagate values from the leaves upward ----
    for d in range(num_levels - 1, -1, -1):
        for i in range(lstart[d + 1] - 1, lstart[d] - 1, -1):
            if ccount[i] == 0:
                # leaf afterstate, or terminal MAX node
                if fast.legal_moves(boards[i], legal) == 0:
                    vals[i] = np.float64(0.0)
                else:
                    vals[i] = np.float64(_value(boards[i], weights, src))
            elif d % 2 == 0:              # MAX: best move's (reward + value)
                best = vals[cstart[i]] + er[cstart[i]]
                for j in range(cstart[i] + 1, cstart[i] + ccount[i]):
                    v = vals[j] + er[j]
                    if v > best:
                        best = v
                vals[i] = best
            else:                         # CHANCE: probability-weighted mean
                s = np.float64(0.0)
                for j in range(cstart[i], cstart[i] + ccount[i]):
                    s += ew[j] * vals[j]
                vals[i] = s
    # ---- read the root's choice (and record every option for hints) ----
    if ccount[0] == 0:
        return np.int64(-1)               # terminal root (never asked in play)
    c0 = int(cstart[0])
    best = vals[c0] + er[c0]
    d = np.int64(edir[c0])
    for j in range(c0, c0 + int(ccount[0])):
        qdirs[j - c0] = np.int64(edir[j])
        qvals[j - c0] = vals[j] + er[j]
        if vals[j] + er[j] > best:        # strict >: deterministic tie-break
            best = vals[j] + er[j]
            d = np.int64(edir[j])
    return d


@nb.njit(cache=True)
def _expectimax_batch(weights: nb.float32[:, :], src: nb.int32[:, :, :],
                      seeds: nb.uint64[:], n_games: np.int64,
                      max_depth: np.int64):
    """Batched depth-limited expectimax; the n-tuple V is the leaf evaluator.

    Every step of every game re-roots a fresh expectimax tree at the
    current board via :func:`_expectimax_root_direction` (the honest
    depth-limited policy), plays its argmax direction, and spawns the tile
    from the game's own splitmix64 stream — the same spawn distribution as
    every other policy.  Tree semantics (MAX/CHANCE alternation, leaf
    evaluation, tie-breaking) are documented on the helper.  All scratch
    buffers are allocated once and fully overwritten by the helper on each
    call, so they are shared across games and moves.  Weights are
    read-only.  Returns ``(scores, steps, max_codes)``; game *g* is driven
    by splitmix64 state ``seeds[g]``.
    """
    n_games = int(n_games)
    num_levels = 2 * int(max_depth)
    cap = EXPECTIMAX_CAP
    scores = np.zeros(n_games, dtype=np.int64)
    steps_arr = np.zeros(n_games, dtype=np.int64)
    max_codes = np.zeros(n_games, dtype=np.int32)
    # One shared set of tree scratch buffers: the helper overwrites every
    # entry it reads before use, so they are safely reused across games and
    # every move of every game (no allocation inside the hot loop).
    boards = np.empty((cap, 16), dtype=np.int32)
    vals = np.empty(cap, dtype=np.float64)
    cstart = np.empty(cap, dtype=np.int64)
    ccount = np.empty(cap, dtype=np.int64)
    ew = np.empty(cap, dtype=np.float64)      # edge weight (CHANCE->child)
    er = np.empty(cap, dtype=np.float64)      # edge reward (MAX->child)
    edir = np.empty(cap, dtype=np.int32)      # edge direction (MAX->child)
    lstart = np.empty(num_levels + 2, dtype=np.int64)
    tmp = np.empty(16, dtype=np.int32)
    child = np.empty(16, dtype=np.int32)
    legal = np.empty(4, dtype=np.int32)
    empties = np.empty(16, dtype=np.int32)
    qdirs = np.empty(4, dtype=np.int64)       # root options; unused here —
    qvals = np.empty(4, dtype=np.float64)     # the hint UI keeps its own copy
    for g in range(n_games):
        rng = seeds[g]
        cur, rng = fast.initial_board(rng)
        score = np.int64(0)
        steps = np.int64(0)
        while True:
            # Fresh tree at the *current* board every turn — the honest
            # depth-limited policy.  The helper fully overwrites every
            # scratch entry it reads, so the buffers above are reused as-is.
            d = _expectimax_root_direction(weights, src, cur, max_depth,
                                           boards, vals, cstart, ccount,
                                           ew, er, edir, lstart, legal,
                                           empties, child, qdirs, qvals)
            if d == np.int64(-1):             # terminal root: never asked
                break
            gained, _ = fast.apply_move(cur, d, tmp)
            rng = fast.spawn(tmp, rng, tmp)   # aliasing-safe (see fast.py)
            cur = tmp
            score += np.int64(gained)
            steps += np.int64(1)
        scores[g] = score
        steps_arr[g] = steps
        max_codes[g] = fast.max_code(cur)
    return scores, steps_arr, max_codes


# ------------------------------------------------------- interactive agents

@nb.njit(cache=True)
def _q_values(board: nb.int32[:], weights: nb.float32[:, :],
              src: nb.int32[:, :, :], qvals: nb.float64[:],
              legal: nb.int32[:]):
    """Fill *legal* with legal direction codes and *qvals* with the n-tuple
    Q-values ``r_d + V(A_d)`` (order: UP, RIGHT, DOWN, LEFT); return count.

    Same computation as policy 2 of :func:`_play_batch`, exposed per board
    so the UI can show the value of every option (the hint feature).
    """
    n = fast.legal_moves(board, legal)
    after = np.empty(16, dtype=np.int32)
    for m in range(n):
        r, _ = fast.apply_move(board, np.int64(legal[m]), after)
        qvals[m] = np.float64(r) + np.float64(_value(after, weights, src))
    return n


class BaseAgent:
    """Common interface: one engine board in, one :class:`Direction` out.

    ``act`` is only called on boards with at least one legal move (the game
    enforces that).  ``option_values`` returns ``(dirs, vals)`` — the legal
    direction codes and the agent's value estimate for each — for the hint
    feature; direction codes use the engine's ints (UP=0, RIGHT=1, DOWN=2,
    LEFT=3) in that order.
    """

    name = "base"

    def reset(self, seed: Optional[int] = None) -> None:
        """No-op for stateless agents; overridden where state exists."""

    def act(self, board: np.ndarray) -> Direction:
        raise NotImplementedError

    def option_values(self, board: np.ndarray):
        raise NotImplementedError


class RandomAgent(BaseAgent):
    """Uniform random legal moves — the weakest baseline.

    Pass *seed* to :class:`~tile2048.engine.Game`-style reproducibility:
    the same seed replays the same move sequence on the same board stream.
    """

    name = "random"

    def __init__(self, seed: Optional[int] = None):
        self._rng = np.random.default_rng(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def act(self, board: np.ndarray) -> Direction:
        codes = fast.values_to_codes(np.asarray(board))
        legal = np.empty(4, dtype=np.int32)
        n = fast.legal_moves(codes, legal)
        return Direction(int(legal[int(self._rng.integers(n))]))

    def option_values(self, board: np.ndarray):
        codes = fast.values_to_codes(np.asarray(board))
        legal = np.empty(4, dtype=np.int32)
        n = fast.legal_moves(codes, legal)
        return legal[:n].astype(np.int64), np.full(n, 1.0 / n)


class GreedyAgent(BaseAgent):
    """Hand-coded baseline: maximise the merge score of the move, tie-break
    on the number of empty cells afterwards, then on direction order.

    Explicitly *not* part of the learned value function (see DECISIONS.md);
    it exists to benchmark the learner against a strong static heuristic.
    Delegates to the same ``_pick_move`` kernel policy 1 that evaluation
    uses, so the interactive agent and the batch evaluator cannot diverge.
    """

    name = "greedy"

    def act(self, board: np.ndarray) -> Direction:
        codes = fast.values_to_codes(np.asarray(board))
        legal = np.empty(4, dtype=np.int32)
        scratch = np.empty(16, dtype=np.int32)
        n = fast.legal_moves(codes, legal)
        d, _ = _pick_move(np.int64(1), codes, legal, np.int64(n),
                          np.uint64(0), scratch)
        return Direction(int(d))

    def option_values(self, board: np.ndarray):
        codes = fast.values_to_codes(np.asarray(board))
        legal = np.empty(4, dtype=np.int32)
        scratch = np.empty(16, dtype=np.int32)
        after = np.empty((4, 16), dtype=np.int32)
        n = fast.legal_moves(codes, legal)
        dirs = np.empty(n, dtype=np.int64)
        vals = np.empty(n, dtype=np.float64)
        for m in range(n):
            dirs[m] = np.int64(legal[m])
            r, _ = fast.apply_move(codes, np.int64(legal[m]), after[m])
            e = 0
            for i in range(16):
                if after[m, i] == 0:
                    e += 1
            vals[m] = np.float64(r) + 1e-6 * np.float64(e)
        return dirs, vals


class NTupleAgent(BaseAgent):
    """The learned n-tuple-network agent: argmax over ``Q(d) = r_d + V(A_d)``.

    Wraps a weight table (``N_TUPLES x 65536`` float32).  A fresh agent
    starts from zeros; :meth:`train`-style updates happen in bulk during
    training (see :func:`_train_batch`) — interactive use is read-only.
    Ties (within 1e-9) break on direction order, matching the evaluator.
    """

    name = "ntuple"

    def __init__(self, weights: Optional[np.ndarray] = None):
        self.weights = (np.zeros((N_TUPLES, TABLE_SIZE), dtype=np.float32)
                        if weights is None else
                        np.ascontiguousarray(weights, dtype=np.float32).copy())
        self.src = np.ascontiguousarray(TUPLE_SRC)

    def reset(self, seed: Optional[int] = None) -> None:
        """No-op: the agent holds no per-game state."""

    def act(self, board: np.ndarray) -> Direction:
        codes = fast.values_to_codes(np.asarray(board))
        legal = np.empty(4, dtype=np.int32)
        qvals = np.empty(4, dtype=np.float64)
        n = _q_values(codes, self.weights, self.src, qvals, legal)
        best = 0
        for m in range(1, n):
            if qvals[m] > qvals[best] + 1e-9:
                best = m
        return Direction(int(legal[best]))

    def option_values(self, board: np.ndarray):
        codes = fast.values_to_codes(np.asarray(board))
        legal = np.empty(4, dtype=np.int32)
        qvals = np.empty(4, dtype=np.float64)
        n = _q_values(codes, self.weights, self.src, qvals, legal)
        return legal[:n].astype(np.int64), qvals[:n].copy()


class ExpectimaxAgent(BaseAgent):
    """Depth-limited expectimax; the leaf evaluator is a trained
    :class:`NTupleAgent`'s value function (separate mode, per the spec).

    Every call re-roots a fresh tree at the current board and plays its
    argmax — the honest depth-limited policy (see
    :func:`_expectimax_root_direction`).  ``option_values`` reports the
    root Q-value of every legal move for the hint UI.  Depth 3 on a nearly
    full board builds ~63k tree nodes per move, so this agent is used for
    a *reduced* evaluation set (the count is stated in the results);
    depth 2 costs ~4x less and runs at a few games/sec.

    Parameters
    ----------
    weights:
        Learned value function (or zeros — depth alone then plays greedy).
    max_depth:
        Player moves expanded below the root.
    """

    name = "expectimax"

    def __init__(self, weights: Optional[np.ndarray] = None,
                 max_depth: int = 2):
        self.agent = NTupleAgent(weights)
        self.max_depth = int(max_depth)
        # One shared set of tree buffers, reused across every call.
        self.boards = np.empty((EXPECTIMAX_CAP, 16), dtype=np.int32)
        self.vals = np.empty(EXPECTIMAX_CAP, dtype=np.float64)
        self.cstart = np.empty(EXPECTIMAX_CAP, dtype=np.int64)
        self.ccount = np.empty(EXPECTIMAX_CAP, dtype=np.int64)
        self.ew = np.empty(EXPECTIMAX_CAP, dtype=np.float64)
        self.er = np.empty(EXPECTIMAX_CAP, dtype=np.float64)
        self.edir = np.empty(EXPECTIMAX_CAP, dtype=np.int32)
        self.lstart = np.empty(8, dtype=np.int64)   # 2*max_depth+2 levels max
        self.legal = np.empty(4, dtype=np.int32)
        self.empties = np.empty(16, dtype=np.int32)
        self.child = np.empty(16, dtype=np.int32)
        self.qdirs = np.empty(4, dtype=np.int64)
        self.qvals = np.empty(4, dtype=np.float64)
        if self.max_depth < 1 or self.max_depth > 3:
            raise ValueError("max_depth must be 1..3 (cap 262144 nodes)")

    def reset(self, seed: Optional[int] = None) -> None:
        """No-op: the agent holds no per-game state."""

    def _root(self, board: np.ndarray):
        codes = fast.values_to_codes(np.asarray(board))
        d = _expectimax_root_direction(
            self.agent.weights, self.agent.src, codes, np.int64(self.max_depth),
            self.boards, self.vals, self.cstart, self.ccount,
            self.ew, self.er, self.edir, self.lstart,
            self.legal, self.empties, self.child, self.qdirs, self.qvals)
        # The helper records one (direction, qvalue) pair per legal root
        # option in qdirs/qvals[:n]; ccount[0] is that count *n*.
        return int(d), int(self.ccount[0])

    def act(self, board: np.ndarray) -> Direction:
        d, _ = self._root(board)     # never -1: caller guarantees legal
        return Direction(d)

    def option_values(self, board: np.ndarray):
        _, n = self._root(board)
        # _expectimax_root_direction filled qdirs/qvals[:n] as a side
        # effect (direction codes and r_d + V_tree(A_d)); hand the UI
        # a private copy so its buffers stay ours.
        return self.qdirs[:n].copy(), self.qvals[:n].copy()


# ----------------------------------------------------------- checkpoints

def save_checkpoint(path: str, weights: np.ndarray, traces: Optional[np.ndarray],
                    stamps: Optional[np.ndarray], global_step: int,
                    games_done: int = 0, **extra) -> None:
    """Persist training state so a run can be interrupted and resumed.

    Parameters
    ----------
    weights, traces, stamps:
        The n-tuple state (``weights`` required; the other two only while
        TD(lambda) traces are active).  ``global_step`` is the monotonic
        TD update counter — it must survive resume because trace ages are
        measured against it.  ``games_done`` is pure bookkeeping (how many
        training games had been played).  ``extra`` carries anything else
        worth keeping (e.g. the hyper-parameters of the run).
    """
    np.savez(path,
             weights=np.ascontiguousarray(weights, dtype=np.float32),
             global_step=np.int64(global_step),
             games_done=np.int64(games_done),
             **( {} if traces is None else
                {"traces": np.ascontiguousarray(traces, dtype=np.float32)} ),
             **( {} if stamps is None else
                {"stamps": np.ascontiguousarray(stamps, dtype=np.int64)} ),
             **extra)


def load_checkpoint(path: str) -> dict:
    """Load a checkpoint written by :func:`save_checkpoint`.

    Returns a dict with ``weights`` (always), plus ``traces`` / ``stamps``
    (``None`` if the checkpoint predates trace state), ``global_step``,
    ``games_done`` and any ``extra`` scalars saved alongside.
    """
    with np.load(path, allow_pickle=False) as z:
        out = {"weights": np.ascontiguousarray(z["weights"], dtype=np.float32)}
        out["global_step"] = int(z["global_step"])
        out["games_done"] = int(z["games_done"]) if "games_done" in z.files else 0
        out["traces"] = (np.ascontiguousarray(z["traces"], dtype=np.float32)
                         if "traces" in z.files and z["traces"] is not None
                         else None)
        out["stamps"] = (np.ascontiguousarray(z["stamps"], dtype=np.int64)
                         if "stamps" in z.files and z["stamps"] is not None
                         else None)
        for k in z.files:
            if k not in out and z[k].ndim == 0:
                out[k] = int(z[k])
        return out
