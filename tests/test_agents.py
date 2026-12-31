"""Phase 3 validation: the learning agents.

Everything here is *deterministic* (fixed seeds everywhere, splitmix64 game
streams, no wall-clock dependence), so these tests are reproducible to the
bit.  Covered:

* the D4 geometry: orientations form a group of order 8 and the 19-tuple
  family is closed under it (which is what makes the shared-table
  augmentation give an exactly D4-invariant V);
* V's exact symmetry invariance;
* TD learning: determinism, and a trained n-tuple policy beating the random
  baseline on identical game seeds;
* the interactive agents: legal moves on engine boards, per-seed
  determinism, and option values consistent with the kernels;
* expectimax: depth-1 zero-weight behaviour (pure merge-greedy), root
  consistency, determinism, and the depth guard;
* checkpoint save/load round-trips.
"""

from __future__ import annotations

import numpy as np
import pytest

import tile2048.fast as fast
import tile2048.agents as A
from tile2048.engine import Direction, Game, apply_move, DIRECTIONS

# --------------------------------------------------------------- helpers

def random_value_board(rng: np.random.Generator) -> np.ndarray:
    """A random board: 0s and powers of two up to 2**12 (engine values)."""
    board = np.zeros((4, 4), dtype=np.int32)
    for r in range(4):
        for c in range(4):
            if rng.random() < 0.6:
                board[r, c] = 1 << int(rng.integers(1, 13))
    return board


def random_weights(rng: np.random.Generator) -> np.ndarray:
    w = rng.integers(-100, 101, size=(A.N_TUPLES, A.TABLE_SIZE),
                    dtype=np.int64).astype(np.float32) * np.float32(0.01)
    return np.ascontiguousarray(w)


# ------------------------------------------------------------- D4 geometry

def test_orientations_form_group_of_order_8():
    """The 8 orientations are distinct, contain the identity, and are closed
    under composition — the full dihedral group D4."""
    o = A.ORIENTATIONS
    assert o.shape == (8, 16) and o.dtype == np.int32
    # every row is a permutation of 0..15
    for i in range(8):
        assert sorted(o[i].tolist()) == list(range(16))
    # all 8 distinct
    assert len({tuple(row.tolist()) for row in o}) == 8
    # identity present
    assert any(np.array_equal(row, np.arange(16)) for row in o)
    # closed under composition: (p after q)[i] = p[q[i]]
    for i in range(8):
        for j in range(8):
            comp = o[i][o[j]]
            assert any(np.array_equal(comp, row) for row in o)


def test_tuple_family_closed_under_d4():
    """Reading tuple *t* in orientation *o* is reading *some* tuple of the
    family in identity orientation — 152 (o, t) reads cover the 19 tuples
    exactly 8 times each.  This closure is the whole symmetry mechanism."""
    id_keys = {frozenset(A.TUPLES[t]) for t in range(A.N_TUPLES)}
    assert len(id_keys) == A.N_TUPLES          # the 19 quads are distinct
    counts: dict = {}
    for o in range(A.N_ORIENT):
        for t in range(A.N_TUPLES):
            key = frozenset(A.TUPLE_SRC[o, t].tolist())
            assert key in id_keys, f"tuple ({o}, {t}) left the family"
            counts[key] = counts.get(key, 0) + 1
    assert len(counts) == A.N_TUPLES
    assert all(v == A.N_ORIENT for v in counts.values())


def test_value_is_exactly_d4_invariant():
    """V(rotate(b)) == V(b) == V(mirror(b)) — not approximately: the shared
    table is evaluated on all 8 orientations, so equality is exact."""
    rng = np.random.default_rng(11)
    w = random_weights(rng)
    src = np.ascontiguousarray(A.TUPLE_SRC)
    for _ in range(60):
        codes = fast.values_to_codes(random_value_board(rng))
        v0 = A._value(codes, w, src)
        for o in range(1, 8):
            rotated = codes[A.ORIENTATIONS[o]]      # oriented[i] = b[perm[i]]
            assert A._value(rotated, w, src) == v0


def test_decay_table():
    d = A._build_decay_table(0.8, max_age=64)
    assert d.dtype == np.float32 and d.shape == (65,)
    assert d[0] == np.float32(1.0)
    assert all(d[i] > d[i + 1] for i in range(64))          # strictly decreasing
    assert abs(d[10] - 0.8 ** 10) < 1e-5
    assert d[64] > 0.0 and d[64] < 1e-5


def test_derive_seeds_deterministic_and_distinct():
    a = A.derive_seeds(1000, 50)
    b = A.derive_seeds(1000, 50)
    assert a.dtype == np.uint64 and np.array_equal(a, b)
    assert len(set(a.tolist())) == 50


# ---------------------------------------------------------------- TD learn

def test_train_batch_is_deterministic():
    """Same seeds + same hyper-parameters => bit-identical weights.

    TD(0) never reads traces/stamps/decay at runtime, but the kernel is
    annotated for 2-D arrays, so pass small dummies (never indexed)."""
    src = np.ascontiguousarray(A.TUPLE_SRC)
    seeds = A.derive_seeds(4321, 32)
    dummy_f = np.zeros((1, 1), np.float32)
    dummy_i = np.zeros((1, 1), np.int64)
    w1 = np.zeros((A.N_TUPLES, A.TABLE_SIZE), np.float32)
    w2 = np.zeros((A.N_TUPLES, A.TABLE_SIZE), np.float32)
    A._train_batch(w1, dummy_f, dummy_i, np.zeros(1, np.float32), src, seeds,
                   32, 0, 0.01, 1.0, 0, 0)
    A._train_batch(w2, dummy_f, dummy_i, np.zeros(1, np.float32), src, seeds,
                   32, 0, 0.01, 1.0, 0, 0)
    assert np.array_equal(w1, w2)
    assert w1.any()                     # it actually learned something


def test_td_lambda_mode_trains_and_is_deterministic():
    src = np.ascontiguousarray(A.TUPLE_SRC)
    seeds = A.derive_seeds(4322, 32)
    decay = A._build_decay_table(0.8, max_age=64)
    w1 = np.zeros((A.N_TUPLES, A.TABLE_SIZE), np.float32)
    w2 = np.zeros((A.N_TUPLES, A.TABLE_SIZE), np.float32)
    tr1 = np.zeros((A.N_TUPLES, A.TABLE_SIZE), np.float32)
    tr2 = np.zeros((A.N_TUPLES, A.TABLE_SIZE), np.float32)
    s1 = np.full((A.N_TUPLES, A.TABLE_SIZE), -1, np.int64)
    s2 = np.full((A.N_TUPLES, A.TABLE_SIZE), -1, np.int64)
    A._train_batch(w1, tr1, s1, decay, src, seeds, 32, 0, 0.01, 1.0, 1, 0)
    A._train_batch(w2, tr2, s2, decay, src, seeds, 32, 0, 0.01, 1.0, 1, 0)
    assert np.array_equal(w1, w2) and np.array_equal(tr1, tr2)
    assert np.array_equal(s1, s2)
    assert w1.any() and (s1 >= 0).any()


def test_trained_policy_beats_random():
    """TD(0) on 256 random-behaviour games, then compare against the random
    baseline on the *same* game seeds.  Deterministic; a trained V must win
    by a wide margin (measured: far more than this assertion's 20%)."""
    src = np.ascontiguousarray(A.TUPLE_SRC)
    w = np.zeros((A.N_TUPLES, A.TABLE_SIZE), np.float32)
    dummy_f = np.zeros((1, 1), np.float32)
    dummy_i = np.zeros((1, 1), np.int64)
    seeds = A.derive_seeds(9001, 256)
    A._train_batch(w, dummy_f, dummy_i, np.zeros(1, np.float32), src, seeds,
                   256, 0, 0.02, 1.0, 0, 0)
    s_rand, _, mc_rand = A._play_batch(w, src, seeds, 256, 0)
    s_learn, _, mc_learn = A._play_batch(w, src, seeds, 256, 2)
    assert s_learn.mean() > 1.2 * s_rand.mean()
    assert mc_learn.max() > mc_rand.max()


# ------------------------------------------------------------------ agents

def test_agents_return_engine_legal_moves():
    """Whatever board arrives, every agent's move is legal per the engine."""
    rng = np.random.default_rng(5)
    agents = [A.RandomAgent(seed=0), A.GreedyAgent(), A.NTupleAgent(None)]
    for _ in range(80):
        board = random_value_board(rng)
        ref = {int(d) for d in DIRECTIONS if apply_move(board, d)[2]}
        if not ref:                       # dead board: not a valid test input
            continue
        for agent in agents:
            d = agent.act(board)
            assert isinstance(d, Direction)
            assert int(d) in ref


def test_random_agent_is_seeded_and_deterministic():
    rng = np.random.default_rng(9)
    boards = [random_value_board(rng) for _ in range(40)]
    seq = []
    a1 = A.RandomAgent(seed=77)
    a2 = A.RandomAgent(seed=77)
    a3 = A.RandomAgent(seed=78)
    for b in boards:
        seq.append(int(a1.act(b)))
        assert int(a2.act(b)) == seq[-1]
    other = [int(a3.act(b)) for b in boards]
    assert other != seq                   # different seed => different play


def test_greedy_agent_tiebreak_and_merge():
    """A board where UP and DOWN both merge with equal score and equal
    empties afterwards: direction order (UP first) must decide."""
    board = np.zeros((4, 4), dtype=np.int32)
    board[1, 0] = 2
    board[2, 0] = 2
    assert A.GreedyAgent().act(board) == Direction.UP


def test_greedy_agent_matches_pick_move_kernel():
    """The interactive greedy agent and the batch evaluator's greedy policy
    are the same computation (no drift between UI and evaluation)."""
    rng = np.random.default_rng(3)
    scratch = np.empty(16, np.int32)
    legal = np.empty(4, np.int32)
    agent = A.GreedyAgent()
    for _ in range(50):
        codes = fast.values_to_codes(random_value_board(rng))
        n = fast.legal_moves(codes, legal)
        if n == 0:
            continue
        d_kernel, _ = A._pick_move(np.int64(1), codes, legal, np.int64(n),
                                   np.uint64(0), scratch)
        assert int(agent.act(fast.codes_to_values(codes).reshape(4, 4))) == int(d_kernel)


def test_play_batch_greedy_matches_reference():
    """Regression (buffer-aliasing bug): the batch evaluator's greedy path
    must play the same games as a clean reference.

    ``_play_batch`` reused its move buffer ``tmp`` as ``_pick_move``'s probe
    scratch.  Because ``board = tmp`` makes *board alias tmp from move 2 on*,
    the first greedy probe overwrote the very board that the remaining probes
    then read, so the kernel played systematically corrupted games (it scored
    *lower* than a correct greedy player).  The fix gives ``_pick_move`` a
    dedicated probe buffer.  This replays a seed block through the public
    greedy path and an obviously-correct reference loop (dedicated probe
    buffer, plain Python) and requires identical scores and step counts.
    """
    base = 987654321
    n = 128
    res = A.play_games("greedy", n, base)

    # reference: identical rules, dedicated probe buffer, plain Python loop.
    # The greedy pick is inlined (not via _pick_move, a non-pinned kernel that
    # rejects plain-Python uint64 rng) so this path is fully independent.
    seeds = A.derive_seeds(base, n)
    scratch = np.empty(16, np.int32)
    legal = np.empty(4, np.int32)
    tmp = np.empty(16, np.int32)
    ref_scores = np.zeros(n, np.int64)
    ref_steps = np.zeros(n, np.int64)
    for g in range(n):
        rng = seeds[g]
        board, rng = fast.initial_board(rng)
        score = np.int64(0)
        steps = np.int64(0)
        while True:
            m = fast.legal_moves(board, legal)
            if m == 0:
                break
            best_g = np.int64(-1)
            best_e = np.int64(-1)
            d = np.int64(-1)
            for mm in range(m):
                dd = np.int64(legal[mm])
                gg, _ = fast.apply_move(board, dd, scratch)
                e = np.int64(0)
                for i in range(16):
                    if scratch[i] == 0:
                        e += np.int64(1)
                if gg > best_g or (gg == best_g and e > best_e):
                    best_g = gg
                    best_e = e
                    d = dd
            gained, _ = fast.apply_move(board, d, tmp)
            rng = fast.spawn(tmp, rng, tmp)
            board = tmp
            score += np.int64(gained)
            steps += np.int64(1)
        ref_scores[g] = score
        ref_steps[g] = steps

    assert np.array_equal(res["scores"], ref_scores)
    assert np.array_equal(res["steps"], ref_steps)
    # the corrupted path scored ~1264 on game 0; correct greedy is higher
    assert res["scores"].mean() > 1500


def test_train_batch_policy2_matches_play_batch():
    """On-policy stage-2 data is generated by *the evaluated policy*.

    With alpha=0 the TD update adds exactly zero, so the behaviour weights
    inside ``_train_batch`` never move; its policy-2 games (learned n-tuple
    behaviour, via the shared ``_select_move`` kernel) must then be identical
    — same seeds, same scores, same step counts, same max tiles — to
    ``play_games("ntuple", ...)``, which evaluates that same policy
    read-only.  This pins the property the whole stage-2 design rests on:
    the data distribution, the learning-curve probes and the final
    evaluation all play bit-identical games under the same weights.
    """
    base = 555000123
    n = 64
    rng = np.random.default_rng(9)
    w = random_weights(rng)
    src = np.ascontiguousarray(A.TUPLE_SRC)
    # training path: alpha=0 freezes the weights; mode 0 (TD(0)) never
    # touches the 1x1 dummy traces/stamps.
    s_tr, st_tr, mc_tr, _ = A._train_batch(
        w.copy(), np.zeros((1, 1), np.float32), np.zeros((1, 1), np.int64),
        np.zeros(1, np.float32), src, A.derive_seeds(base, n), n,
        0, 0.0, 1.0, 0, 2)
    # evaluation path: same policy, same seeds, read-only weights.
    res = A.play_games("ntuple", n, base, weights=w)
    assert np.array_equal(s_tr, res["scores"])
    assert np.array_equal(st_tr, res["steps"])
    assert np.array_equal(mc_tr, res["max_codes"])


def test_ntuple_agent_is_argmax_of_q():
    """act() == first-max (in UP,RIGHT,DOWN,LEFT order) of the Q-values the
    hint kernel computes — the agent cannot disagree with option_values."""
    rng = np.random.default_rng(17)
    w = random_weights(rng)
    src = np.ascontiguousarray(A.TUPLE_SRC)
    agent = A.NTupleAgent(w)
    q = np.empty(4, np.float64)
    legal = np.empty(4, np.int32)
    for _ in range(40):
        board = random_value_board(rng)
        codes = fast.values_to_codes(board)
        n = A._q_values(codes, w, src, q, legal)
        if n == 0:
            continue
        assert int(agent.act(board)) == int(np.argmax(q[:n]))


def test_option_values_agree_with_kernels():
    """option_values returns exactly the kernel's (directions, qvals)."""
    rng = np.random.default_rng(23)
    w = random_weights(rng)
    src = np.ascontiguousarray(A.TUPLE_SRC)
    agent = A.NTupleAgent(w)
    q = np.empty(4, np.float64)
    legal = np.empty(4, np.int32)
    for _ in range(40):
        board = random_value_board(rng)
        codes = fast.values_to_codes(board)
        n = fast.legal_moves(codes, legal)
        if n == 0:
            continue
        A._q_values(codes, w, src, q, legal)
        dirs, vals = agent.option_values(board)
        assert len(dirs) == n == len(vals)
        assert set(dirs.tolist()) == {int(legal[i]) for i in range(n)}
        assert np.array_equal(vals, q[:n])


# ------------------------------------------------------------- expectimax

def test_expectimax_zero_weights_is_merge_greedy():
    """With V == 0 and depth 1, expectimax reduces to maximising the merge
    score ``r_d`` (leaves are the immediate afterstates, V == 0), with ties
    broken on legal-move order (UP, RIGHT, DOWN, LEFT).  Checked against a
    plain engine reference on random boards."""
    rng = np.random.default_rng(3)
    agent = A.ExpectimaxAgent(None, max_depth=1)
    checked = 0
    for _ in range(40):
        board = random_value_board(rng)
        ref = [(int(d), apply_move(board, d)[1]) for d in DIRECTIONS
               if apply_move(board, d)[2]]
        if not ref:                       # dead board: nothing to ask
            continue
        best_score = max(g for _, g in ref)
        expected = next(d for d, g in ref if g == best_score)
        assert int(agent.act(board)) == expected
        checked += 1
    assert checked >= 30


def test_expectimax_root_consistent_and_deterministic():
    """act() twice => same move; option_values' argmax (first max, legal
    order) agrees with act()."""
    rng = np.random.default_rng(31)
    w = random_weights(rng)
    agent = A.ExpectimaxAgent(w, max_depth=2)
    checked = 0
    for _ in range(30):
        board = random_value_board(rng)
        d1 = agent.act(board)
        assert agent.act(board) == d1
        dirs, vals = agent.option_values(board)
        if len(dirs) == 0:
            continue
        assert int(d1) in set(dirs.tolist())
        # strict-> in the kernel means the FIRST max wins; verify exactly:
        best_i = 0
        for i in range(1, len(vals)):
            if vals[i] > vals[best_i]:
                best_i = i
        assert int(d1) == int(dirs[best_i])
        checked += 1
    assert checked >= 20


def test_expectimax_batch_terminates_and_is_deterministic():
    """Depth-1 zero-weight games complete with positive scores; rerunning
    the same seeds reproduces them bit-for-bit."""
    w = np.zeros((A.N_TUPLES, A.TABLE_SIZE), np.float32)
    seeds = A.derive_seeds(2024, 8)
    s1, st1, mc1 = A._expectimax_batch(w, np.ascontiguousarray(A.TUPLE_SRC),
                                       seeds, 8, 1)
    s2, st2, mc2 = A._expectimax_batch(w, np.ascontiguousarray(A.TUPLE_SRC),
                                       seeds, 8, 1)
    assert np.array_equal(s1, s2) and np.array_equal(st1, st2)
    assert (s1 > 0).all() and (st1 > 0).all()
    assert mc1.max() >= 6                     # depth-1 greedy reaches >= 64


def test_expectimax_depth_guard():
    with pytest.raises(ValueError):
        A.ExpectimaxAgent(None, max_depth=0)
    with pytest.raises(ValueError):
        A.ExpectimaxAgent(None, max_depth=4)


# ------------------------------------------------------------- checkpoints

def test_checkpoint_roundtrip(tmp_path):
    rng = np.random.default_rng(41)
    w = random_weights(rng)
    tr = rng.random((A.N_TUPLES, A.TABLE_SIZE), dtype=np.float32)
    st = rng.integers(-1, 1 << 30, size=(A.N_TUPLES, A.TABLE_SIZE),
                      dtype=np.int64)
    path = str(tmp_path / "ckpt.npz")
    A.save_checkpoint(path, w, tr, st, global_step=12345, games_done=678,
                      alpha=np.float32(0.02))
    ck = A.load_checkpoint(path)
    assert np.array_equal(ck["weights"], w)
    assert np.array_equal(ck["traces"], tr)
    assert np.array_equal(ck["stamps"], st)
    assert ck["global_step"] == 12345 and ck["games_done"] == 678
    # agent construction from a loaded checkpoint
    agent = A.NTupleAgent(ck["weights"])
    assert np.array_equal(agent.weights, w)


def test_checkpoint_without_traces(tmp_path):
    """TD(0) checkpoints carry no trace state and still load cleanly."""
    w = random_weights(np.random.default_rng(43))
    path = str(tmp_path / "td0.npz")
    A.save_checkpoint(path, w, None, None, global_step=5, games_done=10)
    ck = A.load_checkpoint(path)
    assert np.array_equal(ck["weights"], w)
    assert ck["traces"] is None and ck["stamps"] is None


# ---------------------------------------------------- engine integration

def test_agent_drives_a_real_engine_game():
    """An NTupleAgent playing the Phase 1 engine through 200 moves: every
    move legal, every board a valid power-of-two board."""
    game = Game(seed=5)
    agent = A.NTupleAgent(None)
    moved = 0
    while moved < 200 and game.legal_moves():
        d = agent.act(game.board)
        assert d in game.legal_moves()
        game.move(d)
        vals = game.board[game.board != 0]
        assert all(v & (v - 1) == 0 for v in vals.tolist())   # powers of two
        moved += 1
    assert moved == 200 or not game.legal_moves()


def test_play_games_reproducible():
    """play_games('random', ...) is a pure function of (policy, seed_base)."""
    a = A.play_games("random", 16, 123)
    b = A.play_games("random", 16, 123)
    assert np.array_equal(a["scores"], b["scores"])
    assert np.array_equal(a["max_tiles"], b["max_tiles"])
    c = A.play_games("random", 16, 124)
    assert not np.array_equal(a["scores"], c["scores"])