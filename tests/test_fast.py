"""Phase 3 validation: the Numba fast simulator must match the Phase 1 engine.

The fast simulator (``tile2048.fast``) uses a different RNG stream and a
log2-code board representation, so the two are *not* bit-identical on spawn
streams.  What must hold — and what these tests prove — is **rule
equivalence**: for the same board and direction, both implementations agree
on the resulting board, the score gained, and legality.  Spawn *distributions*
(uniform empty cell, 2 w.p. 0.9 / 4 w.p. 0.1) are checked statistically.
"""

from __future__ import annotations

import numpy as np
import pytest

from tile2048 import fast
from tile2048.engine import Direction, Game, apply_move, DIRECTIONS

# --------------------------------------------------------------- helpers

def random_value_board(rng: np.random.Generator) -> np.ndarray:
    """A random legal-ish board: 0s and powers of two up to 2**12."""
    board = np.zeros((4, 4), dtype=np.int32)
    for r in range(4):
        for c in range(4):
            if rng.random() < 0.6:
                board[r, c] = 1 << int(rng.integers(1, 13))
    return board


# ------------------------------------------------------- rule equivalence

@pytest.mark.parametrize("direction", list(DIRECTIONS))
def test_apply_move_matches_engine(direction):
    """Same board + direction => same board, same score, same legality."""
    rng = np.random.default_rng(12345)
    buf = np.empty(16, dtype=np.int32)
    for _ in range(300):
        board = random_value_board(rng)
        ref_out, ref_gained, ref_changed = apply_move(board, direction)
        gained, changed = fast.apply_move(
            fast.values_to_codes(board), int(direction), buf
        )
        assert int(gained) == ref_gained
        assert int(changed) == int(ref_changed)
        assert fast.codes_to_values(buf).reshape(4, 4).tolist() == ref_out.tolist()


@pytest.mark.parametrize("direction", list(DIRECTIONS))
def test_docstring_examples(direction):
    """The engine's documented merge examples, checked in code space too."""
    buf = np.empty(16, dtype=np.int32)
    if direction is Direction.LEFT:
        board = np.array([[2, 2, 2, 2], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                         dtype=np.int32)
        out, g, ch = apply_move(board, direction)
        assert out[0].tolist() == [4, 4, 0, 0] and g == 8 and ch
        g2, ch2 = fast.apply_move(fast.values_to_codes(board), int(direction), buf)
        assert g2 == 8 and ch2 == 1
        assert fast.codes_to_values(buf).reshape(4, 4)[0].tolist() == [4, 4, 0, 0]

        board = np.array([[2, 2, 2, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                         dtype=np.int32)
        out, g, ch = apply_move(board, direction)
        assert out[0].tolist() == [4, 2, 0, 0] and g == 4
        g2, ch2 = fast.apply_move(fast.values_to_codes(board), int(direction), buf)
        assert g2 == 4
        assert fast.codes_to_values(buf).reshape(4, 4)[0].tolist() == [4, 2, 0, 0]


def test_merge_once_in_all_directions():
    """A line of four 2s merges once toward any edge: two 4s, never an 8."""
    buf = np.empty(16, dtype=np.int32)
    row_board = np.zeros((4, 4), dtype=np.int32)
    row_board[1, :] = 2          # four tiles along a row
    col_board = np.zeros((4, 4), dtype=np.int32)
    col_board[:, 1] = 2          # four tiles along a column
    for d in DIRECTIONS:
        # Pick the board whose tiles sit on the axis this direction merges.
        board = row_board if d in (Direction.LEFT, Direction.RIGHT) else col_board
        ref_out, ref_g, _ = apply_move(board, d)
        assert ref_g == 8
        g, ch = fast.apply_move(fast.values_to_codes(board), int(d), buf)
        assert g == ref_g and ch == 1
        vals = fast.codes_to_values(buf).reshape(4, 4)
        assert vals.tolist() == ref_out.tolist()
        assert sorted(vals[vals != 0].reshape(-1).tolist()) == [4, 4]


def test_legal_moves_matches_engine():
    rng = np.random.default_rng(999)
    buf = np.empty(4, dtype=np.int32)
    for _ in range(200):
        board = random_value_board(rng)
        ref = {int(d) for d in DIRECTIONS if apply_move(board, d)[2]}
        n = fast.legal_moves(fast.values_to_codes(board), buf)
        assert {int(buf[i]) for i in range(n)} == ref


# ------------------------------------------------------------- spawn / rng

def test_initial_board():
    """Two starting tiles, each a 2 or a 4 (engine parity)."""
    for seed in range(50):
        b, _ = fast.initial_board(fast.seed_state(seed))
        vals = fast.codes_to_values(b)
        tiles = vals[vals != 0]
        assert tiles.size == 2
        assert set(tiles.tolist()) <= {2, 4}


def test_spawn_distribution():
    """Spawned values: ~90% twos; cells: roughly uniform over empties."""
    rng = np.random.default_rng(7)
    counts = {i: 0 for i in range(16)}
    twos = 0
    total = 0
    state = np.uint64(0x12345678)
    for _ in range(20000):
        board = np.zeros(16, dtype=np.int32)
        board[0] = 1
        board[5] = 2
        board[10] = 3
        out = np.empty(16, dtype=np.int32)
        state = fast.spawn(board, state, out)
        placed = None
        for i in range(16):
            if out[i] != board[i]:
                assert placed is None  # exactly one cell changed
                placed = i
        assert placed is not None
        counts[placed] += 1
        total += 1
        twos += out[placed] == 1
    frac = twos / total
    assert 0.85 < frac < 0.95
    # Uniform over the 13 empty cells (indices 1..15 except 0,5,10).
    empty = [i for i in range(16) if i not in (0, 5, 10)]
    for i in empty:
        assert 0.04 < counts[i] / total < 0.12


def test_determinism():
    """Same seed => identical game, step for step."""
    a = fast.play_random_game(fast.seed_state(42))
    b = fast.play_random_game(fast.seed_state(42))
    assert a == b
    # Different seeds almost surely diverge somewhere in 100 games.
    steps = {fast.play_random_game(fast.seed_state(s))[1] for s in range(100)}
    assert len(steps) > 50


def test_game_terminates_and_is_valid():
    """Random games end on a stuck board; every intermediate board is valid."""
    score, steps, max_tile = fast.random_game(123)
    assert steps > 0
    assert score >= 0
    assert max_tile <= 1 << fast.MAX_CODE  # 2**17, the clamp ceiling
    # Reproduce the game and check every board along the way.
    board, state = fast.initial_board(fast.seed_state(123))
    tmp = np.empty(16, dtype=np.int32)
    legal = np.empty(4, dtype=np.int32)
    seen = 0
    while True:
        vals = fast.codes_to_values(board)
        assert set(vals.reshape(-1).tolist()) <= {1 << k for k in range(fast.MAX_CODE + 1)} | {0}
        n = fast.legal_moves(board, legal)
        if n == 0:
            break
        seen += 1
        val, state = fast.splitmix64(state)
        d = legal[int(val % n)]
        g, ch = fast.apply_move(board, d, tmp)
        assert g >= 0 and ch == 1
        state = fast.spawn(tmp, state, tmp)
        board = tmp
    assert seen == steps


# ------------------------------------------------------------- conversions

def test_code_conversions_roundtrip():
    rng = np.random.default_rng(3)
    for _ in range(100):
        board = random_value_board(rng)
        codes = fast.values_to_codes(board)
        assert codes.dtype == np.int32 and codes.shape == (16,)
        assert fast.codes_to_values(codes).reshape(4, 4).tolist() == board.tolist()


def test_engine_game_parity_on_identical_moves():
    """The engine and the fast sim agree move-for-move when *moves are forced*.

    Spawn streams differ, but if we feed both the same board and the same
    direction at every step (ignoring spawns), the boards must stay identical.
    This is the strongest practical parity check.
    """
    rng = np.random.default_rng(2024)
    game = Game(seed=1)
    buf = np.empty(16, dtype=np.int32)
    codes = fast.values_to_codes(game.board)
    for _ in range(500):
        moves = game.legal_moves()
        if not moves:
            break
        d = moves[int(rng.integers(len(moves)))]
        ref_out, _, _ = apply_move(game.board, d)
        g_fast, ch_fast = fast.apply_move(codes, int(d), buf)
        assert fast.codes_to_values(buf).reshape(4, 4).tolist() == ref_out.tolist()
        # Advance both engines with the same *forced* board (no spawns):
        codes = buf.copy()
        game.board = ref_out.copy()
