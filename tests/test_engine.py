"""Unit tests for tile2048.engine — the Phase 1 game rules.

Focus areas (per the project spec):
* merge edge cases in all four directions,
* merge-once-per-move semantics resolving from the side moved toward,
* score = sum of merged tile values,
* spawn rules (90% two / 10% four, only after a real move),
* game-over detection,
* seedable RNG reproducibility,
* afterstate exposure,
* snapshot/restore (undo) fidelity.
"""

import numpy as np
import pytest

from tile2048.engine import (
    BOARD_SIZE,
    DIRECTIONS,
    Direction,
    Game,
    apply_move,
    slide_row_left,
)

# ---------------------------------------------------------------------- helpers

def board(rows):
    """Build a 4x4 board from a list of 4-value rows (0 = empty)."""
    return np.array(rows, dtype=np.int32)


def rows_of(b):
    return [list(map(int, b[r])) for r in range(BOARD_SIZE)]


# ------------------------------------------------------------- slide_row_left

def test_slide_row_left_basic():
    row, gained = slide_row_left(np.array([2, 2, 0, 0]))
    assert row.tolist() == [4, 0, 0, 0]
    assert gained == 4


def test_slide_row_left_spec_example_full():
    # [2, 2, 2, 2] -> [4, 4, 0, 0]
    row, gained = slide_row_left(np.array([2, 2, 2, 2]))
    assert row.tolist() == [4, 4, 0, 0]
    assert gained == 8


def test_slide_row_left_spec_example_partial():
    # [2, 2, 2, 0] -> [4, 2, 0, 0]
    row, gained = slide_row_left(np.array([2, 2, 2, 0]))
    assert row.tolist() == [4, 2, 0, 0]
    assert gained == 4


def test_slide_row_left_no_merge_when_not_adjacent():
    row, gained = slide_row_left(np.array([2, 0, 4, 0]))
    assert row.tolist() == [2, 4, 0, 0]
    assert gained == 0


def test_slide_row_left_no_double_merge():
    # [4, 4, 8, 0]: the two 4s merge into 8, but that 8 must NOT merge
    # with the existing 8 in the same move.
    row, gained = slide_row_left(np.array([4, 4, 8, 0]))
    assert row.tolist() == [8, 8, 0, 0]
    assert gained == 8


def test_slide_row_left_empty_and_full_rows():
    row, gained = slide_row_left(np.array([0, 0, 0, 0]))
    assert row.tolist() == [0, 0, 0, 0]
    assert gained == 0
    row, gained = slide_row_left(np.array([2, 4, 8, 16]))
    assert row.tolist() == [2, 4, 8, 16]
    assert gained == 0


# --------------------------------------------------------- apply_move: LEFT

def test_move_left_merges_toward_left():
    b = board([[0, 2, 2, 0],
              [2, 0, 0, 2],
              [4, 4, 0, 0],
              [0, 0, 0, 0]])
    out, gained, changed = apply_move(b, Direction.LEFT)
    assert rows_of(out) == [[4, 0, 0, 0],
                            [4, 0, 0, 0],
                            [8, 0, 0, 0],
                            [0, 0, 0, 0]]
    assert gained == 4 + 4 + 8
    assert changed


def test_move_left_is_stable():
    b = board([[2, 4, 8, 16],
              [32, 64, 128, 256],
              [512, 1024, 2, 4],
              [8, 16, 32, 64]])
    out, gained, changed = apply_move(b, Direction.LEFT)
    assert not changed
    assert gained == 0
    assert np.array_equal(out, b)


# -------------------------------------------------------- apply_move: RIGHT

def test_move_right_merges_toward_right():
    b = board([[0, 2, 2, 0],
              [2, 0, 0, 2],
              [0, 0, 4, 4],
              [0, 0, 0, 0]])
    out, gained, changed = apply_move(b, Direction.RIGHT)
    assert rows_of(out) == [[0, 0, 0, 4],
                            [0, 0, 0, 4],
                            [0, 0, 0, 8],
                            [0, 0, 0, 0]]
    assert gained == 4 + 4 + 8
    assert changed


def test_move_right_spec_example():
    # [2, 2, 2, 0] moving right -> [0, 0, 2, 4]
    b = board([[2, 2, 2, 0],
              [0, 0, 0, 0],
              [0, 0, 0, 0],
              [0, 0, 0, 0]])
    out, gained, changed = apply_move(b, Direction.RIGHT)
    assert out[0].tolist() == [0, 0, 2, 4]
    assert gained == 4
    assert changed


# ----------------------------------------------------------- apply_move: UP

def test_move_up_merges_toward_top():
    b = board([[2, 0, 4, 0],
              [2, 0, 4, 0],
              [0, 0, 0, 0],
              [0, 0, 0, 0]])
    out, gained, changed = apply_move(b, Direction.UP)
    assert rows_of(out) == [[4, 0, 8, 0],
                            [0, 0, 0, 0],
                            [0, 0, 0, 0],
                            [0, 0, 0, 0]]
    assert gained == 4 + 8
    assert changed


def test_move_up_spec_example():
    # column [2, 2, 2, 0] moving up -> [4, 2, 0, 0]
    b = board([[2, 0, 0, 0],
              [2, 0, 0, 0],
              [2, 0, 0, 0],
              [0, 0, 0, 0]])
    out, gained, changed = apply_move(b, Direction.UP)
    assert rows_of(out) == [[4, 0, 0, 0],
                            [2, 0, 0, 0],
                            [0, 0, 0, 0],
                            [0, 0, 0, 0]]
    assert gained == 4
    assert changed


# --------------------------------------------------------- apply_move: DOWN

def test_move_down_merges_toward_bottom():
    b = board([[0, 0, 0, 0],
              [0, 0, 0, 0],
              [2, 0, 4, 0],
              [2, 0, 4, 0]])
    out, gained, changed = apply_move(b, Direction.DOWN)
    assert rows_of(out) == [[0, 0, 0, 0],
                            [0, 0, 0, 0],
                            [0, 0, 0, 0],
                            [4, 0, 8, 0]]
    assert gained == 4 + 8
    assert changed


def test_move_down_spec_example():
    # column [2, 2, 2, 0] moving down -> [0, 0, 2, 4]
    b = board([[2, 0, 0, 0],
              [2, 0, 0, 0],
              [2, 0, 0, 0],
              [0, 0, 0, 0]])
    out, gained, changed = apply_move(b, Direction.DOWN)
    assert rows_of(out) == [[0, 0, 0, 0],
                            [0, 0, 0, 0],
                            [2, 0, 0, 0],
                            [4, 0, 0, 0]]
    assert gained == 4
    assert changed


# ------------------------------------------- merge-once / direction semantics

def test_merge_once_per_move_in_every_direction():
    # A full row of 2s must produce exactly two merges, never a chain.
    for direction, expected_row in [
        (Direction.LEFT, [4, 4, 0, 0]),
        (Direction.RIGHT, [0, 0, 4, 4]),
    ]:
        b = np.zeros((4, 4), dtype=np.int32)
        b[0] = 2
        out, gained, _ = apply_move(b, direction)
        assert out[0].tolist() == expected_row
        assert gained == 8

    for direction, expected_col in [
        (Direction.UP, [4, 4, 0, 0]),
        (Direction.DOWN, [0, 0, 4, 4]),
    ]:
        b = np.zeros((4, 4), dtype=np.int32)
        b[:, 0] = 2
        out, gained, _ = apply_move(b, direction)
        assert out[:, 0].tolist() == expected_col
        assert gained == 8


def test_apply_move_does_not_mutate_input():
    b = board([[2, 2, 0, 0],
              [0, 0, 0, 0],
              [0, 0, 0, 0],
              [0, 0, 0, 0]])
    snapshot = b.copy()
    apply_move(b, Direction.LEFT)
    assert np.array_equal(b, snapshot)


# ------------------------------------------------------------------ Game class

def test_game_starts_with_two_tiles():
    g = Game(seed=0)
    tiles = g.board[g.board != 0]
    assert tiles.shape == (2,)
    assert set(tiles.tolist()) <= {2, 4}


def test_game_reset_reseeds():
    g = Game(seed=42)
    first = g.board.copy()
    g.reset(seed=42)
    assert np.array_equal(first, g.board)
    assert g.score == 0


def test_score_is_sum_of_merged_tiles():
    g = Game(seed=1)
    g.board[:] = 0
    g.board[0, 0] = 2
    g.board[0, 1] = 2
    g.board[1, 0] = 4
    g.board[1, 1] = 4
    g.board[2, 0] = 8
    g.board[2, 1] = 8
    # No spawn bookkeeping needed for the score check:
    before = g.score
    g.move(Direction.LEFT)
    assert g.score - before == 4 + 8 + 16


def test_spawn_only_after_a_real_move():
    g = Game(seed=7)
    # Full board with no possible merges -> every move is illegal.
    g.board[:] = board([[2, 4, 2, 4],
                        [4, 2, 4, 2],
                        [2, 4, 2, 4],
                        [4, 2, 4, 2]])
    occupied = int((g.board != 0).sum())
    for d in DIRECTIONS:
        res = g.move(d)
        assert not res.changed
        assert res.spawn is None
    assert int((g.board != 0).sum()) == occupied  # nothing spawned
    assert g.is_game_over()


def test_spawn_probability_is_roughly_90_10():
    g = Game(seed=123)
    twos = fours = 0
    n = 4000
    for _ in range(n):
        g.board[:] = 0
        g.board[0, 1] = 2  # single tile, one step from the left edge
        res = g.move(Direction.LEFT)  # slides => changed => exactly one spawn
        assert res.changed
        assert res.spawn is not None
        v = res.spawn[2]
        if v == 2:
            twos += 1
        else:
            assert v == 4
            fours += 1
    assert twos + fours == n
    # 10% of 4000 => 400 fours, sd ~19; wide band keeps this robust.
    assert 300 <= fours <= 500


def test_spawn_lands_on_empty_cell_only():
    g = Game(seed=99)
    for _ in range(200):
        moves = g.legal_moves()
        if not moves:
            break
        res = g.move(moves[0])
        assert res.spawn is not None
        r, c, v = res.spawn
        assert res.board_after_move[r, c] == 0  # cell was empty pre-spawn
        assert v in (2, 4)
        assert g.board[r, c] == v               # spawn really landed there


def test_seed_reproducibility():
    def play(seed):
        g = Game(seed=seed)
        trace = [g.board.copy()]
        rng = np.random.default_rng(seed + 999)  # move chooser, separate stream
        for _ in range(60):
            moves = g.legal_moves()
            if not moves:
                break
            g.move(moves[int(rng.integers(len(moves)))])
            trace.append(g.board.copy())
        return g.score, trace

    score_a, trace_a = play(2024)
    score_b, trace_b = play(2024)
    assert score_a == score_b
    assert len(trace_a) == len(trace_b)
    for ta, tb in zip(trace_a, trace_b):
        assert np.array_equal(ta, tb)

    # Different seeds should (with overwhelming probability) diverge.
    score_c, _ = play(2025)
    assert score_c != score_a


def test_afterstate_is_board_before_spawn():
    g = Game(seed=5)
    d = g.legal_moves()[0]
    before = g.board.copy()
    score_before = g.score
    after_state, gained = g.afterstate(d)
    # The query itself must not mutate board, score, or RNG:
    assert np.array_equal(g.board, before)
    assert g.score == score_before
    # Repeating the query gives the same answer:
    after_state2, gained2 = g.afterstate(d)
    assert np.array_equal(after_state2, after_state)
    assert gained2 == gained
    # Playing the move: the pre-spawn board equals the afterstate, and the
    # final board has exactly one more tile (the spawn).
    res = g.move(d)
    assert res.changed
    assert np.array_equal(res.board_after_move, after_state)
    assert int((g.board != 0).sum()) == int((after_state != 0).sum()) + 1
    assert g.score == score_before + gained


def test_win_flag_is_sticky_and_game_continues():
    g = Game(seed=3)
    g.board[:] = 0
    g.board[0, 0] = 1024
    g.board[0, 1] = 1024
    assert not g.won
    res = g.move(Direction.LEFT)
    assert res.changed
    assert g.won
    assert g.max_tile() == 2048
    # Game must still be playable after winning.
    moves = g.legal_moves()
    assert moves  # board is nearly empty; some move exists


def test_game_over_detection():
    g = Game(seed=11)
    g.board[:] = board([[2, 4, 2, 4],
                        [4, 2, 4, 2],
                        [2, 4, 2, 4],
                        [4, 2, 4, 2]])
    assert g.is_game_over()
    assert g.legal_moves() == []


def test_legal_moves_order():
    g = Game(seed=13)
    g.board[:] = board([[2, 0, 0, 0],
                        [0, 0, 0, 0],
                        [0, 0, 0, 0],
                        [0, 0, 0, 0]])
    # Only LEFT/UP are impossible? Check: single 2 at (0,0).
    # LEFT: stable. UP: stable. RIGHT: moves. DOWN: moves.
    assert g.legal_moves() == [Direction.RIGHT, Direction.DOWN]


# ------------------------------------------------------- snapshot / undo path

def test_snapshot_restore_roundtrip():
    g = Game(seed=21)
    snap = g.snapshot()
    board_before = g.board.copy()
    score_before = g.score
    moves = g.legal_moves()
    if moves:
        g.move(moves[0])
    g.restore(snap)
    assert np.array_equal(g.board, board_before)
    assert g.score == score_before
    assert g.won == snap["won"]


def test_restore_replays_identical_spawn():
    """Undo must be exact: after restore, the next move spawns the same tile."""
    g = Game(seed=33)
    snap = g.snapshot()
    moves = g.legal_moves()
    d = moves[0]
    res1 = g.move(d)
    first_board = g.board.copy()
    first_spawn = res1.spawn

    g.restore(snap)
    res2 = g.move(d)
    assert np.array_equal(g.board, first_board)
    assert res2.spawn == first_spawn
    assert g.score == res1.gained + snap["score"]


def test_clone_is_independent():
    g = Game(seed=55)
    c1 = g.clone()
    c2 = g.clone()
    assert np.array_equal(c1.board, c2.board)
    assert c1.score == c2.score == g.score
    res = g.move(g.legal_moves()[0])
    # The clone must be unaffected by moves played on the original:
    assert np.array_equal(c1.board, c2.board)
    assert c1.score == g.score - res.gained
    # And the clone keeps playing from its own (copied) RNG stream:
    c1.move(c1.legal_moves()[0])
    assert c1.score != c2.score or not np.array_equal(c1.board, c2.board)
