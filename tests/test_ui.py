"""Phase 2 UI tests.

Headless: the dummy SDL video driver lets us build and drive ``GameUI``
without a window (``run()``/``_setup()`` are not exercised here; frame
rendering is covered by ``tools/ui_smoke.py``).  A fake animation clock
keeps the tests deterministic and instant.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pytest

from tile2048.engine import Direction, apply_move
from tile2048.ui import GameUI, plan_move, load_best, save_best, tile_style, ANIM_TOTAL_MS


def make_ui(tmp_path, seed=0):
    """A GameUI with a fake clock (list of one int, in ms)."""
    ui = GameUI(seed=seed, best_path=str(tmp_path / "best.json"))
    clock = [0]
    ui._now = lambda: clock[0]
    return ui, clock


def rebuild_board(slides, merges):
    """Reconstruct the post-move board from a plan (tests the invariant)."""
    board = np.zeros((4, 4), dtype=np.int32)
    for (src, dst, v) in slides:
        board[dst] = merges.get(dst, v)
    return board


def first_legal(game):
    moves = game.legal_moves()
    return moves[0] if moves else None


# ------------------------------------------------------------- move planning

def test_plan_matches_engine_spec_example():
    board = np.array([[2, 2, 2, 2], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                     dtype=np.int32)
    slides, merges = plan_move(board, Direction.LEFT)
    assert merges == {(0, 0): 4, (0, 1): 4}
    assert len(slides) == 4  # every tile has a destination
    np.testing.assert_array_equal(rebuild_board(slides, merges),
                                  apply_move(board, Direction.LEFT)[0])


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("direction", [Direction.UP, Direction.RIGHT,
                                       Direction.DOWN, Direction.LEFT])
def test_plan_move_invariants(seed, direction):
    rng = np.random.default_rng(seed)
    board = rng.choice([0, 0, 2, 2, 4, 8, 16, 32, 64], size=(4, 4))
    slides, merges = plan_move(board, direction)
    nonzero = int(np.count_nonzero(board))
    assert len(slides) == nonzero  # one entry per tile, none invented
    # destinations of non-merged slides are tile positions in the result
    expected = apply_move(board, direction)[0]
    np.testing.assert_array_equal(rebuild_board(slides, merges), expected)
    # merged cells received exactly two equal source tiles summing to val
    for dst, val in merges.items():
        sources = [v for (_src, d2, v) in slides if d2 == dst]
        assert len(sources) == 2 and sources[0] == sources[1]
        assert sources[0] + sources[1] == val


def test_plan_sources_are_the_tiles():
    board = np.zeros((4, 4), dtype=np.int32)
    board[0, 0] = 2
    board[0, 1] = 2
    board[3, 2] = 8
    slides, merges = plan_move(board, Direction.LEFT)
    sources = sorted(src for src, _, _ in slides)
    assert sources == [(0, 0), (0, 1), (3, 2)]
    assert merges == {(0, 0): 4}


# ------------------------------------------------------------- move handling

def test_try_move_updates_everything(tmp_path):
    ui, clock = make_ui(tmp_path, seed=11)
    d = first_legal(ui._game)
    assert ui.try_move(d)
    assert ui._anim is not None
    assert len(ui._undo_stack) == 1
    assert ui._game.score > 0
    assert load_best(ui.best_path) == ui.best  # best score hit the file


def test_illegal_move_is_a_noop(tmp_path):
    ui, clock = make_ui(tmp_path, seed=11)
    # Full, distinct-value row on top: LEFT/RIGHT/UP cannot change it, DOWN can.
    ui._game.board[:] = np.array([[2, 4, 8, 16], [0, 0, 0, 0],
                                  [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int32)
    board_before = ui._game.board.copy()
    score_before = ui._game.score
    for d in (Direction.LEFT, Direction.RIGHT, Direction.UP):
        assert ui.try_move(d) is False
        assert ui._anim is None
        assert len(ui._undo_stack) == 0
    np.testing.assert_array_equal(ui._game.board, board_before)
    assert ui._game.score == score_before
    assert ui.try_move(Direction.DOWN) is True


def test_animation_blocks_input_until_done(tmp_path):
    ui, clock = make_ui(tmp_path, seed=11)
    d = first_legal(ui._game)
    assert ui.try_move(d)
    assert ui.try_move(d) is False  # still animating
    clock[0] += ANIM_TOTAL_MS
    assert ui.anim_done()
    # the spawn may have made *d* illegal — re-ask the engine
    d2 = first_legal(ui._game)
    assert d2 is not None
    assert ui.try_move(d2)


# ----------------------------------------------------------------------- undo

def test_undo_restores_exact_state(tmp_path):
    ui, clock = make_ui(tmp_path, seed=21)
    start = ui._game.snapshot()
    played = 0
    for _ in range(12):
        d = first_legal(ui._game)
        if d is None:
            break
        clock[0] += 300
        if ui.try_move(d):
            played += 1
    assert played == 12
    for _ in range(played):
        assert ui.undo()
    assert not ui.undo()  # stack empty
    np.testing.assert_array_equal(ui._game.board, start["board"])
    assert ui._game.score == start["score"]
    assert ui._game.won == start["won"]


def test_undo_keeps_rng_stream_replayable(tmp_path):
    """Undo must restore the RNG stream: replaying after undo == never undoing."""
    ui, clock = make_ui(tmp_path, seed=31)
    ref = GameUI(seed=31, best_path=str(tmp_path / "ref.json"))
    ref._now = ui._now
    moves = []
    for _ in range(10):
        d = first_legal(ui._game)
        if d is None:
            break
        moves.append(d)
        clock[0] += ANIM_TOTAL_MS
        assert ui.try_move(d)
    assert len(moves) == 10
    for _ in range(len(moves)):
        assert ui.undo()
    # Replay the same moves on ui (post-undo) and on ref (no undo): they must
    # agree board-for-board and score-for-score, spawn for spawn.
    ref_game = ref._game
    for d in moves:
        clock[0] += ANIM_TOTAL_MS
        assert ui.try_move(d)
        assert ref.try_move(d)
        np.testing.assert_array_equal(ui._game.board, ref_game.board)
        assert ui._game.score == ref_game.score


# --------------------------------------------------------------- best scores

def test_best_file_roundtrip(tmp_path):
    p = str(tmp_path / "best.json")
    assert load_best(p) == 0  # missing file
    save_best(p, 12345)
    assert load_best(p) == 12345
    with open(p, "w") as fh:
        fh.write("{not json")
    assert load_best(p) == 0  # corrupt file degrades gracefully


def test_best_never_decreases(tmp_path):
    p = str(tmp_path / "best.json")
    save_best(p, 5000)  # a stored best above anything 20 moves can reach
    ui, clock = make_ui(tmp_path, seed=41)  # loads best=5000 from the file
    assert ui.best == 5000
    for _ in range(20):
        d = first_legal(ui._game)
        if d is None:
            break
        clock[0] += ANIM_TOTAL_MS
        ui.try_move(d)
    assert ui.best == 5000  # scores below the stored best don't lower it
    assert load_best(p) == 5000


# ---------------------------------------------------------- win / game over

def test_win_banner_and_keep_going(tmp_path):
    ui, clock = make_ui(tmp_path, seed=51)
    ui._game.board[:] = np.array([[1024, 1024, 0, 0], [0, 0, 0, 0],
                                  [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int32)
    assert ui.try_move(Direction.LEFT)
    assert ui._game.won
    assert not ui.show_win_overlay()  # animating first
    clock[0] += 300
    assert ui.show_win_overlay()
    ui.keep_going()
    assert not ui.show_win_overlay()  # dismissed, game continues
    assert ui._game.won  # the flag itself is sticky


def test_game_over_screen(tmp_path):
    ui, clock = make_ui(tmp_path, seed=61)
    ui._game.board[:] = np.array([[2, 4, 2, 4], [4, 2, 4, 2],
                                  [2, 4, 2, 4], [4, 2, 4, 2]], dtype=np.int32)
    assert ui._game.is_game_over()
    assert ui.show_game_over()
    assert ui._overlay_buttons(ui._layout())  # Undo / New Game offered


def test_palette_covers_all_tiles():
    for v in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
        bg, fg = tile_style(v)
        assert len(bg) == 3 and len(fg) == 3
    assert tile_style(4096)[0] == tile_style(8192)[0]  # super tiles share a color