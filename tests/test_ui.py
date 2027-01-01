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

from tile2048.engine import Direction, DIRECTIONS, apply_move
from tile2048.ui import GameUI, plan_move, load_best, save_best, tile_style, ANIM_TOTAL_MS


def make_ui(tmp_path, seed=0, agent=None):
    """A GameUI with a fake clock (list of one int, in ms)."""
    ui = GameUI(seed=seed, best_path=str(tmp_path / "best.json"), agent=agent)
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


# ------------------------------------------------------------- phase 4: AI

class FakeAgent:
    """Duck-typed stand-in for a real agent (UI must not import agents.py).

    Plays the first legal move and reports fixed decreasing values so the
    hint renderer always has a unique best option.
    """

    def act(self, board):
        for d in DIRECTIONS:
            if apply_move(board, d)[2]:
                return d
        raise AssertionError("agent consulted on a finished board")

    def option_values(self, board):
        dirs = [d for d in DIRECTIONS if apply_move(board, d)[2]]
        return (np.array(dirs, dtype=np.int64),
                np.array([10.0, 5.0, 3.0, 1.0][:len(dirs)]))


def test_hint_button_only_with_agent(tmp_path):
    ui, _ = make_ui(tmp_path)
    assert [b.label for b in ui._layout().buttons] == ["Undo", "New Game"]
    ui2, _ = make_ui(tmp_path, agent=FakeAgent())
    assert [b.label for b in ui2._layout().buttons] == ["Undo", "Hint", "New Game"]
    # the row still spans the full board width
    lay = ui2._layout()
    x0, _, size, _ = lay.board
    assert lay.buttons[-1].rect[0] + lay.buttons[-1].rect[2] == x0 + size


def test_hint_lifecycle(tmp_path):
    ui, clock = make_ui(tmp_path, seed=71, agent=FakeAgent())
    ui.show_hint()
    assert ui._hint is not None
    dirs, vals = ui._hint
    assert len(dirs) == len(vals) >= 1
    assert ui.try_move(ui._agent.act(ui._game.board))  # a move clears the hint
    assert ui._hint is None
    ui.show_hint()
    assert ui._hint is not None
    assert ui.undo()  # undoing makes the hint stale too
    assert ui._hint is None


def test_watch_step_is_speed_gated(tmp_path):
    ui, clock = make_ui(tmp_path, seed=73, agent=FakeAgent())
    assert ui.toggle_watch()
    board0 = ui._game.board.copy()
    assert ui.ai_step()  # due immediately at t = 0
    assert not np.array_equal(ui._game.board, board0)
    assert ui.ai_step() is False  # 8 moves/s -> next move due 125 ms later
    clock[0] += 125
    assert ui.ai_step()
    assert len(ui._undo_stack) == 2


def test_watch_pause_and_manual_step(tmp_path):
    ui, clock = make_ui(tmp_path, seed=74, agent=FakeAgent())
    ui.toggle_watch()
    assert ui.toggle_pause()
    assert ui.ai_step() is False  # paused: the loop must not move
    assert ui.step_watch()  # but "." still steps once while paused
    assert not ui.toggle_pause()
    clock[0] += 125
    assert ui.ai_step()


def test_watch_autostops_on_game_over(tmp_path):
    ui, clock = make_ui(tmp_path, seed=75, agent=FakeAgent())
    ui._game.board[:] = np.array([[2, 4, 2, 4], [4, 2, 4, 2],
                                  [2, 4, 2, 4], [4, 2, 4, 2]], dtype=np.int32)
    ui.toggle_watch()
    assert ui.ai_step() is False
    assert ui._watch is False  # stopped by itself, no agent call was made


def test_watch_deterministic_replay(tmp_path):
    """Same seed + same agent => the watched game is identical."""

    def play_one():
        ui, clock = make_ui(tmp_path, seed=76, agent=FakeAgent())
        ui.toggle_watch()
        for _ in range(20):
            clock[0] += 1000
            ui.ai_step()
        return ui._game

    a, b = play_one(), play_one()
    np.testing.assert_array_equal(a.board, b.board)
    assert a.score == b.score


def test_speed_clamped(tmp_path):
    ui, _ = make_ui(tmp_path, agent=FakeAgent())
    assert ui.set_watch_speed(0) == 1
    assert ui.set_watch_speed(999) == 60
    assert ui.adjust_speed(-1) == 59
    assert ui.adjust_speed(100) == 60


def test_ai_keys_are_noops_without_agent(tmp_path):
    ui, _ = make_ui(tmp_path)
    assert ui.toggle_watch() is False
    assert ui.show_hint() is None
    assert ui.ai_step() is False
    assert ui.step_watch() is False


def test_watch_keys_route(tmp_path):
    import pygame
    ui, clock = make_ui(tmp_path, seed=77, agent=FakeAgent())
    ui._handle_key(pygame.K_t)
    assert ui._watch
    ui._handle_key(pygame.K_SPACE)
    assert ui._watch_paused
    ui._handle_key(pygame.K_p)  # P also toggles pause
    assert not ui._watch_paused
    ui._handle_key(pygame.K_MINUS)
    assert ui._watch_speed == 7
    ui._handle_key(pygame.K_EQUALS)
    assert ui._watch_speed == 8
    board0 = ui._game.board.copy()
    ui._handle_key(pygame.K_PERIOD)  # one manual step
    assert not np.array_equal(ui._game.board, board0)
    ui._handle_key(pygame.K_h)  # hint key
    assert ui._hint is not None


# ------------------------------------------------- clicks & help strip fit

def button_center(button):
    """pygame center point of a layout button (rects are plain tuples)."""
    import pygame
    return pygame.Rect(*button.rect).center


def ensure_fonts():
    """Init pygame's font subsystem (headless tests skip ``_setup()``)."""
    import pygame
    pygame.font.init()


def test_click_main_row_buttons(tmp_path):
    """Regression: clicking the button row used to raise AttributeError."""
    ui, clock = make_ui(tmp_path, seed=81)
    d = first_legal(ui._game)
    clock[0] += ANIM_TOTAL_MS
    assert ui.try_move(d)
    clock[0] += ANIM_TOTAL_MS
    lay = ui._layout()
    ui._mouse = button_center(next(b for b in lay.buttons
                                   if b.action == "undo"))
    ui._handle_click()
    assert len(ui._undo_stack) == 0  # the Undo button fired
    ui._mouse = button_center(next(b for b in lay.buttons
                                   if b.action == "new"))
    ui._handle_click()
    assert ui._game.score == 0  # New Game fired


def test_click_hint_button(tmp_path):
    ui, _ = make_ui(tmp_path, seed=82, agent=FakeAgent())
    ui._mouse = button_center(next(b for b in ui._layout().buttons
                                   if b.action == "hint"))
    ui._handle_click()
    assert ui._hint is not None


def test_overlay_button_click_works(tmp_path):
    """Overlay buttons sit on the board and win the click test."""
    ui, clock = make_ui(tmp_path, seed=83)
    d = first_legal(ui._game)
    clock[0] += ANIM_TOTAL_MS
    assert ui.try_move(d)
    clock[0] += ANIM_TOTAL_MS  # animation done -> overlay shows
    ui._game.board[:] = np.array([[2, 4, 2, 4], [4, 2, 4, 2],
                                  [2, 4, 2, 4], [4, 2, 4, 2]], dtype=np.int32)
    assert ui.show_game_over()
    ui._mouse = button_center(ui._overlay_buttons(ui._layout())[0])  # Undo
    ui._handle_click()
    assert len(ui._undo_stack) == 0  # the overlay's Undo fired


def test_help_strip_stays_on_screen(tmp_path):
    """The help band lives fully inside the window (no display => 640x760)."""
    ui, _ = make_ui(tmp_path, agent=FakeAgent())
    lay = ui._layout()
    x, y, w, h = lay.help_rect
    assert x >= 0 and y >= 0
    assert x + w <= lay.w and y + h <= lay.h
    assert lay.board[1] + lay.board[3] <= y  # board sits above the band


def test_help_variants_fit_help_rect(tmp_path):
    """Every bottom-strip string wraps into <= 2 lines inside the band.

    Regression: long key lists used to render as one centred line wider
    than the window, running off-screen at the default 640x760 size.
    """
    ensure_fonts()
    ui, _ = make_ui(tmp_path, agent=FakeAgent())
    lay = ui._layout()
    w, h = lay.help_rect[2], lay.help_rect[3]
    base_fs = max(12, int(lay.cell * 0.30))
    other, _ = make_ui(tmp_path)  # no-agent variant
    for text in (ui._help_text(), other._help_text(),
                 "watch AI · 60 moves/s · Space/P pause · . step · -/= speed · T stop"):
        font, lines = ui._fit_help_lines(text, lay, base_fs)
        assert 1 <= len(lines) <= 2
        assert all(font.size(ln)[0] <= w for ln in lines)
        assert len(lines) * font.get_height() <= h


def test_wrap_lines_keeps_units_intact(tmp_path):
    """Wrapping never splits a 'key action' unit across lines."""
    ensure_fonts()
    ui, _ = make_ui(tmp_path)
    font = ui._font(14)
    lines = ui._wrap_lines(
        "Arrows / WASD move · U undo · N new game · Esc quit", font, 300)
    assert len(lines) <= 2
    assert all(font.size(ln)[0] <= 300 for ln in lines)
    assert any("N new game" in ln for ln in lines)


def test_hint_line_fits_at_minimum_font(tmp_path):
    """A 4-option hint at the shrink floor fits the default strip.

    Pins the guarantee _draw_hint's shrink loop relies on: the loop can
    always succeed before running out of font sizes.
    """
    ensure_fonts()
    ui, _ = make_ui(tmp_path, agent=FakeAgent())
    lay = ui._layout()
    bold = ui._font(10, bold=True)  # bold is the widest variant
    segs = ["Hint: "] + [f"{n} 1234567.89 ●"
                         for n in ("UP", "DOWN", "LEFT", "RIGHT")]
    total = sum(bold.size(s)[0] for s in segs) + max(8, lay.gap) * 3
    assert total <= lay.help_rect[2]