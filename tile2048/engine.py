"""Core 2048 game engine.

Pure game logic with **no UI dependencies** (Phase 1 of the project).  The
pygame UI (Phase 2) and the learning agents (Phase 3) both build on this
module, so the game rules live in exactly one place.

Rules implemented (the classic 2048 ruleset):

* 4x4 board of tiles whose values are powers of two; ``0`` means empty.
* A move slides every tile as far as possible in the move direction and
  merges tiles head-on.  Merges resolve **from the side the tiles move
  toward**, and each tile merges **at most once per move**:

      [2, 2, 2, 2]  moving left -> [4, 4, 0, 0]   (score +8)
      [2, 2, 2, 0]  moving left -> [4, 2, 0, 0]   (score +4)

* Score gained by a move = sum of the values of the tiles created by merges.
* After a move that **changed** the board, one random tile spawns in a
  random empty cell: a ``2`` with probability 0.9, a ``4`` with 0.1.
  Invalid moves (board unchanged) never spawn.
* The game is over when no direction changes the board.
* A ``2048`` tile triggers the win flag, but the game keeps going.

Reproducibility: every :class:`Game` owns a :class:`numpy.random.Generator`
created from an optional seed.  Same seed + same move sequence => identical
game, spawns included.  :meth:`Game.snapshot` / :meth:`Game.restore` capture
and restore the RNG state as well, which keeps *undo* replayable.

Board mutation contract
-----------------------
:meth:`Game.move` **replaces** ``game.board`` with a fresh array instead of
editing it in place.  Code that held a reference to the old board (e.g. the
UI, for slide animations) keeps seeing the pre-move board untouched.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Tuple

import numpy as np

BOARD_SIZE = 4
WIN_TILE = 2048
SPAWN_PROB_SMALL = 0.9  # P(spawned tile is a 2); the rest spawn as 4

class Direction(IntEnum):
    """Move directions.  Integer-valued so agents can index arrays with them."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


#: Canonical iteration order for moves (UI, agents, tests all agree on this).
DIRECTIONS = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)

Spawn = Tuple[int, int, int]  # (row, col, value)


@dataclass(frozen=True)
class MoveResult:
    """Outcome of :meth:`Game.move`.

    Attributes
    ----------
    changed:
        ``True`` if the move was legal (the board changed).
    gained:
        Score added by merges during this move.
    board_after_move:
        Board right after sliding/merging but **before** the spawn.  This is
        a private copy: mutating it (or spawning on it) never affects the
        game.  The UI uses it to animate merges before the new tile appears.
    spawn:
        ``(row, col, value)`` of the tile spawned after this move, or
        ``None`` if the move was illegal.
    """

    changed: bool
    gained: int
    board_after_move: np.ndarray
    spawn: Optional[Spawn]


def slide_row_left(row: np.ndarray) -> Tuple[np.ndarray, int]:
    """Slide and merge a single row toward its left edge.

    Returns ``(new_row, score_gained)``.  Tiles merge head-on, scanning from
    the left (the side the row moves toward); a merged tile never merges
    again within the same call.

    >>> slide_row_left(np.array([2, 2, 2, 2]))[0].tolist()
    [4, 4, 0, 0]
    >>> slide_row_left(np.array([2, 2, 2, 0]))[0].tolist()
    [4, 2, 0, 0]
    """
    tiles = row[row != 0]
    out = []
    gained = 0
    i = 0
    n = tiles.size
    while i < n:
        if i + 1 < n and tiles[i] == tiles[i + 1]:
            merged = int(tiles[i]) * 2
            out.append(merged)
            gained += merged
            i += 2
        else:
            out.append(int(tiles[i]))
            i += 1
    out.extend([0] * (BOARD_SIZE - len(out)))
    return np.array(out, dtype=np.int32), gained


def slide_row_with_map(row: np.ndarray) -> Tuple[np.ndarray, int, list]:
    """Like :func:`slide_row_left`, but also reports where every tile went.

    Returns ``(new_row, score_gained, dest)`` where ``dest[i]`` is the index
    in ``new_row`` of the tile that started at ``row[i]`` (``-1`` for empty
    cells).  When two tiles merge, both source indices point at the same
    destination slot.  The UI uses this to animate slides and merges without
    re-implementing any merge logic.
    """
    tiles = [(i, int(v)) for i, v in enumerate(row) if v != 0]
    out = []
    dest = [-1] * BOARD_SIZE
    gained = 0
    slot = 0
    k = 0
    while k < len(tiles):
        i, v = tiles[k]
        if k + 1 < len(tiles) and tiles[k + 1][1] == v:
            merged = v * 2
            out.append(merged)
            gained += merged
            dest[i] = slot
            dest[tiles[k + 1][0]] = slot
            slot += 1
            k += 2
        else:
            out.append(v)
            dest[i] = slot
            slot += 1
            k += 1
    out.extend([0] * (BOARD_SIZE - len(out)))
    return np.array(out, dtype=np.int32), gained, dest


def apply_move(board: np.ndarray, direction: Direction) -> Tuple[np.ndarray, int, bool]:
    """Apply *direction* to *board* without touching it.

    Returns ``(new_board, score_gained, changed)`` where ``changed`` tells
    whether the board actually moved/merged (an unchanged board means the
    move is illegal and no tile should spawn).

    All four directions are implemented by orienting the board so the move
    becomes "slide rows left", reusing one merge primitive.
    """
    if direction is Direction.LEFT:
        work = board
    elif direction is Direction.RIGHT:
        work = board[:, ::-1]
    elif direction is Direction.UP:
        work = board.T
    else:  # Direction.DOWN
        work = board.T[:, ::-1]

    rows = np.empty((BOARD_SIZE, BOARD_SIZE), dtype=np.int32)
    gained = 0
    for r in range(BOARD_SIZE):
        rows[r], g = slide_row_left(work[r])
        gained += g

    # Undo the orientation.  Note the DOWN inverse reverses the *row order*
    # of the transpose (``rows.T[::-1]``), which is the exact inverse of the
    # forward ``board.T[:, ::-1]``; ``rows.T[:, ::-1]`` would be wrong.
    if direction is Direction.LEFT:
        out = rows
    elif direction is Direction.RIGHT:
        out = rows[:, ::-1]
    elif direction is Direction.UP:
        out = rows.T
    else:  # Direction.DOWN
        out = rows.T[::-1]

    out = np.ascontiguousarray(out)
    changed = not np.array_equal(out, board)
    return out, gained, changed


class Game:
    """A playable 2048 game: board, score, RNG, and the rules above.

    Parameters
    ----------
    seed:
        Seed for the game's RNG.  ``None`` (default) seeds from OS entropy.
        The same seed reproduces the same game exactly, provided the same
        moves are played.
    """

    def __init__(self, seed: Optional[int] = None):
        self._rng = np.random.default_rng(seed)
        self.board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int32)
        self.score = 0
        self._won = False
        self.reset()

    # ------------------------------------------------------------------ state

    def reset(self, seed: Optional[int] = None) -> None:
        """Start a fresh game.  Reseed only when *seed* is given."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.board[:] = 0
        self.score = 0
        self._won = False
        self._spawn()
        self._spawn()

    @property
    def won(self) -> bool:
        """Sticky win flag: ``True`` once a 2048 tile has appeared."""
        return self._won

    def max_tile(self) -> int:
        """Largest tile value on the board (0 on an empty board)."""
        return int(self.board.max())

    def legal_moves(self):
        """Directions that change the board, in :data:`DIRECTIONS` order."""
        return [d for d in DIRECTIONS if apply_move(self.board, d)[2]]

    def is_game_over(self) -> bool:
        """``True`` when no direction changes the board."""
        return not self.legal_moves()

    # ------------------------------------------------------------------ moves

    def afterstate(self, direction: Direction) -> Tuple[np.ndarray, int]:
        """Board and score gained after *direction*, **before** any spawn.

        Pure query: the game state (board, score, RNG) is not modified.
        This is the "afterstate" the RL agents (Phase 3) learn from.
        """
        out, gained, _ = apply_move(self.board, direction)
        return out, gained

    def move(self, direction: Direction) -> MoveResult:
        """Play *direction*: slide/merge, then spawn if the board changed.

        Returns a :class:`MoveResult`.  Illegal moves return
        ``changed=False`` and leave board, score and RNG untouched.
        """
        after, gained = self.afterstate(direction)
        changed = not np.array_equal(after, self.board)
        pre_spawn = after.copy()  # survives the spawn below, for animation
        if not changed:
            return MoveResult(False, 0, pre_spawn, None)

        self.board = after  # replace (never mutate) the array we handed out
        self.score += gained
        spawned = self._spawn()
        self._won = self._won or self.max_tile() >= WIN_TILE
        return MoveResult(True, gained, pre_spawn, spawned)

    def _spawn(self) -> Optional[Spawn]:
        """Place one random tile in a random empty cell (in place)."""
        empty = np.argwhere(self.board == 0)
        if empty.shape[0] == 0:
            return None
        idx = int(self._rng.integers(empty.shape[0]))
        r, c = int(empty[idx, 0]), int(empty[idx, 1])
        value = 2 if self._rng.random() < SPAWN_PROB_SMALL else 4
        self.board[r, c] = value
        return (r, c, value)

    # --------------------------------------------------- snapshot / clone (undo)

    def snapshot(self):
        """Capture board, score, win flag **and RNG state** (for undo)."""
        return {
            "board": self.board.copy(),
            "score": self.score,
            "won": self._won,
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
        }

    def restore(self, snap) -> None:
        """Return the game to a state captured by :meth:`snapshot`."""
        self.board = snap["board"].copy()
        self.score = snap["score"]
        self._won = snap["won"]
        self._rng.bit_generator.state = copy.deepcopy(snap["rng_state"])

    def clone(self) -> "Game":
        """Independent deep copy (same board, score and RNG stream)."""
        other = Game()
        other.restore(self.snapshot())
        return other

    # ------------------------------------------------------------------ misc

    def __repr__(self) -> str:
        return (
            f"Game(score={self.score}, max_tile={self.max_tile()}, "
            f"game_over={self.is_game_over()})"
        )
