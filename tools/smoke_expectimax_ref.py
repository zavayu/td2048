"""Direct verification of _expectimax_root_direction vs a pure-Python
reference, plus warm depth-3 throughput.  Not part of pytest."""
import time

import numpy as np

import tile2048.fast as fast
import tile2048.agents as A

# ---------------------------------------------------------------- reference
def ref_root(board_codes, depth):
    """Pure-Python expectimax root choice; zero weights => V == 0.

    Returns (direction, value) with the same combine rules as the kernel:
    MAX = max_d(r_d + V(child)), CHANCE = sum p*V(child), dead => 0.
    Ties break on first legal-move order (strict >, dirs UP,RIGHT,DOWN,LEFT).
    """
    legal = []
    for d in range(4):
        _, changed = fast.apply_move(board_codes, d, np.empty(16, np.int32))
        if changed:
            legal.append(d)
    if not legal:
        return None, 0.0
    if depth == 0:
        return None, 0.0  # leaf: V == 0 (zero weights); caller handles
    best_d, best_v = None, None
    for d in legal:
        out = np.empty(16, np.int32)
        r, _ = fast.apply_move(board_codes, d, out)
        # spawn outcomes from this afterstate
        empties = [i for i in range(16) if out[i] == 0]
        if not empties:
            v = _leaf(out, depth - 1)
        else:
            v = 0.0
            for e in empties:
                for code, p in ((1, 0.9), (2, 0.1)):
                    b2 = out.copy()
                    b2[e] = code
                    v += p / len(empties) * _chance_value(b2, depth - 1)
        if best_v is None or r + v > best_v:
            best_v = r + v
            best_d = d
    return best_d, best_v


def _leaf(board_codes, _depth):
    return 0.0  # zero weights


def _chance_value(board_codes, depth):
    """Value of a board that just spawned (i.e. a player board at level
    depth-1 remaining).  depth counts *player moves* left below this node."""
    legal = []
    for d in range(4):
        _, changed = fast.apply_move(board_codes, d, np.empty(16, np.int32))
        if changed:
            legal.append(d)
    if not legal:
        return 0.0
    best = None
    for d in legal:
        out = np.empty(16, np.int32)
        r, _ = fast.apply_move(board_codes, d, out)
        empties = [i for i in range(16) if out[i] == 0]
        if not empties or depth <= 1:
            v = 0.0
        else:
            v = 0.0
            for e in empties:
                for code, p in ((1, 0.9), (2, 0.1)):
                    b2 = out.copy()
                    b2[e] = code
                    v += p / len(empties) * _chance_value(b2, depth - 1)
        cand = r + v
        if best is None or cand > best:
            best = cand
    return best


# wait — the recursion above double-counts levels; simpler: direct
# recursive MAX/CHANCE on (board, player_moves_left):

def ref_value(board_codes, player_moves_left):
    """V of a *player* board with `player_moves_left` moves to expand.
    Zero weights => V(leaf afterstate) == 0, dead boards == 0."""
    legal = []
    for d in range(4):
        _, changed = fast.apply_move(board_codes, d, np.empty(16, np.int32))
        if changed:
            legal.append(d)
    if not legal or player_moves_left == 0:
        return 0.0
    best = None
    for d in legal:
        out = np.empty(16, np.int32)
        r, _ = fast.apply_move(board_codes, d, out)
        empties = [i for i in range(16) if out[i] == 0]
        if not empties:
            child_val = 0.0
        else:
            child_val = 0.0
            for e in empties:
                for code, p in ((1, 0.9), (2, 0.1)):
                    b2 = out.copy()
                    b2[e] = code
                    child_val += (p / len(empties)) * ref_value(b2, player_moves_left - 1)
        cand = float(r) + child_val
        if best is None or cand > best:
            best = cand
    return best


def ref_root_direction(board_codes, max_depth):
    """Root argmax with strict-> tie-break in UP,RIGHT,DOWN,LEFT order."""
    best_d, best_v = -1, None
    for d in range(4):
        out = np.empty(16, np.int32)
        r, changed = fast.apply_move(board_codes, d, out)
        if not changed:
            continue
        empties = [i for i in range(16) if out[i] == 0]
        if not empties:
            child_val = 0.0
        else:
            child_val = 0.0
            for e in empties:
                for code, p in ((1, 0.9), (2, 0.1)):
                    b2 = out.copy()
                    b2[e] = code
                    child_val += (p / len(empties)) * ref_value(b2, max_depth - 1)
        v = float(r) + child_val
        if best_v is None or v > best_v:
            best_v = v
            best_d = d
    return best_d


# ---------------------------------------------------------------- check
rng = np.random.default_rng(7)
boards = []
for _ in range(12):
    b = np.zeros(16, np.int32)
    for i in range(16):
        if rng.random() < 0.55:
            b[i] = int(rng.integers(1, 10))
    # ensure at least one legal move
    if fast.legal_moves(b, np.empty(4, np.int32)) == 0:
        b[0] = 1
    boards.append(b.copy())

W = np.zeros((19, 65536), np.float32)
bufs = dict(
    boards=np.empty((A.EXPECTIMAX_CAP, 16), np.int32),
    vals=np.empty(A.EXPECTIMAX_CAP, np.float64),
    cstart=np.empty(A.EXPECTIMAX_CAP, np.int64),
    ccount=np.empty(A.EXPECTIMAX_CAP, np.int64),
    ew=np.empty(A.EXPECTIMAX_CAP, np.float64),
    er=np.empty(A.EXPECTIMAX_CAP, np.float64),
    edir=np.empty(A.EXPECTIMAX_CAP, np.int32),
    lstart=np.empty(8, np.int64),
    legal=np.empty(4, np.int32),
    empties=np.empty(16, np.int32),
    child=np.empty(16, np.int32),
    qdirs=np.empty(4, np.int64),
    qvals=np.empty(4, np.float64),
)

fails = 0
for depth in (1, 2):
    for b in boards:
        got = A._expectimax_root_direction(
            W, A.TUPLE_SRC, b, depth,
            bufs["boards"], bufs["vals"], bufs["cstart"], bufs["ccount"],
            bufs["ew"], bufs["er"], bufs["edir"], bufs["lstart"],
            bufs["legal"], bufs["empties"], bufs["child"],
            bufs["qdirs"], bufs["qvals"])
        want = ref_root_direction(b, depth)
        if got != want:
            fails += 1
            print(f"MISMATCH depth={depth} board={b.tolist()} got={got} want={want}")

print(f"root-direction check: {'ALL MATCH' if fails == 0 else f'{fails} mismatches'} "
      f"({2 * len(boards)} boards x depths 1-2)")

# warm depth-3 throughput
n = 4
seeds = np.array([fast.seed_state(9000 + i) for i in range(n)], np.uint64)
t0 = time.perf_counter()
scores, steps, mc = A._expectimax_batch(W, A.TUPLE_SRC, seeds, n, 3)
dt = time.perf_counter() - t0
print(f"depth 3 warm: {n / dt:.2f} games/sec "
      f"(avg {scores.mean():.0f}, max tile {2 ** int(mc.max())})")