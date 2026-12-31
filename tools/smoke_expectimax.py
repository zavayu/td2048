"""Smoke test for the rewritten expectimax kernels (not part of pytest)."""
import time

import numpy as np

import tile2048.fast as fast
import tile2048.agents as A

W = np.zeros((19, 65536), dtype=np.float32)
seeds = np.array([fast.seed_state(1000 + i) for i in range(8)], dtype=np.uint64)

# depth 1 with zero weights == greedy merge-score policy (V == 0 everywhere)
for depth in (1, 2, 3):
    t0 = time.perf_counter()
    scores, steps, mc = A._expectimax_batch(W, A.TUPLE_SRC, seeds, 8, depth)
    dt = time.perf_counter() - t0
    print(f"depth {depth}: scores={scores.tolist()}")
    print(f"          steps={steps.tolist()} max_code={mc.tolist()} "
          f"time={dt * 1000:.1f} ms (first call includes compile)")

# second call: cache warm — measure steady-state throughput
n = 32
seeds2 = np.array([fast.seed_state(5000 + i) for i in range(n)], dtype=np.uint64)
t0 = time.perf_counter()
scores, steps, mc = A._expectimax_batch(W, A.TUPLE_SRC, seeds2, n, 2)
dt = time.perf_counter() - t0
print(f"\ndepth 2, {n} games (warm): {n / dt:.1f} games/sec, "
      f"avg score {scores.mean():.0f}, max tile {2 ** mc.max()}")

# cross-check: depth-1 zero-weight expectimax vs the greedy fast policy
s_exp, _, _ = A._expectimax_batch(W, A.TUPLE_SRC, seeds2, n, 1)
s_grd, _, _ = A._play_batch(W, A.TUPLE_SRC, seeds2, n, 1)
print(f"depth-1 zero-W vs greedy policy: identical scores in "
      f"{int((s_exp == s_grd).sum())}/{n} games "
      f"(tie-breaks may differ: strict-order vs empty-cell heuristic)")