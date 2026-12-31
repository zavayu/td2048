"""Quick environment sanity check (not part of the test suite)."""
import pygame
import numpy as np
import numba
from numba import njit

print("pygame:", pygame.__version__)
print("numpy:", np.__version__)
print("numba:", numba.__version__)


@njit(cache=True, fastmath=True)
def jitted(a, b):
    return a * 2.0 + b


print("numba JIT result:", jitted(np.float64(2.0), np.float64(3.0)))
print("ALL OK")
