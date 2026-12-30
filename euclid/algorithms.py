"""Reference GCD algorithms, vectorised over NumPy arrays.

Every iterative algorithm is a map (x, y, k) -> (x, y, k) that preserves
gcd(x, y) * 2**k and stops moving once the answer is reached. `steps` is the
number of applications before the state stops changing.

  remainder    (x, y) -> (y, x mod y)          Euclid with division
  subtractive  (x, y) -> sort(x - y, y)        Euclid by repeated subtraction
  stein        binary GCD: halve, or subtract two odd numbers and halve
  centered     like remainder, but takes y - r when that is smaller than r
  shift        subtracts the largest y * 2**j that fits

States are kept sorted, x >= y. All inputs must be >= 1.
The sieve is different in kind: it tests a fixed list of divisors, and its cost
does not depend on the operands.
"""
from __future__ import annotations

import numpy as np

ITERATIVE = ("remainder", "subtractive", "stein")
RELATIVES = ("centered", "shift")  # rivals in the intervention test only, so they are not misnamed


def _sorted(x, y):
    return np.maximum(x, y), np.minimum(x, y)


def init_state(a, b):
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if (a < 1).any() or (b < 1).any():
        raise ValueError("operands must be >= 1")
    x, y = _sorted(a, b)
    return x, y, np.zeros_like(x)


def step(name, state):
    x, y, k = state
    if name == "remainder":
        live = y > 0
        safe = np.where(live, y, 1)
        return np.where(live, y, x), np.where(live, x % safe, y), k
    if name == "centered":
        live = y > 0
        r = x % np.where(live, y, 1)
        r = np.where(live, np.minimum(r, y - r), y)
        return np.where(live, y, x), r, k
    if name == "shift":
        z = y.copy()
        while True:
            grow = (z > 0) & (2 * z <= x)
            if not grow.any():
                break
            z = np.where(grow, 2 * z, z)
        nx, ny = _sorted(x - z, y)
        return nx, ny, k
    if name == "subtractive":
        d = np.where(y > 0, x - y, x)
        nx, ny = _sorted(d, y)
        return nx, ny, k
    if name == "stein":
        live = x != y
        ex, ey = x % 2 == 0, y % 2 == 0
        both = live & ex & ey
        only_x, only_y = live & ex & ~ey, live & ~ex & ey
        odd = live & ~ex & ~ey
        nx = np.where(both | only_x, x // 2, np.where(odd, (x - y) // 2, x))
        ny = np.where(both | only_y, y // 2, y)
        nx, ny = _sorted(nx, ny)
        return nx, ny, k + both
    raise KeyError(name)


def readout(state):
    """Current best guess of the algorithm. Equals the GCD once it has stopped."""
    x, _, k = state
    return x << k


def trace(name, a, b, T):
    """States after 0..T steps, each an array [T+1, N]: (x, y, k)."""
    s = init_state(a, b)
    out = [s]
    for _ in range(T):
        s = step(name, s)
        out.append(s)
    return tuple(np.stack([o[i] for o in out]) for i in range(3))


def steps(name, a, b):
    """Number of steps until the state stops changing."""
    x, y, k = init_state(a, b)
    n = np.zeros_like(x)
    active = np.arange(x.size)
    cx, cy, ck = x.ravel(), y.ravel(), k.ravel()
    out = n.ravel()
    while active.size:
        nx, ny, nk = step(name, (cx, cy, ck))
        moved = (nx != cx) | (ny != cy) | (nk != ck)
        # A sorted pair (x, 0) or, for Stein, (g, g) is the fixed point.
        out[active[moved]] += 1
        active, cx, cy, ck = active[moved], nx[moved], ny[moved], nk[moved]
    return out.reshape(x.shape)


def sieve(a, b, divisors):
    """Largest listed divisor of both numbers: what Charton's transformers do."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    best = np.ones_like(a)
    for d in sorted(divisors):
        best = np.where((a % d == 0) & (b % d == 0), d, best)
    return best


def smooth_numbers(primes, limit):
    """All products of the given primes up to `limit`, including 1."""
    out = {1}
    for p in primes:
        for v in sorted(out):
            while v * p <= limit:
                v *= p
                out.add(v)
    return sorted(out)
