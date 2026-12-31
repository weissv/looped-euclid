"""Pairs, splits and digit encoding.

Splits are defined on unordered pairs, so (a, b) and (b, a) never straddle one.
  train        everything else
  val          ~10% of pairs by a fixed hash: monitoring and any tuning
  test         another ~10%: read only by the final report
  unseen_gcd   every pair whose GCD is in `holdout_gcds`; the network is never
               shown these answers. A list of known divisors cannot produce
               them, an algorithm can. By default the multiples (22, 33, ...)
               stay in training, so a network that checks every prime on its own
               can pass too. With `holdout_primes` they are withheld as well:
               no training pair has both numbers divisible by such a prime.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HOLDOUT_GCDS = (11, 13, 19, 21)
STRICT_PRIMES = (11, 13, 19)


def pair_hash(a, b):
    lo = np.minimum(a, b).astype(np.uint64)
    hi = np.maximum(a, b).astype(np.uint64)
    with np.errstate(over="ignore"):
        h = (lo * np.uint64(0x9E3779B97F4A7C15)) ^ (hi * np.uint64(0xC2B2AE3D27D4EB4F))
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    return h


def split_code(a, b):
    """0 test, 1 val, 2 train."""
    return np.minimum(pair_hash(a, b) % np.uint64(10), 2).astype(np.int64)


def to_digits(v, base, width):
    """Least significant digit first, shape [..., width]."""
    v = np.asarray(v, dtype=np.int64)
    if (v >= base ** width).any():
        raise ValueError("number does not fit")
    return (v[..., None] // base ** np.arange(width)) % base


def from_digits(d, base):
    return (np.asarray(d, dtype=np.int64) * base ** np.arange(d.shape[-1])).sum(-1)


@dataclass
class PairPool:
    """All ordered pairs 1..limit-1 of one split, with sampling weights.

    gcd_alpha: P(gcd = g) is proportional to g ** -gcd_alpha. 2 is close to the
    natural law of random integers, 1 is log-uniform (the default).
    log_operands: within a GCD class weight pairs by 1 / (a b).
    """
    limit: int
    split: str = "train"
    gcd_alpha: float = 1.0
    log_operands: bool = False
    holdout_gcds: tuple = HOLDOUT_GCDS
    holdout_primes: tuple = ()  # withhold every GCD divisible by one of these
    a: np.ndarray = field(init=False)
    b: np.ndarray = field(init=False)
    g: np.ndarray = field(init=False)

    def __post_init__(self):
        r = np.arange(1, self.limit)
        a, b = [v.ravel() for v in np.meshgrid(r, r, indexing="ij")]
        g = np.gcd(a, b)
        unseen = np.isin(g, self.holdout_gcds)
        for p in self.holdout_primes:
            unseen |= g % p == 0
        code = split_code(a, b)
        keep = {"train": ~unseen & (code == 2), "val": ~unseen & (code == 1),
                "test": ~unseen & (code == 0), "unseen_gcd": unseen,
                "all": np.ones_like(unseen)}[self.split]
        self.a, self.b, self.g = a[keep], b[keep], g[keep]
        w = 1.0 / (self.a * self.b) if self.log_operands else np.ones(self.a.size)
        per_class = np.bincount(self.g, weights=w)
        w = w / per_class[self.g] * self.g.astype(float) ** -self.gcd_alpha
        self._cum = np.cumsum(w)
        self._cum /= self._cum[-1]

    def __len__(self):
        return self.a.size

    def sample(self, n, rng):
        i = np.searchsorted(self._cum, rng.random(n), side="right")
        i = np.minimum(i, len(self) - 1)
        return self.a[i], self.b[i], self.g[i]


def diagnostic_pairs(limit, split="test", classes=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10), per_class=400,
                     seed=0, holdout_gcds=HOLDOUT_GCDS):
    """Pairs a > b, equal numbers per GCD class: the input of the behavioural test."""
    pool = PairPool(limit, split, holdout_gcds=holdout_gcds)
    rng = np.random.default_rng(seed)
    keep = pool.a > pool.b
    a, b, g = pool.a[keep], pool.b[keep], pool.g[keep]
    idx = []
    for c in classes:
        j = np.flatnonzero(g == c)
        if j.size:
            idx.append(rng.choice(j, min(per_class, j.size), replace=False))
    i = np.concatenate(idx)
    return a[i], b[i], g[i]
