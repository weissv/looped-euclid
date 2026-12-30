"""Programs with a known algorithm, dressed up as looped networks.

The detector sees the same interface as for a trained network: predictions per loop,
a state on the digit canvas (one vector per digit position, plus two edge tokens), and
`resume` from an edited state. Token contents are mixed by a random rotation, with noise.
These programs are the detector's calibration set, and some of them are traps.
"""
from __future__ import annotations

import numpy as np

from . import algorithms as A


def _bits(v, n):
    return ((np.asarray(v)[..., None] >> np.arange(n)) & 1) * 2.0 - 1.0


def _unbits(z):
    return ((z > 0) * (1 << np.arange(z.shape[-1]))).sum(-1).astype(np.int64)


class SimSystem:
    """State = two numbers (u, v) written digit by digit, and a small counter k on an edge."""
    base = 2

    def __init__(self, width=8, token=16, noise=0.2, flip=0.0, seed=0):
        self.width, self.noise, self.flip = width, noise, flip
        self.rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(self.rng.normal(size=(token, token)))
        self.Q = q[:8]

    def _encode(self, u, v, k):
        z = np.zeros((*u.shape, self.width + 2, 8))
        z[..., 1:-1, 0], z[..., 1:-1, 1] = _bits(u, self.width), _bits(v, self.width)
        z[..., 0, 2:6] = _bits(k, 4)
        h = z @ self.Q
        h = h + self.noise * self.rng.normal(size=h.shape)
        return h.reshape(*u.shape, -1).astype(np.float32)

    def _decode(self, h):
        z = h.reshape(len(h), self.width + 2, -1) @ self.Q.T
        return _unbits(z[:, 1:-1, 0]), _unbits(z[:, 1:-1, 1]), _unbits(z[:, 0, 2:6])

    def _trajectory(self, a, b, T):
        """preds, u, v, k: each [T+1, N]."""
        raise NotImplementedError

    def run(self, a, b, T, states=False, truth=None):
        pred, u, v, k = self._trajectory(np.asarray(a), np.asarray(b), T)
        if self.flip:  # an imperfect network: some answers are simply wrong
            bad = self.rng.random(len(a)) < self.flip
            pred = np.where(bad[None], np.maximum(1, pred ^ 1), pred)
        p = None if truth is None else (pred == np.asarray(truth)[None]).astype(float)
        return {"pred": pred, "p_true": p, "states": self._encode(u, v, k) if states else None}


class IterativeSim(SimSystem):
    """Runs `speed` steps of a reference algorithm per loop. With `early` = n the answer
    is given after n loops, from the current numbers, without finishing the algorithm."""

    def __init__(self, name, speed=1, early=0, **kw):
        super().__init__(**kw)
        self.name, self.speed, self.early = name, speed, early

    def _loop(self, s):
        for _ in range(self.speed):
            s = A.step(self.name, s)
        return s

    def _read(self, s, t):
        if self.early and t >= self.early:
            return np.gcd(s[0], s[1]) << s[2]
        return A.readout(s)

    def _trajectory(self, a, b, T):
        s, P, S = A.init_state(a, b), [], []
        for t in range(T + 1):
            if t:
                s = self._loop(s)
            P.append(self._read(s, t))
            S.append(s)
        x, y, k = (np.stack([q[i] for q in S]) for i in range(3))
        return np.stack(P), x << k, y << k, k

    def resume(self, state, a, b, t0, n):
        u, v, k = self._decode(state)
        s = (np.maximum(u, v) >> k, np.minimum(u, v) >> k, k)
        for _ in range(n):
            s = self._loop(s)
        return self._read(s, t0 + n)


class SieveSim(SimSystem):
    """Tests divisors from a list, `speed` of them per loop, re-reading the input."""

    def __init__(self, divisors, speed=2, **kw):
        super().__init__(**kw)
        self.div, self.speed = sorted(divisors), speed

    def _upto(self, a, b, best, t0, n):
        for d in self.div[t0 * self.speed:(t0 + n) * self.speed]:
            best = np.where((a % d == 0) & (b % d == 0), np.maximum(best, d), best)
        return best

    def _trajectory(self, a, b, T):
        P = [np.ones_like(a)]
        for t in range(T):
            P.append(self._upto(a, b, P[-1], t, 1))
        P = np.stack(P)
        return P, P, np.zeros_like(P), np.zeros_like(P)

    def resume(self, state, a, b, t0, n):
        best = np.maximum(self._decode(state)[0], 1)
        return self._upto(np.asarray(a), np.asarray(b), best, t0, n)


class DelaySim(SimSystem):
    """Traps: the answer is known at once but shown later. The delay is a constant, or
    follows how the operands look ("size", "ratio"). The state holds the answer."""

    def __init__(self, rule="constant", **kw):
        super().__init__(**kw)
        self.rule = rule

    def _delay(self, a, b):
        x, y = np.maximum(a, b), np.minimum(a, b)
        d = {"constant": np.full(len(x), 2.0), "size": np.log2(x) + np.log2(y),
             "ratio": 3 * np.log2(x / y) + 1}[self.rule]
        return np.round(d).astype(int)

    def _trajectory(self, a, b, T):
        g, d = np.gcd(a, b), self._delay(a, b)
        P = np.stack([np.where(t >= d, g, 1) for t in range(T + 1)])
        return P, P, np.zeros_like(P), np.zeros_like(P)

    def resume(self, state, a, b, t0, n):
        return self._trajectory(np.asarray(a), np.asarray(b), t0 + n)[0][-1]


class InputHolderSim(SimSystem):
    """Trap: keeps the two operands untouched in the state and answers from them at once.
    Editing its state changes the answer, but no algorithm step has been made."""

    def _trajectory(self, a, b, T):
        g = np.gcd(a, b)
        P = np.stack([g if t >= 2 else np.ones_like(g) for t in range(T + 1)])
        u, v = (np.broadcast_to(w, P.shape) for w in (a, b))
        return P, u, v, np.zeros_like(P)

    def resume(self, state, a, b, t0, n):
        u, v, _ = self._decode(state)
        return np.gcd(u, v)


class MixtureSim(SimSystem):
    """Half the pairs (by parity of a + b) go through one algorithm, half through another."""

    def __init__(self, one="remainder", two="stein", **kw):
        super().__init__(**kw)
        self.parts = [IterativeSim(one, width=self.width), IterativeSim(two, width=self.width)]
        for p in self.parts:
            p.Q = self.Q

    def _trajectory(self, a, b, T):
        m = (a + b) % 2 == 0
        return tuple(np.where(m, p, q) for p, q in zip(*(s._trajectory(a, b, T) for s in self.parts)))

    def resume(self, state, a, b, t0, n):
        m = (np.asarray(a) + np.asarray(b)) % 2 == 0
        return np.where(m, *(s.resume(state, a, b, t0, n) for s in self.parts))
