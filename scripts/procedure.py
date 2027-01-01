"""How does a looped network get to the answer, if it runs none of the algorithms the detector knows?

  python scripts/procedure.py results/recipe1/answer_b2_to1023_s0 ... --out results/procedure_explore.json

Three measurements. Nothing is fitted to a network except which loop to look at, and that is chosen on one half of the
pairs and scored on the other. Rules and predictions are in PROTOCOL.md.

route   Before the right answer appears, are the answers multiples of the GCD (numbers are being reduced, as in
        Euclid) or divisors of it (factors are being collected, as in a divisor list)?
moves   Which pairs does the network treat as the same problem? Every algorithm merges pairs: after one subtraction
        (a, b) and (b - a, b) are the same two numbers, for Stein (2a, b) with odd b becomes (a, b). Here only these
        single moves are tested, not whole algorithms, and (a + 210, b), which a check of 2, 3, 5 and 7 cannot tell
        from (a, b). Score: how often is the state of the moved pair closer to the
        state of the original than the state of a control pair (c, b)? The control has the same b, the same GCD,
        length and power of two, and c is at least as close to a digit by digit. 0.5 means that nothing is merged.
swap    The digit swap of the detector with one more candidate, Stein with all halvings at once, and at more loops.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euclid import algorithms as A  # noqa: E402
from euclid.data import PairPool  # noqa: E402
from euclid.detector import RULES, _hybrid  # noqa: E402
from euclid.model import LoopedGCD, NetSystem, load  # noqa: E402

LOOPS = (1, 2, 3, 4, 6, 8)


def odd(n):
    return n // np.maximum(n & -n, 1)


def bits(v):
    return ((np.asarray(v)[..., None] >> np.arange(16)) & 1).sum(-1)


# ---------------------------------------------------------------- route
def route(system, a, b, T, seed=0):
    """Loop by loop: early answers that are proper multiples or proper divisors of the GCD, against the early answers of
    other pairs. Counts only pairs answered rightly in the end, before that answer is there, without the answer 1."""
    g, pred = np.gcd(a, b), system.run(a, b, T)["pred"]
    stays = np.flip(np.logical_and.accumulate(np.flip(pred == g[None], 0), 0), 0)
    rng, out = np.random.default_rng(seed), {}
    for t in range(1, T + 1):
        k = stays[-1] & ~stays[t] & (pred[t] > 1) & (pred[t] != g) & (g > 1)
        if k.sum() < 100:
            continue
        p, h = pred[t][k], g[k]
        q = rng.permutation(p)
        other = q != h
        out[t] = {"n": int(k.sum()), "multiple": float((p % h == 0).mean()), "divisor": float((h % p == 0).mean()),
                  "multiple_chance": float((q % h == 0)[other].mean()), "divisor_chance": float((h % q == 0)[other].mean())}
    return out


# ---------------------------------------------------------------- moves
MOVES = ("add", "reflect", "double", "residue")


def moved(name, a, b, limit):
    """The first number after the move, and where the move applies. b stays."""
    if name == "add":        # (a + b, b): undone by one subtraction of Euclid
        return a + b, (a > b) & (a + b < limit)
    if name == "reflect":    # (b - a, b): one subtraction turns both pairs into {a, b - a}
        return b - a, (a < b) & (b != 2 * a)
    if name == "double":     # (2a, b), b odd: undone by one halving of Stein
        return 2 * a, (b % 2 == 1) & (2 * a < limit)
    if name == "residue":    # (a + 210, b) with the same GCD: nothing changes for a check of 2, 3, 5 and 7
        p = 210 if limit > 512 else 30
        return a + p, (a + p < limit) & (np.gcd(a + p, b) == np.gcd(a, b))
    raise KeyError(name)


def control(a, b, m, rng, tries=150):
    """c with gcd(c, b) = gcd(a, b), the length and the power of two of m, and no more digits different from a than m has.
    0 where none was found."""
    g, c = np.gcd(a, b), np.zeros_like(a)
    top = 1 << np.floor(np.log2(np.maximum(m, 1))).astype(np.int64)
    for _ in range(tries):
        x = rng.integers(top, 2 * top) // g * g
        ok = ((c == 0) & (x >= top) & (x != a) & (x != m) & (np.gcd(x, b) == g) & ((x & -x) == (m & -m))
              & (bits(x ^ a) <= bits(m ^ a)))
        c = np.where(ok, x, c)
    return c


def moves(system, limit, n=3000, seed=0, loops=8, shifts=(-1, 0, 1, 2)):
    rng = np.random.default_rng(seed)
    al, out = PairPool(limit, "all"), {}
    for name in MOVES:
        i = rng.permutation(len(al))[:6 * n]
        a, b = al.a[i], al.b[i]
        m, ok = moved(name, a, b, limit)
        a, b, m = a[ok], b[ok], m[ok]
        c = control(a, b, m, rng)
        k = np.flatnonzero(c)[:n]
        a, b, m, c = a[k], b[k], m[k], c[k]
        S, M, C = (system.run(v, b, loops + max(shifts), states=True)["states"] for v in (a, m, c))
        half, tab = np.arange(len(a)) % 2 == 0, {}
        for t in range(1, loops + 1):
            for s in shifts:
                if t + s < 1:
                    continue
                dm, dc = (np.linalg.norm(S[t] - X[t + s], axis=1) for X in (M, C))
                tab[t, s] = (dm < dc) + 0.5 * (dm == dc)
        t, s = max(tab, key=lambda z: tab[z][half].mean())
        out[name] = {"n": int((~half).sum()), "closer": float(tab[t, s][~half].mean()), "loop": t, "extra_loops": s,
                     "by_loop": {z: round(float(max(v[~half].mean() for (q, _), v in tab.items() if q == z)), 3)
                                 for z in range(1, loops + 1)}}
    return out


# ---------------------------------------------------------------- swap
def candidates(a, b):
    """{(name, step): (u, v, k, live)}, gcd(u, v) = gcd(a, b) wherever `live`. k None: the numbers are in no order."""
    out = {("input", 0): (a, b, None, np.ones(len(a), bool))}
    for name in (*A.ITERATIVE, *A.RELATIVES):
        X, Y, K = A.trace(name, a, b, 8)
        for s in range(1, 9):
            out[name, s] = (X[s] << K[s], Y[s] << K[s], K[s], (Y[s] > 0) & (X[s] != Y[s]))
    x, y = np.maximum(a, b), np.minimum(a, b)
    k = np.log2(np.minimum(x & -x, y & -y)).astype(np.int64)
    x, y = odd(x), odd(y)
    x, y = np.maximum(x, y), np.minimum(x, y)
    for s in range(1, 5):
        d = np.where(x != y, odd(x - y), x)
        x, y = np.maximum(d, y), np.minimum(d, y)
        out["odd difference", s] = (x << k, y << k, k, x != y)
    return out


def swap(system, limit, T, loops=LOOPS, n=12000, draws=3000, seed=0):
    """`swap_test` of the detector with the candidates above: same cases, same score."""
    rng = np.random.default_rng(seed)
    al = PairPool(limit, "all")
    i = rng.permutation(len(al))[:n]
    a, b, W = al.a[i], al.b[i], system.width
    g, half, S = np.gcd(a, b), np.arange(len(a)) % 2, system.run(a, b, max(loops), states=True)["states"]

    def attempt(c, t, part, n_draws):
        u, v, k, live = c
        pool = np.flatnonzero(live & (half == part))
        if len(pool) < 100:
            return None
        P, Q, cut = rng.choice(pool, n_draws), rng.choice(pool, n_draws), rng.integers(1, W, n_draws)
        hu, hv = _hybrid(u[P], u[Q], cut, 2), _hybrid(v[P], v[Q], cut, 2)
        want = np.gcd(hu, hv)
        ok = (hu > 0) & (hv > 0) & (want != g[P]) & (want != g[Q])
        if k is not None:
            ok &= (hu >= hv) & (cut >= np.maximum(k[P], k[Q]))
        P, Q, cut, want = P[ok], Q[ok], cut[ok], want[ok]
        if len(want) < 100:
            return None
        H = S[t][P].reshape(len(P), W + 2, -1).copy()
        m = np.arange(W + 2)[None] > cut[:, None]
        H[m] = S[t][Q].reshape(H.shape)[m]
        out = system.resume(H.reshape(len(P), -1), a[P], b[P], t, T - t)
        return {"n": len(want), "hit": float((out == want).mean()), "chance": float((out == rng.permutation(want)).mean())}

    best, cand, out = {}, candidates(a, b), {}
    for (name, s), c in cand.items():
        for t in loops:
            r = attempt(c, t, 0, draws // 3)
            if r and (name not in best or r["hit"] > best[name][0]):
                best[name] = (r["hit"], s, t)
    for name, (_, s, t) in best.items():
        r = attempt(cand[name, s], t, 1, draws)
        if r:
            out[name] = {"step": s, "loop": t, **r}
    return out


# ---------------------------------------------------------------- reading
STEP, TRACE = 0.90, 0.60  # a move is one of the network's own steps / leaves at least a trace


def reading(r):
    sw = r["swap"]
    top = max(sw, key=lambda n: sw[n]["hit"]) if sw else None
    named = (top and sw[top]["hit"] >= RULES["swap_hit"] and sw[top]["hit"] - sw[top]["chance"] >= RULES["swap_over_chance"]
             and sw[top]["hit"] - max([v["hit"] for n, v in sw.items() if n != top], default=0) >= RULES["swap_lead"])
    w = sum(v["n"] for v in r["route"].values())
    over = {d: sum(v["n"] * (v[d] - v[d + "_chance"]) for v in r["route"].values()) / w if w else 0.0
            for d in ("multiple", "divisor")}
    lead = over["multiple"] - over["divisor"]
    return {"swap": top if named else "none", "steps": [n for n, v in r["moves"].items() if v["closer"] >= STEP],
            "traces": [n for n, v in r["moves"].items() if TRACE <= v["closer"] < STEP],
            "route": "multiples" if lead >= 0.2 else "divisors" if lead <= -0.2 else "unclear",
            "over_chance": {d: round(v, 3) for d, v in over.items()}}


def study(system, limit, T, seed=0):
    te = PairPool(limit, "test")
    i = np.random.default_rng(seed).permutation(len(te))[:8000]
    r = {"route": route(system, te.a[i], te.b[i], T, seed), "moves": moves(system, limit, seed=seed),
         "swap": swap(system, limit, T, seed=seed)}
    r["reading"] = reading(r)
    return r


def show(name, r):
    print(f"{name}: {r['reading']}")
    print("  moves", {n: (round(v["closer"], 2), v["loop"], v["extra_loops"], v["n"]) for n, v in r["moves"].items()})
    print("  swap ", {n: (round(v["hit"], 2), round(v["chance"], 2), v["loop"], v["step"]) for n, v in r["swap"].items()})
    print("  route", {t: (v["n"], *(round(v[d], 2) for d in ("multiple", "multiple_chance", "divisor", "divisor_chance")))
                      for t, v in r["route"].items()}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--untrained", action="store_true", help="the same network with fresh weights: nothing may be found")
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    res = {}
    for run in o.runs:
        t0 = time.time()
        m, ex = load(Path(run) / "model.pt")
        if o.untrained:
            torch.manual_seed(0)
            m = LoopedGCD(m.cfg).eval()
        name = f"{Path(run).parent.name}/{Path(run).name}" + (" untrained" if o.untrained else "")
        res[name] = study(NetSystem(m), ex["train"]["limit"], ex["train"]["max_loops"])
        show(f"{name} ({time.time() - t0:.0f}s)", res[name])
        if o.out:
            Path(o.out).write_text(json.dumps(res, indent=1))
