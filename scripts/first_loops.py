"""What does a looped network hold, digit by digit, after its first loops?

  python scripts/first_loops.py results/loop16/* --out results/first_loops.json

The digit swap of the detector: the low digits of the state of one pair P, the high digits of the state of another pair Q, and the
network goes on from there. Whoever holds the numbers (u, v) then answers the GCD of the two glued numbers. Unlike the detector, all
candidates are scored on the same swaps, two candidates are compared only where they predict different answers, and answers that are powers of two never count.
Plan and predictions are in PROTOCOL.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euclid import algorithms as A  # noqa: E402
from euclid.data import PairPool  # noqa: E402
from euclid.detector import _hybrid  # noqa: E402
from euclid.model import NetSystem, load  # noqa: E402


def odd(n):
    return n // np.maximum(n & -n, 1)


STEPS = {"subtractive": 6, "remainder": 3, "stein": 6}


def holds(a, b):
    """{name: (u, v)}: what the state may hold. gcd(u, v) = gcd(a, b) for each."""
    d = abs(a - b)
    out = {"input": (a, b), "difference, larger": (d, np.maximum(a, b)), "difference, first": (d, a), "difference, second": (d, b),
           "sum, first": (a + b, a), "sum, second": (a + b, b), "answer": (np.gcd(a, b),) * 2}
    for name, n in STEPS.items():
        x, y, k = A.trace(name, a, b, n)
        for s in range(1, n + 1):
            out[f"{name} {s}"] = (x[s] << k[s], y[s] << k[s])
    return out


def measure(system, limit, T, loops=(1, 2, 3), n=12000, cases=40000, seed=0):
    """Only swaps count for a candidate where the odd part of its answer is above 1 and is that of neither pair. Small glued numbers nearly
    always give 1, a network that is unsure answers 1 as well, and the power of two stands in the low digits whatever the network does."""
    rng = np.random.default_rng(seed)
    al = PairPool(limit, "all")
    i = rng.permutation(len(al))[:n]
    a, b = al.a[i], al.b[i]
    k = a != b
    a, b = a[k], b[k]
    g, W = np.gcd(a, b), system.width
    r = system.run(a, b, max(loops), states=True)["states"]
    P, Q = rng.integers(0, len(a), (2, cases))
    cut, want, out = rng.integers(1, W, cases), {}, {}
    for name, (u, v) in holds(a, b).items():
        hu, hv = _hybrid(u[P], u[Q], cut, 2), _hybrid(v[P], v[Q], cut, 2)
        w = np.gcd(hu, hv)
        want[name] = np.where((hu > 0) & (hv > 0) & (odd(w) > 1) & (odd(w) != odd(g[P])) & (odd(w) != odd(g[Q])), w, 0)  # 0: does not count
    for t in loops:
        H = r[t][P].reshape(cases, W + 2, -1).copy()
        m = np.arange(W + 2)[None] > cut[:, None]
        H[m] = r[t][Q].reshape(H.shape)[m]
        ans = system.resume(H.reshape(cases, -1), a[P], b[P], t, T - t)
        hit, chance, duel = {}, {}, {}
        for c, w in want.items():
            q = w > 0
            if q.sum() < 100:
                continue
            hit[c], chance[c] = float((ans == w)[q].mean()), float((ans[q] == rng.permutation(w[q])).mean())
            # c against d where both count and disagree: [answered as c says, answered as d says, cases]
            duel[c] = {d: [float((ans == w)[x].mean()), float((ans == z)[x].mean()), int(x.sum())]
                       for d, z in want.items() if d != c and (x := q & (z > 0) & (w != z)).sum() >= 50}
        out[t] = {"hit": hit, "chance": chance, "duel": duel, "low pair": float((ans == g[P]).mean()),
                  "high pair": float((ans == g[Q]).mean()), "one": float((ans == 1).mean())}
    return {"n": cases, "loops": out}


NAMED = 0.40  # networks shown the steps: 0.43 to 0.93 for the step they are at, at most 0.39 for any other


def winner(row, z=2.0):
    """(candidate, "named" or "nearest"): wins every duel by z standard errors. Named only if it also predicts enough answers."""
    for c, duels in row["duel"].items():
        if duels and all(mine - other > z * ((mine + other) / k) ** 0.5 for mine, other, k in duels.values()):
            return c, "named" if row["hit"][c] >= NAMED else "nearest"
    return "none", ""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--threads", type=int, default=2)
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    res = {}
    for run in o.runs:
        m, ex = load(Path(run) / "model.pt")
        name = f"{Path(run).parent.name}/{Path(run).name}"
        res[name] = r = measure(NetSystem(m), ex["train"]["limit"], ex["train"]["max_loops"])
        print(name, "cases", r["n"])
        for t, v in r["loops"].items():
            top = sorted(v["hit"], key=v["hit"].get, reverse=True)[:4]
            print(f"  loop {t}: {' '.join(reversed(winner(v))):24s}", {c: (round(v["hit"][c], 2), round(v["chance"][c], 2)) for c in top},
                  f"low pair {v['low pair']:.2f}, high pair {v['high pair']:.2f}, one {v['one']:.2f}", flush=True)
        if o.out:
            Path(o.out).write_text(json.dumps(res, indent=1))
