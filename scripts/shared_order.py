"""Do independently trained networks find the same pairs hard, and does a known algorithm agree?

  python scripts/shared_order.py runs/recipe1/answer_b2_to1023_s0 runs/recipe1/answer_b2_to1023_s1 ...

Solve time is the first loop from which the answer is right, with confidence >= 0.9, to the end.
Rank correlations are taken inside one GCD class on test pairs.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euclid import algorithms as A  # noqa: E402
from euclid.data import PairPool  # noqa: E402
from euclid.detector import solve_time  # noqa: E402
from euclid.model import NetSystem, load  # noqa: E402

CLASSES = (1, 2, 3, 5, 7)


def v2(n):
    return (n & -n).bit_length() - 1


def odd(n):
    return n >> v2(n)


def subtractions_after_halving(a, b):
    """Stein, counting only the subtractions."""
    a, b, n = odd(a), odd(b), 0
    while a != b:
        a, b = max(a, b), min(a, b)
        a, n = odd(a - b), n + 1
    return n


def plus_minus(a, b):
    """Brent and Kung: of a - b and a + b take the one divisible by 4."""
    a, b, n = odd(a), odd(b), 0
    while a != b:
        a, b = max(a, b), min(a, b)
        a, n = odd(a - b if (a - b) % 4 == 0 else a + b), n + 1
    return n


def divstep(a, b):
    """Bernstein and Yang."""
    z = min(v2(a), v2(b))
    a, b = a >> z, b >> z
    if a % 2 == 0:
        a, b = b, a
    d, f, h, n = 1, a, b, 0
    while h:
        if d > 0 and h % 2:
            d, f, h = 1 - d, h, (h - f) // 2
        else:
            d, h = 1 + d, (h + (h % 2) * f) // 2
        n += 1
    return n


def main(runs):
    models = [load(Path(r) / "model.pt") for r in runs]
    limit = models[0][1]["train"]["limit"]
    pool, rng = PairPool(limit, "test"), np.random.default_rng(1)
    pick = []
    for c in CLASSES:
        k = np.flatnonzero((pool.a > pool.b) & (pool.g == c))
        pick.append(rng.choice(k, min(2500, len(k)), replace=False))
    i = np.concatenate(pick)
    a, b, g = pool.a[i], pool.b[i], pool.g[i]
    times = []
    for m, ex in models:
        T = ex["train"]["max_loops"]
        r = NetSystem(m).run(a, b, T, truth=g)
        times.append(solve_time(r["pred"], g, r["p_true"]))
    rho = lambda x, y: [round(float(spearmanr(x[g == c], y[g == c])[0]), 2) for c in CLASSES]
    each = lambda f: np.array([f(int(x), int(y)) for x, y in zip(a, b)])
    known = {n: A.steps(n, a, b) for n in (*A.ITERATIVE, *A.RELATIVES)}
    known.update({"stein, subtractions only": each(subtractions_after_halving), "plus-minus": each(plus_minus),
                  "divstep": each(divstep), "(size of the larger number)": a, "(size of the smaller number)": b})
    mean = np.mean([rankdata(t) for t in times], 0)
    out = {"classes": CLASSES, "between_networks": {f"{Path(runs[x]).name} ~ {Path(runs[y]).name}": rho(times[x], times[y])
                                                    for x, y in itertools.combinations(range(len(runs)), 2)},
           "known": {n: rho(mean, v) for n, v in known.items()}}
    print("rank correlation inside GCD class", *CLASSES, sep="  ")
    for part in ("between_networks", "known"):
        print(part)
        for n, v in out[part].items():
            print(f"  {n:46}", *[f"{x:6.2f}" for x in v])
    return out


if __name__ == "__main__":
    res = main(sys.argv[1:])
    Path("results").mkdir(exist_ok=True)
    Path("results/shared_order.json").write_text(json.dumps(res, indent=1))
