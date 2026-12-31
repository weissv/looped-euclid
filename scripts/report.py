"""Full examination of one trained network.

  python scripts/report.py runs/a [--loops 32] [--wide 1024]

Writes report.json next to the model: accuracy by loop budget, the divisor-list
baseline on the same pairs, larger numbers on a wider canvas, and the detector.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euclid import algorithms as A  # noqa: E402
from euclid.data import STRICT_PRIMES, PairPool  # noqa: E402
from euclid.detector import full_report, prime_test  # noqa: E402
from euclid.model import NetSystem, load, pick_device  # noqa: E402


def pick(pool, n, seed=7):
    i = np.random.default_rng(seed).permutation(len(pool))[:n]
    return pool.a[i], pool.b[i], pool.g[i]


def bigger_pairs(lo, hi, n, seed=11):
    """Pairs whose larger member is in [lo, hi), log-uniform GCD."""
    r = np.random.default_rng(seed)
    out = []
    while sum(len(o[0]) for o in out) < n:
        g = np.floor(np.exp(r.random(4 * n) * np.log(30))).astype(np.int64)
        x, y = r.integers(1, hi, (2, 4 * n)) // g
        ok = (x >= 1) & (y >= 1)
        a, b = (x * g)[ok], (y * g)[ok]
        ok = (np.maximum(a, b) >= lo) & (np.maximum(a, b) < hi)
        out.append((a[ok], b[ok]))
    a, b = (np.concatenate([o[i] for o in out])[:n] for i in (0, 1))
    return a, b, np.gcd(a, b)


def examine(run, loops=0, wide=0, device="auto", swap=True, n=6000):
    model, extra = load(Path(run) / "model.pt", pick_device(device))
    t = extra["train"]
    limit, tied = t["limit"], model.cfg.tied
    primes = STRICT_PRIMES if t.get("holdout_multiples") else ()  # older runs do not have the setting
    T = t["max_loops"]
    s = NetSystem(model)
    L = loops or T
    if tied and not loops:  # some networks spoil a finished answer: pick the budget on validation
        a, b, g = pick(PairPool(limit, "val", holdout_primes=primes), 3000)
        p = s.run(a, b, 3 * T)["pred"]
        L = max((T, 3 * T // 2, 2 * T, 3 * T), key=lambda k: ((p[k] == g).mean(), -k))
    rep = {"run": str(run), "step": extra["step"], "train": t, "loops_examined": L}
    a, b, g = pick(PairPool(limit, "test", holdout_primes=primes), n)
    pred = s.run(a, b, max(L, T))["pred"]
    rep["accuracy_by_loops"] = [round(float((p == g).mean()), 4) for p in pred]
    rep["balanced_accuracy"] = float(np.mean([(pred[T][g == c] == c).mean() for c in np.unique(g) if c <= 30]))
    rep["baselines"] = {name: float((A.sieve(a, b, A.smooth_numbers(p, limit)) == g).mean())
                        for name, p in (("always 1", []), ("2", [2]), ("2,3", [2, 3]), ("2,3,5", [2, 3, 5]),
                                        ("2,3,5,7", [2, 3, 5, 7]))}
    seen = [c for c in np.unique(g) if c <= 30]
    rep["balanced_baselines"] = {name: float(np.mean([c in A.smooth_numbers(p, limit) for c in seen]))
                                 for name, p in (("2,3", [2, 3]), ("2,3,5", [2, 3, 5]), ("2,3,5,7", [2, 3, 5, 7]))}
    S = {k: A.steps(k, a, b) for k in A.ITERATIVE}
    rep["accuracy_by_steps"] = {k: {int(v): [round(float((pred[T][S[k] == v] == g[S[k] == v]).mean()), 3),
                                             int((S[k] == v).sum())] for v in np.unique(S[k])[:40]} for k in S}
    if wide and tied:
        rep["bigger_numbers"], lo = [], limit
        while lo < wide:
            hi, w = min(lo * 2, wide), 1
            while model.cfg.base ** w < hi:  # no spare leading zeros: they alone cost up to 13 points
                w += 1
            ws = NetSystem(model, width=w)
            x, y, z = bigger_pairs(lo, hi, 2000)
            p = ws.run(x, y, 4 * T)["pred"]
            rep["bigger_numbers"].append({"range": [lo, hi], "digits": w, **{f"loops_{k}": float((p[k] == z).mean())
                                          for k in (T, 2 * T, 4 * T)},
                                          "sieve_2_3_5_7": float((A.sieve(x, y, A.smooth_numbers([2, 3, 5, 7], hi)) == z).mean())})
            lo = hi
    rep["detector"] = full_report(s, limit=limit, T=L, swap=swap and tied, holdout_primes=primes)
    rep["withheld_primes"] = prime_test(s, limit, L, primes)
    out = Path(run) / "report.json"
    out.write_text(json.dumps(rep, indent=1))
    return rep


def show(rep):
    d, T = rep["detector"], rep["train"]["max_loops"]
    print(f"== {rep['run']}  step {rep['step']}  loops examined {rep['loops_examined']}  supervision {rep['train']['supervision']}  tied {rep['train']['tied']}")
    acc = rep["accuracy_by_loops"]
    print("accuracy by loops:", " ".join(f"{t}:{acc[t]:.3f}" for t in range(0, len(acc), max(1, len(acc) // 12))))
    print("divisor lists    :", " ".join(f"[{k}]:{v:.3f}" for k, v in rep["baselines"].items()))
    print(f"balanced over GCD 1..30: {rep['balanced_accuracy']:.3f}  against lists",
          {k: round(v, 3) for k, v in rep["balanced_baselines"].items()})
    print(f"unseen GCDs: {d['sieve']['unseen_gcd_accuracy']:.3f}"
          f"   known divisors: {d['sieve']['known']}")
    for p, q in rep["withheld_primes"].items():
        more = (f"  larger multiples {q['multiples']:.3f}, factor {p} dropped {q['dropped']:.3f}  copying {q['copying']:.3f}"
                if q["multiples"] is not None else "")
        print(f"  GCD {p}: {q['accuracy']:.3f}  answers 1: {q['ones']:.3f}{more}")
    for r in rep.get("bigger_numbers", []):
        print("  numbers in", r["range"], {k: round(v, 3) for k, v in r.items() if k not in ("range", "digits")})
    t = d["timing"]
    print("timing rho:", {k: round(v, 2) for k, v in t["rho"].items()}, "margin", round(t["margin"], 2),
          "| median solve loop", t["median_solve_time"])
    for k, p in (d["swap"] or {}).items():
        if p:
            print(f"  digit swap {k:12} hit {p['hit']:.2f} chance {p['chance']:.2f} (loop {p['loop']}, step {p['step']}, "
                  f"n={p['n']})  best step by loop {p['best_step_by_loop']}")
    print("sieve:", {k: v for k, v in d["sieve"].items() if k != "known"})
    print("VERDICT:", d["verdict"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--loops", type=int, default=0)
    p.add_argument("--wide", type=int, default=0)
    p.add_argument("--device", default="auto")
    q = p.parse_args()
    for run in q.runs:
        show(examine(run, q.loops, q.wide, q.device))
