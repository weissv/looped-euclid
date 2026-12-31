"""Which GCD algorithm is a looped system running?

Three independent lines of evidence.

1. Timing (`timing_test`). For each pair, the first loop from which the system is
   right and stays right. Within one GCD class, is that time explained by the step
   count of remainder Euclid, subtraction or Stein, over and above operand size?
2. Errors (`sieve_test`). Does the answer depend on the pair only through its GCD,
   as "largest known divisor" would, and are unseen GCDs impossible for it?
3. Intervention (`swap_test`). Glue the low digits of one pair's state to the high digits
   of another's. Algorithm X predicts one exact answer, usually a wrong one.

The thresholds in RULES were set on simulators.py and are fixed in PROTOCOL.md.
"""
from __future__ import annotations

import numpy as np

from . import algorithms as A

RULES = {"min_accuracy": 0.90, "min_rho": 0.60, "min_margin": 0.10,
         "swap_hit": 0.50, "swap_over_chance": 0.30, "swap_lead": 0.15, "sieve_agreement": 0.95}


# ---------------------------------------------------------------- 1. timing
def solve_time(pred, truth, p_true=None, conf=0.9):
    """First loop from which the answer is right (and confident) to the end.
    Pairs never solved get T + 1."""
    ok = pred == truth[None]
    if p_true is not None:
        ok &= p_true >= conf
    stays = np.flip(np.logical_and.accumulate(np.flip(ok, 0), 0), 0)
    return np.where(stays.any(0), stays.argmax(0), ok.shape[0])


def _rank(v):
    from scipy.stats import rankdata
    r = rankdata(v)
    return (r - r.mean()) / (r.std() + 1e-12)


def _partial(t, s, controls):
    X = np.column_stack([np.ones(len(t)), *controls])
    res = [v - X @ np.linalg.lstsq(X, v, rcond=None)[0] for v in (t, s)]
    den = np.sqrt((res[0] ** 2).sum() * (res[1] ** 2).sum())
    return float((res[0] * res[1]).sum() / den) if den > 1e-9 else 0.0


def _rhos(t, S, a, b, g):
    """Per algorithm: size-controlled rank correlation, averaged over GCD classes
    and weighted by class size. Classes with constant solve time count as zero."""
    num, den = {n: 0.0 for n in S}, 0
    for c in np.unique(g):
        m = g == c
        if m.sum() < 30:
            continue
        den += m.sum()
        if np.ptp(t[m]) == 0:
            continue
        ctl = [_rank(a[m]), _rank(b[m])]
        rt = _rank(t[m])
        for n in S:
            num[n] += m.sum() * _partial(rt, _rank(S[n][m]), ctl)
    return {n: num[n] / max(den, 1) for n in S}


def timing_test(system, a, b, T, n_boot=200, seed=0, conf=0.9):
    g = np.gcd(a, b)
    r = system.run(a, b, T, truth=g)
    t = solve_time(r["pred"], g, r["p_true"], conf)
    S = {n: A.steps(n, a, b) for n in A.ITERATIVE}
    rho = _rhos(t, S, a, b, g)
    order = sorted(rho, key=rho.get, reverse=True)
    rng = np.random.default_rng(seed)
    margins, tops = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        q = _rhos(t[i], {n: S[n][i] for n in S}, a[i], b[i], g[i])
        tops.append(q[order[0]])
        margins.append(q[order[0]] - max(q[n] for n in order[1:]))
    return {"accuracy": float((r["pred"][-1] == g).mean()),
            "solved": float((t <= T).mean()), "rho": {k: float(v) for k, v in rho.items()}, "best": order[0],
            "rho_ci": [float(v) for v in np.percentile(tops, [2.5, 97.5])],
            "margin": float(rho[order[0]] - rho[order[1]]),
            "margin_ci": [float(v) for v in np.percentile(margins, [2.5, 97.5])],
            "median_solve_time": float(np.median(t)), "solve_time_iqr":
            [float(v) for v in np.percentile(t, [25, 75])]}


# ---------------------------------------------------------------- 2. errors
def sieve_test(system, a, b, T, unseen=None):
    """Fit the best divisor list on half of the pairs and score it on the other half."""
    g = np.gcd(a, b)
    pred = system.run(a, b, T)["pred"][-1]
    half = np.arange(len(a)) % 2 == 0
    known = []
    for c in np.unique(g[half]):
        m = half & (g == c)
        if (pred[m] == c).mean() >= 0.5:
            known.append(int(c))
    guess = A.sieve(a, b, known or [1])
    wrong = pred != g
    out = {"known": known, "agreement": float((guess[~half] == pred[~half]).mean()),
           "accuracy": float((~wrong).mean()),
           "wrong_is_divisor": float((g[wrong] % np.maximum(pred[wrong], 1) == 0).mean())
           if wrong.any() else None, "n_wrong": int(wrong.sum())}
    if wrong[~half].any():
        out["agreement_on_errors"] = float((guess == pred)[~half & wrong].mean())
    if unseen is not None:
        ua, ub = unseen
        out["unseen_gcd_accuracy"] = float((system.run(ua, ub, T)["pred"][-1] == np.gcd(ua, ub)).mean())
    return out


def prime_test(system, limit, T, holdout_primes=()):
    """Withheld GCDs prime by prime. Pairs where copying the smaller number is enough count only in `copying`.

    accuracy    right answers when the GCD is p itself
    multiples   right answers when it is a larger multiple of p (only if those were withheld too)
    ones        answers 1 when the GCD is p. Says little: 1 is also the default of an unsure network.
    dropped     among larger multiples of p: answers equal to the GCD without its factors p, such as 3
                for 33. A network that checks each prime on its own does this for an unknown prime.
    copying     right answers when one number divides the other. If these fail too, the network avoids
                the answer itself, and a low `accuracy` says nothing about how it computes.
    """
    from .data import STRICT_PRIMES, PairPool
    u = PairPool(limit, "unseen_gcd", holdout_primes=holdout_primes)
    k = (u.a % u.b != 0) & (u.b % u.a != 0)
    g = u.g
    pred, out = system.run(u.a, u.b, T)["pred"][-1], {}
    mean = lambda v: float(v.mean()) if v.size else None
    for p in STRICT_PRIMES:
        one, more, rest = k & (g == p), k & (g % p == 0) & (g > p), g.copy()
        if not one.any():
            continue
        while (rest % p == 0).any():
            rest = np.where(rest % p == 0, rest // p, rest)
        more_than_p = more & (rest > 1)
        out[p] = {"n": int(one.sum()), "accuracy": mean((pred == g)[one]), "ones": mean((pred == 1)[one]),
                  "n_multiples": int(more.sum()), "multiples": mean((pred == g)[more]),
                  "dropped": mean((pred == rest)[more_than_p]),
                  "copying": mean((pred == g)[~k & (g % p == 0)])}
    return out


# ---------------------------------------------------------------- 3. intervention
def _hybrid(u, v, cut, base):
    """Digits below `cut` from u, the rest from v."""
    m = base ** cut
    return u % m + v // m * m


def swap_test(system, a, b, T, loops=(1, 2, 3, 4), max_step=8, seed=0, draws=3000):
    """Cut the canvas between two digits and glue the state of pair A to that of pair B.

    If after loop t the state holds (x, y) of algorithm X at step s, the glued state holds
    two numbers that we can write down, and the network must answer with their GCD. No probe
    is fitted: the prediction is exact and parameter-free, except for which step s belongs to
    loop t. That alignment is chosen on one half of the pairs and scored on the other.

    hit      share of outputs equal to the prediction
    chance   the same after shuffling the predictions among the cases
    Cases where the prediction equals gcd(A) or gcd(B) are left out.
    "input" is the null hypothesis: the state just stores the two operands.
    """
    rng = np.random.default_rng(seed)
    g, base, W = np.gcd(a, b), system.base, system.width
    r = system.run(a, b, max(loops), states=True)
    half = np.arange(len(a)) % 2

    def attempt(u, v, k, live, t, part):
        pool = np.flatnonzero(live & (half == part))
        if len(pool) < 100:
            return None
        A_, B_ = rng.choice(pool, draws), rng.choice(pool, draws)
        cut = rng.integers(1, W, draws)
        hu, hv = _hybrid(u[A_], u[B_], cut, base), _hybrid(v[A_], v[B_], cut, base)
        want = np.gcd(hu, hv)
        ok = (hu > 0) & (hv > 0) & (want != g[A_]) & (want != g[B_])
        if k is not None:  # algorithms keep x >= y; Stein's removed factors must come from A
            ok &= (hu >= hv) & (cut >= np.maximum(k[A_], k[B_]))
        A_, B_, cut, want = A_[ok], B_[ok], cut[ok], want[ok]
        if len(want) < 100:
            return None
        H = r["states"][t][A_].reshape(len(A_), W + 2, -1).copy()
        D = r["states"][t][B_].reshape(H.shape)
        m = np.arange(W + 2)[None] > cut[:, None]  # token p holds digit p - 1
        H[m] = D[m]
        out = system.resume(H.reshape(len(A_), -1), a[A_], b[A_], t, T - t)
        return {"n": int(len(want)), "hit": float((out == want).mean()),
                "chance": float((out == rng.permutation(want)).mean())}

    res = {}
    for name in (*A.ITERATIVE, *A.RELATIVES, "input"):
        if name == "input":
            at = {0: (a, b, None, np.ones(len(a), bool))}
        else:
            X, Y, K = A.trace(name, a, b, max_step)
            at = {s: (X[s] << K[s], Y[s] << K[s], K[s], (Y[s] > 0) & (X[s] != Y[s]))
                  for s in range(1, max_step + 1)}
        per_loop = {}
        for t in loops:
            tries = {s: attempt(*v, t, 0) for s, v in at.items()}
            tries = {s: q for s, q in tries.items() if q}
            if tries:
                s = max(tries, key=lambda z: tries[z]["hit"])
                per_loop[t] = (s, tries[s]["hit"])
        if not per_loop:
            res[name] = None
            continue
        t = max(per_loop, key=lambda z: per_loop[z][1])
        s = per_loop[t][0]
        q = attempt(*at[s], t, 1)
        res[name] = q and {"loop": t, "step": s, **q,
                           "best_step_by_loop": {z: [v[0], round(v[1], 3)] for z, v in per_loop.items()}}
    return res


# ---------------------------------------------------------------- verdict
def verdict(timing, sieve, swap=None, rules=RULES):
    """`overall` is a bare algorithm name only when timing and intervention agree."""
    v = {"timing": "undetermined", "swap": "undetermined"}
    if timing["rho_ci"][0] >= rules["min_rho"] and timing["margin_ci"][0] >= rules["min_margin"]:
        v["timing"] = timing["best"]
    if swap:
        ok = {n: q["hit"] for n, q in swap.items() if q}
        if ok:
            top = max(ok, key=ok.get)
            lead = ok[top] - max([h for n, h in ok.items() if n != top], default=0)
            if (ok[top] >= rules["swap_hit"] and lead >= rules["swap_lead"]
                    and ok[top] - swap[top]["chance"] >= rules["swap_over_chance"]):
                v["swap"] = top
    errs = sieve.get("agreement_on_errors")
    v["sieve"] = bool(sieve["agreement"] >= rules["sieve_agreement"] and sieve["n_wrong"] >= 50
                      and errs is not None and errs >= 0.8 and sieve.get("unseen_gcd_accuracy", 0) < 0.2)
    named = v["swap"] in A.ITERATIVE
    if v["sieve"] and v["timing"] == "undetermined":
        v["overall"] = "sieve"
    elif timing["accuracy"] < rules["min_accuracy"]:
        v["overall"] = "not learned"
    elif named and v["timing"] == v["swap"]:
        v["overall"] = v["timing"]
    elif named and v["timing"] == "undetermined":
        v["overall"] = f"{v['swap']} steps, early answer"
    elif v["timing"] != "undetermined" and not named:
        v["overall"] = f"{v['timing']} (timing only)"
    else:
        v["overall"] = "undetermined"
    return v


def full_report(system, limit=256, T=32, per_class=400, seed=0, swap=True, n_boot=200, holdout_primes=()):
    from .data import PairPool, diagnostic_pairs
    a, b, g = diagnostic_pairs(limit, "test", per_class=per_class, seed=seed)
    perm = np.random.default_rng(seed).permutation(len(a))
    a, b = a[perm], b[perm]
    u = PairPool(limit, "unseen_gcd", holdout_primes=holdout_primes)
    # If one number divides the other, copying the smaller one is enough: leave those out.
    k = (u.a % u.b != 0) & (u.b % u.a != 0)
    unseen = (u.a[k], u.b[k])
    # errors are scored on every GCD, not only on the classes used for timing
    te = PairPool(limit, "test", holdout_primes=holdout_primes)
    i = np.random.default_rng(seed).permutation(len(te))[:8000]
    tm = timing_test(system, a, b, T, n_boot=n_boot, seed=seed)
    sv = sieve_test(system, te.a[i], te.b[i], T, unseen)
    sw = None
    if swap:
        # Any pair will do here, trained on or not: the question is what the state holds.
        al = PairPool(limit, "all")
        q = np.random.default_rng(seed + 1).permutation(len(al))[:12000]
        sw = swap_test(system, al.a[q], al.b[q], T, seed=seed)
    return {"timing": tm, "sieve": sv, "swap": sw, "verdict": verdict(tm, sv, sw)}
