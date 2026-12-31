"""Exploratory probes of trained looped networks. Found on seeds 0 to 2, to be confirmed on others.

  python scripts/probes.py results/recipe1/answer_b2_to1023_s0 ... [--out results/probes.json]

padding      the same test numbers on a canvas with 1 or 2 extra leading zeros
input        after loop t the network is shown the digits of ANOTHER pair. Does it still answer for
             the first pair (it works from its state), or for the second (it keeps reading the input)?
difference   pairs with GCD 1: how often is the answer m when a - b = m * 2^j, for m = 3, 5, 7?
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euclid.data import PairPool, from_digits  # noqa: E402
from euclid.model import NetSystem, load  # noqa: E402


def sample(pool, n):
    i = np.random.default_rng(0).permutation(len(pool))[:n]
    return pool.a[i], pool.b[i], pool.g[i]


def padding(m, T, a, b, g):
    return {extra: round(float((NetSystem(m, m.cfg.width + extra).run(a, b, T)["pred"][-1] == g).mean()), 4)
            for extra in (0, 1, 2)}


@torch.no_grad()
def other_input(m, T, a, b, g, loops=(1, 2, 4, 8)):
    s, r = NetSystem(m), np.random.default_rng(1).permutation(len(a))
    e = m.embed(s._enc(a), s._enc(b))
    other, differ, out = e[torch.as_tensor(r)], g != g[r], {}
    for stop in loops:
        h = torch.zeros_like(e)
        for t in range(T):
            h = m.loop(h, e if t < stop else other, t)
        p = from_digits(m.logits(h).argmax(-1).cpu().numpy(), m.cfg.base)
        out[stop] = {"own": round(float((p == g)[differ].mean()), 4), "other": round(float((p == g[r])[differ].mean()), 4)}
    return out


def difference(m, T, limit):
    te = PairPool(limit, "test")
    k = (te.a > te.b) & (te.g == 1)
    a, b = te.a[k], te.b[k]
    p, d = NetSystem(m).run(a, b, T)["pred"][-1], a - b
    out = {"error rate, all pairs with GCD 1": round(float((p != 1).mean()), 4)}
    for q in (3, 5, 7):
        out[q] = {int(q << j): [round(float((p == q)[d == q << j].mean()), 3), int((d == q << j).sum())]
                  for j in range(9) if (d == q << j).any()}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="")
    q = ap.parse_args()
    res = {}
    for run in q.runs:
        m, ex = load(Path(run) / "model.pt")
        T, limit = ex["train"]["max_loops"], ex["train"]["limit"]
        x = sample(PairPool(limit, "test"), 4000)
        res[Path(run).name] = {"padding": padding(m, T, *x), "input": other_input(m, T, *x),
                               "difference": difference(m, T, limit)}
        print(Path(run).name, json.dumps(res[Path(run).name], indent=1), flush=True)
    if q.out:
        Path(q.out).write_text(json.dumps(res, indent=1))
