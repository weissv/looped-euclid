"""Where does the shared mistake come from? The answer 3 for pairs with GCD 1, by the difference a - b.

  python scripts/mistake.py results/untied/untied_b2_s0 ... [--out results/mistake.json]
  python scripts/mistake.py --data        what the training examples with that difference suggest

Rule in PROTOCOL.md: at least 25% for differences 6, 12, 24 and at most 5% for 3, 96, 192.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euclid.data import PairPool  # noqa: E402
from euclid.model import NetSystem, load  # noqa: E402

SMALL, OTHER = (6, 12, 24), (3, 96, 192)


def groups(d):
    small, other, three = np.isin(d, SMALL), np.isin(d, OTHER), d % 3 == 0
    return {"6, 12, 24": small, "3, 96, 192": other, "other multiples of 3": three & ~small & ~other, "not a multiple of 3": ~three}


def mistake(run):
    m, ex = load(Path(run) / "model.pt")
    te = PairPool(ex["train"]["limit"], "test")
    k = (te.a > te.b) & (te.g == 1)
    a, b = te.a[k], te.b[k]
    p = NetSystem(m).run(a, b, ex["train"]["max_loops"])["pred"][-1]
    out = {n: [round(float((p == 3)[i].mean()), 4), int(i.sum())] for n, i in groups(a - b).items()}
    return {**out, "wrong, all pairs with GCD 1": round(float((p != 1).mean()), 4),
            "shown": bool(out["6, 12, 24"][0] >= 0.25 and out["3, 96, 192"][0] <= 0.05)}


def data(limit=1024):
    """Training examples with a - b = q * 2^j and at least one odd number: share of GCD q and of GCD 1."""
    tr = PairPool(limit, "train")
    d, odd = np.abs(tr.a - tr.b), (tr.a % 2 == 1) | (tr.b % 2 == 1)
    w = 1 / tr.g / np.bincount(tr.g)[tr.g]  # P(g) ~ 1/g, uniform inside a class
    for q in (3, 5, 7):
        for j in range(8):
            k = (d == q << j) & odd
            if k.any():
                s = [w[k & (tr.g == g)].sum() / w[k].sum() for g in (q, 1)]
                print(f"a - b = {q << j:4d}   GCD {q}: {s[0]:.3f}   GCD 1: {s[1]:.3f}   pairs: {k.sum()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--data", action="store_true")
    ap.add_argument("--out", default="")
    q = ap.parse_args()
    torch.set_num_threads(4)
    if q.data:
        data()
    res = {}
    for run in q.runs:
        r = res["/".join(Path(run).parts[-2:])] = mistake(run)
        print(f"{'/'.join(Path(run).parts[-2:]):40}", json.dumps(r), flush=True)
    if q.out:
        Path(q.out).write_text(json.dumps(res, indent=1))
