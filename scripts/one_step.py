"""How deep must a block be to hold ONE step of each algorithm?

The block sees (a, b) and must output the next pair (x, y). No looping, no GCD.
If a step does not fit into one loop, a network that learned the algorithm would
have to spread it over several loops, and the training budget must allow for that.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euclid import algorithms as A  # noqa: E402
from euclid.data import PairPool, to_digits  # noqa: E402
from euclid.model import LoopedGCD, ModelConfig, pick_device  # noqa: E402
from euclid.train import trace_targets  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--algs", nargs="+", default=list(A.ITERATIVE))
p.add_argument("--layers", nargs="+", type=int, default=[1, 2, 3, 4])
p.add_argument("--limit", type=int, default=128)
p.add_argument("--base", type=int, default=2)
p.add_argument("--steps", type=int, default=4000)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--d", type=int, default=64)
p.add_argument("--threads", type=int, default=0)
p.add_argument("--out", default="results/one_step.jsonl")
q = p.parse_args()
if q.threads:
    torch.set_num_threads(q.threads)
dev, W = pick_device(), int(np.ceil(np.log(q.limit) / np.log(q.base) - 1e-9))
tr, te = PairPool(q.limit, "train", 2.0), PairPool(q.limit, "test", 2.0)
i = np.random.default_rng(0).permutation(len(te))[:4000]
ta, tb = te.a[i], te.b[i]
enc = lambda v: torch.as_tensor(to_digits(v, q.base, W), device=dev)
for L in q.layers:
    for alg in q.algs:
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        m = LoopedGCD(ModelConfig(base=q.base, width=W, d=q.d, layers=L, rel_clip=W, trace_vars=2)).to(dev)
        o = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01, betas=(.9, .98))
        sch = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=q.steps, pct_start=.05)
        t0 = time.time()
        for _ in range(q.steps):
            a, b, _g = tr.sample(q.batch, rng)
            y = torch.as_tensor(trace_targets(alg, a, b, 1, q.base, W)[0], device=dev)
            loss = F.cross_entropy(m.trace_logits(m(enc(a), enc(b), 1)).flatten(0, 2), y.flatten())
            o.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            o.step(); sch.step()
        with torch.no_grad():
            hit = (m.trace_logits(m(enc(ta), enc(tb), 1)).argmax(-1).cpu().numpy()
                   == trace_targets(alg, ta, tb, 1, q.base, W)[0])
        r = dict(alg=alg, layers=L, base=q.base, limit=q.limit, steps=q.steps, d=q.d,
                 exact=float(hit.all((1, 2)).mean()), x_exact=float(hit[..., 0].all(1).mean()),
                 y_exact=float(hit[..., 1].all(1).mean()), seconds=round(time.time() - t0))
        print(r, flush=True)
        with open(q.out, "a") as f:
            f.write(json.dumps(r) + "\n")
