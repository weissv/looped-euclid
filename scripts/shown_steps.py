"""A network that was shown the steps: are its steps right, and does its answer wait for them?

  python scripts/shown_steps.py results/pilot/subtraction_plus_answer
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euclid import algorithms as A  # noqa: E402
from euclid.data import PairPool, from_digits, to_digits  # noqa: E402
from euclid.model import NetSystem, load  # noqa: E402

run = Path(sys.argv[1])
m, extra = load(run / "model.pt")
t = extra["train"]
T, alg = t["max_loops"], t["supervision"]
pool = PairPool(t["limit"], "test")
a, b, g = pool.a, pool.b, pool.g
enc = lambda v: torch.as_tensor(to_digits(v, t["base"], m.cfg.width))
with torch.no_grad():
    _, hs = m(enc(a), enc(b), T, keep=True)
    xy = np.stack([from_digits(m.trace_logits(h).argmax(-1).permute(0, 2, 1).numpy(), t["base"]) for h in hs[1:]])
x, y, k = A.trace(alg, a, b, T)
right = (xy[..., 0] == (x[1:] << k[1:])) & (xy[..., 1] == (y[1:] << k[1:]))
pred = NetSystem(m).run(a, b, T)["pred"]
need = A.steps(alg, a, b)
late = (need > T) & (g > 1)
size = {}
for j in range(1, T + 1):
    live = (y[j] > 0) & (x[j] != y[j]) & (g > 1)
    now = x[j] << k[j]
    size[j] = {f"{lo}..{2 * lo - 1}": [round(float((pred[j] == g)[q].mean()), 2), int(q.sum())]
               for lo in (8, 16, 32, 64) if (q := live & (now >= lo) & (now < 2 * lo)).sum() >= 30}
share = lambda v: round(float(v.mean()), 3) if v.size else None
out = {"algorithm_shown": alg, "loops": T, "pairs": len(a),
       "steps_right_by_loop": [share(v) for v in right],
       "answer_right_by_loop": [share(p == g) for p in pred],
       "algorithm_finished_by_loop": [share(need <= j) for j in range(T + 1)],
       "share_of_pairs_needing_more_steps_than_loops": share(need > T),
       "answer_right_on_those_with_gcd_above_1": share((pred[T] == g)[late]), "how_many": int(late.sum()),
       "unfinished_with_gcd_above_1_right_by_size_of_current_number": size}
(run / "shown_steps.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
