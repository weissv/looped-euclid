"""The planned series. Finished runs are skipped, interrupted ones continue.

  python scripts/experiments.py --list
  python scripts/experiments.py --stage feasibility --root /content/drive/MyDrive/looped-euclid
  python scripts/experiments.py --bench          # speed on this machine, hours per stage
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euclid.model import pick_device  # noqa: E402
from euclid.train import TrainConfig, train  # noqa: E402

BASE = dict(limit=1024, base=2, d=64, layers=2, batch=1024, steps=50_000, min_loops=4, max_loops=16)


def stages():
    s = {
        # 1. Does answer-only training work at all? Read this before paying for anything.
        "feasibility": {"answer_b2_s0": dict(limit=256), "subtractive_plus_answer_b2_s0":
                        dict(supervision="subtractive", answer_from_trace=0, limit=256),
                        "stein_b2_s0": dict(supervision="stein", limit=256)},
        # Recipe change 1: too many pairs to memorise. Nothing else differs from answer_b2.
        "recipe1": {f"answer_b2_to1023_s{i}": dict(limit=1024, seed=i) for i in range(3)},
        # 2. Positive controls: the detector must name the algorithm that was shown.
        "controls": {f"{k}_b2_s{i}": dict(supervision=k, seed=i)
                     for k in ("remainder", "subtractive", "stein") for i in range(3)},
        # Shown the steps, but with a separate answer: does the answer use the steps?
        "separate": {f"{k}_plus_answer_b2_s{i}": dict(supervision=k, answer_from_trace=0, seed=i)
                   for k in ("subtractive", "stein") for i in range(3)},
        # 3. The question itself. Seeds 0 to 2 with the same settings are the stage recipe1.
        "main": {f"answer_b2_s{i}": dict(seed=i) for i in range(3, 10)},
        # 4. Same total depth without weight sharing.
        "untied": {f"untied_b2_s{i}": dict(seed=i, tied=0, min_loops=16) for i in range(5)},
        # The loop, but always 16 times, as in "untied". The two then differ only in sharing the weights (and so in size).
        "loop16": {f"loop16_b2_s{i}": dict(seed=i, min_loops=16) for i in range(5)},
        # Sharing or size? With "untied" (own weights, 1.59 M) and "loop16" (shared, 0.10 M) these two fill the table:
        # own weights with 0.10 M parameters, and shared weights with 1.58 M. The width has to change for that.
        "small": {f"untied_small_b2_s{i}": dict(seed=i, tied=0, min_loops=16, d=16) for i in range(5)},
        # Is width 16 simply too narrow? "small" with shared weights: the same width, depth and loss, only sharing differs.
        "narrow": {f"loop16_narrow_b2_s{i}": dict(seed=i, min_loops=16, d=16) for i in range(5)},
        "big": {f"loop16_big_b2_s{i}": dict(seed=i, min_loops=16, d=256) for i in range(5)},
        # The multiples of 11, 13 and 19 are withheld too. Same seeds as in "main", for a paired comparison.
        # Controls. Stein: the split is learnable at all. Subtraction with a separate answer: can an answer
        # that never was 11, 13 or 19 be read from the state of an algorithm? That one is the fairer control.
        "strict": {**{f"strict_b2_s{i}": dict(seed=i, holdout_multiples=1) for i in (3, 4, 5)},
                   "strict_stein_b2_s3": dict(supervision="stein", seed=3, holdout_multiples=1),
                   "strict_subtractive_plus_answer_b2_s3": dict(supervision="subtractive", answer_from_trace=0, seed=3,
                                                                holdout_multiples=1)},
        # The remaining seeds of the same split: with "strict" ten seeds, as many as with the usual split.
        "strict_more": {f"strict_b2_s{i}": dict(seed=i, holdout_multiples=1, keep_models=1000)
                        for i in (0, 1, 2, 6, 7, 8, 9)},
        # 5. Does the number base choose the algorithm?
        "base": {f"answer_b{b}_s{i}": dict(base=b, seed=i) for b in (3, 10) for i in range(5)},
        # 6. Does the loop budget choose it?
        "budget": {f"answer_b2_T{t}_s{i}": dict(max_loops=t, min_loops=max(1, t // 4), seed=i)
                   for t in (4, 8, 32) for i in range(3)},
    }
    return {k: {n: {**BASE, **c} for n, c in v.items()} for k, v in s.items()}


def bench(seconds=20):
    import tempfile
    dev, out = pick_device(), {}
    for name, kw in (("tied", {}), ("untied", dict(tied=0, min_loops=16)), ("stein", dict(supervision="stein"))):
        with tempfile.TemporaryDirectory() as d:
            c = TrainConfig(**{**BASE, **kw, "steps": 10 ** 6, "eval_every": 10 ** 7, "eval_pairs": 64},
                            out=d, max_minutes=seconds / 60)
            t = time.time()
            train(c, lambda s: None)
            k = torch.load(Path(d) / "checkpoint.pt", weights_only=False)["step"]
            out[name] = (time.time() - t) / k
    print(f"device {dev}" + (f" ({torch.cuda.get_device_name()})" if dev.type == "cuda" else ""))
    total = 0.0
    for st, runs in stages().items():
        h = sum(c["steps"] * (out["untied"] if not c.get("tied", 1) else
                              out["stein"] if c.get("supervision", "answer") != "answer" else out["tied"])
                * (c["min_loops"] + c["max_loops"]) / 2 / (16 if not c.get("tied", 1) else 10)
                for c in runs.values()) / 3600
        total += h
        print(f"  {st:12} {len(runs):3d} runs  ~{h:6.1f} h one after another")
    print(f"  {'all':12} {'':8}  ~{total:6.1f} h   (ms per step: "
          + ", ".join(f"{k} {1000 * v:.0f}" for k, v in out.items()) + ")")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=list(stages()))
    p.add_argument("--only", default="", help="run names containing this text")
    p.add_argument("--run", default="", help="exactly this run")
    p.add_argument("--root", default="runs")
    p.add_argument("--list", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--set", nargs="*", default=[], help="overrides, e.g. steps=2000 batch=256")
    q = p.parse_args()
    if q.bench:
        return bench()
    if q.list or not q.stage:
        for k, v in stages().items():
            print(f"{k}: {', '.join(v)}")
        return
    over = {}
    for kv in q.set:
        k, v = kv.split("=")
        over[k] = type(getattr(TrainConfig(), k))(v)
    from report import examine, show
    for name, cfg in stages()[q.stage].items():
        if q.only not in name or (q.run and name != q.run):
            continue
        out = Path(q.root) / name
        c = TrainConfig(**{**cfg, **over}, out=str(out))
        old = out / "config.json"
        if old.exists():
            z = {**asdict(TrainConfig()), **json.loads(old.read_text())}  # settings added later had the default
            diff = {k: (z.get(k), v) for k, v in asdict(c).items()
                    if k not in ("out", "device", "threads", "max_minutes") and z[k] != v}
            if diff:
                raise SystemExit(f"{name}: existing run has other settings {diff}. Use another --root.")
        if (out / "report.json").exists():
            print(f"{name}: done, skipping")
            continue
        print(f"\n#### {name}", flush=True)
        train(c, lambda s: print(s, flush=True))
        show(examine(out, wide=4 * c.limit if c.tied else 0, device=c.device))


if __name__ == "__main__":
    main()
