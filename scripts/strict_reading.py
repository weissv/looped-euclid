"""Reads the stage "strict_more" by the rules in PROTOCOL.md. Written before the run.

  python scripts/strict_reading.py runs/strict_more [--curves]

--curves   also accuracy on GCD 11, 13 and 19 for every model kept on the way (a few minutes)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euclid.data import STRICT_PRIMES  # noqa: E402
from euclid.detector import prime_test  # noqa: E402
from euclid.model import NetSystem, load  # noqa: E402
from probes import difference  # noqa: E402

LEARNED, CARRIES, PRIMEWISE, DROPPED, LOSS = 0.95, 0.50, 0.20, 0.80, 0.10


def loss_after_peak(rows):
    """Withheld GCDs in the log: best mean of three evaluations in a row, minus the last such mean."""
    rows = {r["step"]: r for r in rows}
    steps = sorted(rows)
    three = lambda key: np.convolve([rows[s][key] for s in steps], np.ones(3) / 3, "valid")
    u, v = three("unseen_strict"), three("val")
    i = int(u.argmax())
    return {"peak": u[i], "peak_step": steps[i + 1], "end": u[-1], "loss": u[i] - u[-1], "val_change": v[-1] - v[i]}


def pattern(run):
    m, ex = load(run / "model.pt")
    d = difference(m, ex["train"]["max_loops"], ex["train"]["limit"])[3]
    share = lambda ks: sum(d[k][0] * d[k][1] for k in ks) / sum(d[k][1] for k in ks)
    return share((6, 12, 24)), share((3, 96, 192))


def read(run):
    r = json.loads((run / "report.json").read_text())
    w = r["withheld_primes"]
    small, large = pattern(run)
    return {"run": run.name, "test": r["accuracy_by_loops"][r["train"]["max_loops"]],
            "mean": float(np.mean([v["accuracy"] for v in w.values()])),
            "dropped": float(np.mean([v["dropped"] for v in w.values()])),
            **loss_after_peak([json.loads(x) for x in open(run / "log.jsonl")]), "answer3": small, "answer3_large": large}


def verdicts(rows):
    ok = [r for r in rows if r["test"] >= LEARNED]
    n, out = len(ok), {}
    out["1 learned"] = f"{n} of {len(rows)}: " + ("the missing examples hinder learning" if n <= 3 else
                                                  "no sign that they do" if n >= 6 else "open")
    if n < 3:
        return {**out, "2 to 4": "fewer than three networks learned, no reading"}
    carry = sum(r["mean"] >= CARRIES for r in ok)
    prime = sum(r["mean"] <= PRIMEWISE and r["dropped"] >= DROPPED for r in ok)
    lost = sum(r["loss"] >= LOSS and r["val_change"] >= -0.01 for r in ok)
    same = sum(r["answer3"] >= 0.25 and r["answer3_large"] <= 0.05 for r in ok)
    out["2 withheld primes"] = f"{carry} of {n} at least 50%, {prime} prime by prime: " + (
        "carries over" if 3 * carry >= 2 * n else "prime by prime" if 3 * prime >= 2 * n else "mixed")
    out["3 lost again"] = f"{lost} of {n}: " + ("confirmed" if 2 * lost >= n else "not confirmed" if lost == 0 else "mixed")
    out["4 same mistake"] = f"{same} of {n}: " + ("confirmed" if 3 * same >= 2 * n else "not confirmed")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--curves", action="store_true")
    q = ap.parse_args()
    runs = sorted(p.parent for p in Path(q.root).glob("strict_b2_s*/report.json"))
    rows = [read(r) for r in runs]
    for r in rows:
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    for k, v in verdicts(rows).items():
        print(f"{k}: {v}")
    if q.curves:
        for r in runs:
            for p in sorted((r / "models").glob("*.pt")):
                m, ex = load(p)
                w = prime_test(NetSystem(m), ex["train"]["limit"], ex["train"]["max_loops"], STRICT_PRIMES)
                print(r.name, ex["step"], *(f"{x}:{v['accuracy']:.3f}" for x, v in w.items()), flush=True)
