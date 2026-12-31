"""Reads the stage "loop16" by the rules in PROTOCOL.md. Written before the run.

  python scripts/loop_reading.py runs/loop16

Every number is taken at 16 loops. Unseen GCDs: mean of the last three evaluations in the training log.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
LEARNED, UNSEEN = 0.95, 0.80


def read(run):
    r = json.loads((run / "report.json").read_text())
    log = {x["step"]: x for x in map(json.loads, open(run / "log.jsonl"))}
    last = sorted(log)[-3:]
    return {"run": run.name, "test": r["accuracy_by_loops"][r["train"]["max_loops"]],
            "unseen": float(np.mean([log[s]["unseen_strict"] for s in last])),
            "train": log[last[-1]]["train"], "balanced": r["balanced_accuracy"]}


def group(root):
    return [read(p.parent) for p in sorted(Path(root).glob("*/report.json"))]


def passed(r):
    return r["test"] >= LEARNED and r["unseen"] >= UNSEEN


def verdict(k, n):
    if n != 5:
        return f"{n} of 5 networks present, no reading"
    return ("the random number of loops is not needed" if k >= 4 else
            "without the random number of loops the result does not hold" if k <= 1 else "open")


if __name__ == "__main__":
    groups = {"no sharing, always 16": group(HERE / "results/untied"),
              "loop, 4 to 16": group(HERE / "results/recipe1") + group(HERE / "results/main"),
              "loop, always 16": group(sys.argv[1])}
    for name, rows in groups.items():
        print(f"{name}: {sum(map(passed, rows))} of {len(rows)} pass")
        for r in rows:
            print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{v:24}" for k, v in r.items()))
    new = groups["loop, always 16"]
    print("reading:", verdict(sum(map(passed, new)), len(new)))
