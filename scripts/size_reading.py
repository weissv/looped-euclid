"""Reads the stage "small" by the rules in PROTOCOL.md. Written before the run.

  python scripts/size_reading.py runs/small

Same measures and thresholds as scripts/loop_reading.py: everything at 16 loops, unseen GCDs are the mean of the last
three evaluations in the training log.
"""
import sys

from loop_reading import HERE, group, passed


def verdict(k, n):
    if n != 5:
        return f"{n} of 5 networks present, no reading"
    return ("a small size is enough without sharing, the claim about sharing falls" if k >= 4 else
            "a small size alone is not enough, a lack of width is not excluded" if k <= 1 else "open")


if __name__ == "__main__":
    groups = {"own weights, 1.59 M": group(HERE / "results/untied"), "shared weights, 0.10 M": group(HERE / "results/loop16"),
              "own weights, 0.10 M": group(sys.argv[1])}
    for name, rows in groups.items():
        print(f"{name}: {sum(map(passed, rows))} of {len(rows)} pass")
        for r in rows:
            print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{v:24}" for k, v in r.items())
                  + f"  train-test={r['train'] - r['test']:+.3f}")
    new = groups["own weights, 0.10 M"]
    print("reading:", verdict(sum(map(passed, new)), len(new)))
