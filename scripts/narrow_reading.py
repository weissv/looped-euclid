"""Reads the stage "narrow" by the rules in PROTOCOL.md. Written before the run.

  python scripts/narrow_reading.py runs/narrow

Same measures and thresholds as scripts/loop_reading.py: everything at 16 loops, unseen GCDs are the mean of the last
three evaluations in the training log. "small" and "narrow" have the same width, depth and loss. Only sharing differs.
"""
import sys

from loop_reading import HERE, group, passed

MARGIN = 0.10


def verdict(k, n):
    if n != 5:
        return f"{n} of 5 networks present, no reading"
    return ("width 16 is enough with shared weights, so a lack of width does not explain the failure of small" if k >= 4 else
            "width 16 is too narrow for this recipe, small says nothing about sharing" if k == 0 else
            "width 16 can be enough, the comparison with small stays open")


def ahead(new, old):
    """Every new network beats every old one on unseen GCDs by at least MARGIN. Read only if fewer than 4 pass."""
    return min(r["unseen"] for r in new) >= max(r["unseen"] for r in old) + MARGIN


if __name__ == "__main__":
    groups = {"own weights, width 16, 0.10 M": group(HERE / "results/small"),
              "shared weights, width 64, 0.10 M": group(HERE / "results/loop16"),
              "shared weights, width 16, 0.007 M": group(sys.argv[1])}
    for name, rows in groups.items():
        print(f"{name}: {sum(map(passed, rows))} of {len(rows)} pass")
        for r in rows:
            print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{v:24}" for k, v in r.items())
                  + f"  train-test={r['train'] - r['test']:+.3f}")
    small, _, new = groups.values()
    k = sum(map(passed, new))
    print("reading:", verdict(k, len(new)))
    if len(new) == 5 and k < 4:
        print("partial sign that sharing helps at width 16:", "yes" if ahead(new, small) else "no")
