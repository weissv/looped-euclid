"""Reads the stage "big" by the rules in PROTOCOL.md. Written before the run.

  python scripts/big_reading.py runs/big

Same measures and thresholds as scripts/loop_reading.py: everything at 16 loops, unseen GCDs are the mean of the last
three evaluations in the training log. Training pairs: the sample in the last line of the log. A network that does not pass
"memorises" if it is right on at least 95% of its training pairs, or better on them than on test pairs by GAP.
"""
import sys

from loop_reading import HERE, LEARNED, group, passed

GAP = 0.05


def verdict(rows):
    k, n = sum(map(passed, rows)), len(rows)
    if n != 5:
        return f"{n} of 5 networks present, no reading"
    if k >= 4:
        return "1.58 M parameters do not stop a looped network, the number of parameters alone does not explain the failure of untied"
    if k >= 2:
        return "open"
    memorises = sum(r["train"] >= LEARNED or r["train"] - r["test"] >= GAP for r in rows if not passed(r))
    return ("fails by memorising, as untied does, so sharing helps in small networks only and the claim has to say so" if memorises >= 4 else
            "does not fit its training pairs, so this recipe does not suit width 256 and the question of size stays open"
            if memorises <= 1 else "few pass, for mixed reasons, open")


if __name__ == "__main__":
    groups = {"own weights, width 64, 1.59 M": group(HERE / "results/untied"),
              "shared weights, width 64, 0.10 M": group(HERE / "results/loop16"),
              "shared weights, width 256, 1.58 M": group(sys.argv[1])}
    for name, rows in groups.items():
        print(f"{name}: {sum(map(passed, rows))} of {len(rows)} pass")
        for r in rows:
            print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{v:24}" for k, v in r.items())
                  + f"  train-test={r['train'] - r['test']:+.3f}")
    print("reading:", verdict(groups["shared weights, width 256, 1.58 M"]))
