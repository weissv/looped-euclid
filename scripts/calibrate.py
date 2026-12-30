"""Run the detector on programs whose algorithm is known. No training involved."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euclid import algorithms as A  # noqa: E402
from euclid import simulators as S  # noqa: E402
from euclid.detector import full_report  # noqa: E402

CASES = {
    "remainder": (lambda s: S.IterativeSim("remainder", seed=s), "remainder"),
    "remainder x2 per loop": (lambda s: S.IterativeSim("remainder", 2, seed=s), "remainder"),
    "remainder, 5% errors": (lambda s: S.IterativeSim("remainder", flip=.05, seed=s), "remainder"),
    "subtractive": (lambda s: S.IterativeSim("subtractive", seed=s), "subtractive"),
    "subtractive x4 per loop": (lambda s: S.IterativeSim("subtractive", 4, seed=s), "subtractive"),
    "stein": (lambda s: S.IterativeSim("stein", seed=s), "stein"),
    "stein x2 per loop": (lambda s: S.IterativeSim("stein", 2, seed=s), "stein"),
    "sieve {2,3}": (lambda s: S.SieveSim(A.smooth_numbers([2, 3], 255), seed=s), "sieve"),
    "sieve {2,3,5,7}": (lambda s: S.SieveSim(A.smooth_numbers([2, 3, 5, 7], 255), 4, seed=s), "sieve"),
    "subtraction, answers early": (lambda s: S.IterativeSim("subtractive", early=3, seed=s), "subtractive steps, early answer"),
    "stein, answers early": (lambda s: S.IterativeSim("stein", early=3, seed=s), "stein steps, early answer"),
    "lookup table": (lambda s: S.DelaySim(seed=s), "unconfirmed"),
    "trap: just stores the input": (lambda s: S.InputHolderSim(seed=s), "unconfirmed"),
    "trap: delay by size": (lambda s: S.DelaySim("size", seed=s), "unconfirmed"),
    "trap: delay by ratio": (lambda s: S.DelaySim("ratio", seed=s), "unconfirmed"),
    "relative: centered Euclid": (lambda s: S.IterativeSim("centered", seed=s), "unconfirmed"),
    "relative: shift and subtract": (lambda s: S.IterativeSim("shift", seed=s), "unconfirmed"),
    "mixture remainder/Stein": (lambda s: S.MixtureSim(seed=s), "unconfirmed"),
}

def confirmed(overall):
    """Verdicts that count as a claim. "Timing only" and "undetermined" do not."""
    return overall if overall in (*A.ITERATIVE, "sieve") or "early answer" in overall else "unconfirmed"


if __name__ == "__main__":
    out, T = {}, 32
    print(f"{'program':34}{'acc':>6}{'rem':>7}{'sub':>7}{'stein':>7}{'margin':>8} | "
          f"{'digit swap: rem sub stein input':30}| {'sieve':>6}{'unseen':>8} | verdict")
    for name, (make, want) in CASES.items():
        t0 = time.time()
        r = full_report(make(0), T=T)
        out[name] = {"expected": want, **r}
        rho, p, sv = r["timing"]["rho"], r["swap"], r["sieve"]
        hits = " ".join(f"{p[n]['hit']:.2f}" if p[n] else " -  " for n in (*A.ITERATIVE, "input"))
        print(f"{name:34}{r['timing']['accuracy']:6.2f}" + "".join(f"{rho[n]:7.2f}" for n in A.ITERATIVE)
              + f"{r['timing']['margin']:8.2f} | {hits:30}| {sv['agreement']:6.2f}{sv['unseen_gcd_accuracy']:8.2f} | "
              f"{r['verdict']['overall']}  [{'ok' if confirmed(r['verdict']['overall']) == want else 'expected ' + want}] "
              f"{time.time() - t0:.0f}s", flush=True)
    Path("results").mkdir(exist_ok=True)
    json.dump(out, open("results/calibration.json", "w"), indent=1)
