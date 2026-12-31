"""Gather every report.json under a folder into one table and one figure.

  python scripts/collect.py --root runs --out results/main
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--root", default="runs")
p.add_argument("--out", default="results/summary")
q = p.parse_args()
rows, logs = [], {}
for d in sorted(x.parent for x in Path(q.root).rglob("config.json")):
    if (d / "log.jsonl").exists():
        logs[d.name] = [json.loads(s) for s in open(d / "log.jsonl")]
    if not (d / "report.json").exists():
        rows.append({"run": d.name, "verdict": "NOT FINISHED"})
        continue
    r = json.loads((d / "report.json").read_text())
    det, T = r["detector"], r["train"]["max_loops"]
    row = {"run": d.name, "shown": r["train"]["supervision"], "verdict": det["verdict"]["overall"],
           "accuracy": r["accuracy_by_loops"][T], "balanced": round(r["balanced_accuracy"], 3),
           "list_2_3": round(r["baselines"]["2,3"], 3), "balanced_list_2_3": round(r["balanced_baselines"]["2,3"], 3),
           "unseen_gcd": round(det["sieve"]["unseen_gcd_accuracy"], 3)}
    row.update({f"gcd_{p}": round(v["accuracy"], 3) for p, v in r.get("withheld_primes", {}).items()})
    row.update({f"dropped_{p}": round(v["dropped"], 3) for p, v in r.get("withheld_primes", {}).items()
                if v["dropped"] is not None})
    row.update({f"rho_{k}": round(v, 2) for k, v in det["timing"]["rho"].items()})
    row.update({f"swap_{k}": round(v["hit"], 2) for k, v in (det["swap"] or {}).items() if v})
    if r.get("bigger_numbers"):
        last = r["bigger_numbers"][-1]
        row["bigger_1x"], row["bigger_4x"] = (round(last[f"loops_{k * T}"], 3) for k in (1, 4))
    rows.append(row)
if not rows:
    raise SystemExit(f"no runs under {q.root}")
keys = list(dict.fromkeys(k for r in rows for k in r))
Path(q.out).parent.mkdir(parents=True, exist_ok=True)
with open(q.out + ".csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys)
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print("  ".join(f"{k}={v}" for k, v in r.items()))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, l in logs.items():
    for x, key in zip(ax, ("balanced", "unseen_strict")):
        x.plot([z["step"] for z in l], [z.get(key) for z in l], lw=1.4, label=name)
ax[0].set_title("Accuracy averaged over GCD 1..30 (validation)")
ax[1].set_title("GCDs never shown in training")
for x in ax:
    x.set_ylim(0, 1.02)
    x.set_xlabel("training step")
    x.spines[["top", "right"]].set_visible(False)
if len(logs) <= 12:
    ax[1].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(q.out + ".png", dpi=150)
print("saved", q.out + ".csv", q.out + ".png")
