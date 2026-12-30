"""How far can the detector be trusted? Many seeds, noisier states, more wrong answers."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import CASES, confirmed  # noqa: E402
from euclid import simulators as S  # noqa: E402
from euclid.detector import full_report  # noqa: E402

res = defaultdict(Counter)
for name, (make, want) in CASES.items():
    for seed in range(10, 20):
        v = full_report(make(seed), T=32, seed=seed, n_boot=100)["verdict"]["overall"]
        res[name][confirmed(v)] += 1
    print(f"{name:34} expected {want:12} got {dict(res[name])}", flush=True)
grid = {}
for noise in (0.2, 0.5, 1.0):
    for flip in (0.0, 0.05, 0.15):
        ok = wrong = 0
        for alg in ("remainder", "subtractive", "stein"):
            for seed in range(3):
                r = full_report(S.IterativeSim(alg, 2, noise=noise, flip=flip, seed=seed), T=32, seed=seed, n_boot=100)
                got = confirmed(r["verdict"]["overall"])
                ok += got == alg
                wrong += got not in (alg, "unconfirmed")
        grid[f"noise {noise}, wrong answers {flip}"] = {"right": ok, "misnamed": wrong, "of": 9}
        print(f"noise {noise}  wrong answers {flip}: right {ok}/9, misnamed {wrong}/9", flush=True)
json.dump({"programs": {k: dict(v) for k, v in res.items()}, "noise_grid": grid},
          open(Path(__file__).resolve().parents[1] / "results/robustness.json", "w"), indent=1)
