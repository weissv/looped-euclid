"""Train a stage on rented GPUs at modal.com, one container per network.

  modal run scripts/modal_run.py::bench                       # speed and price of a few cards
  modal run --detach scripts/modal_run.py::main --stage strict      # the whole stage, survives a closed laptop
  modal run --detach scripts/modal_run.py::main --stage main --only answer_b2_s3 --folder repeat
  modal volume get looped-euclid strict runs/                 # fetch the results

The card is chosen with EUCLID_GPU=A10 (default), L4, A100-40GB, ... Finished runs are skipped and
interrupted ones continue from the last checkpoint, exactly as on a laptop.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent
# Same library versions as on the laptop that trained the other stages.
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.16.0", "numpy==2.6.0", "scipy==1.18.1", "matplotlib==3.11.2"))
if modal.is_local():
    image = (image.add_local_dir(HERE / "euclid", "/app/euclid", ignore=["**/__pycache__/**"])
             .add_local_dir(HERE / "scripts", "/app/scripts", ignore=["**/__pycache__/**"]))
app = modal.App("looped-euclid", image=image)
volume = modal.Volume.from_name("looped-euclid", create_if_missing=True, version=2)
GPU = os.environ.get("EUCLID_GPU", "A10")
PRICE = {"T4": 0.54, "L4": 0.74, "A10": 0.99, "L40S": 1.99, "A100-40GB": 2.19}  # dollars an hour, 31 December 2026


@app.function(gpu=GPU, cpu=2, memory=6144, timeout=3 * 3600, max_containers=8, retries=2, volumes={"/runs": volume})
def one(stage: str, name: str, folder: str):
    """One network: training, then the standard report. Everything goes to the volume."""
    root = Path("/runs") / folder
    root.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", "scripts/experiments.py", "--stage", stage, "--run", name, "--root", str(root),
           "--set", "device=cuda", "threads=2"]
    with open(root / f"{name}.txt", "a") as f:
        p = subprocess.Popen(cmd, cwd="/app", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            f.write(line)
            f.flush()
            if line.lstrip()[:1].isdigit() or line.startswith(("####", "VERDICT", "Traceback")):
                print(f"{name}: {line.rstrip()[:200]}", flush=True)
        code = p.wait()
    volume.commit()
    if code or not (root / name / "report.json").exists():
        raise RuntimeError(f"{name}: exit code {code}, see {name}.txt on the volume")
    return name


@app.function(cpu=0.25, memory=2048, timeout=6 * 3600)
def series(stage: str, only: str, folder: str):
    """Runs in the cloud, so the laptop may be closed."""
    sys.path[:0] = ["/app", "/app/scripts"]
    from experiments import stages
    names = [n for n in stages()[stage] if only in n]
    print(f"{stage}: {len(names)} networks: {', '.join(names)}", flush=True)
    out = list(one.starmap([(stage, n, folder) for n in names], return_exceptions=True))
    for n, r in zip(names, out):
        print(f"{n}: {'finished' if r == n else f'FAILED: {r}'}", flush=True)
    return [n for n, r in zip(names, out) if r != n]


@app.function(gpu=GPU, cpu=2, memory=6144, timeout=900)
def speed(seconds: int = 40):
    sys.path[:0] = ["/app", "/app/scripts"]
    import json
    import tempfile

    import torch
    from euclid.train import TrainConfig, train
    from experiments import stages
    out = {}
    for name, cfg in (("answers only", stages()["strict"]["strict_b2_s3"]),
                      ("shown the steps", stages()["strict"]["strict_stein_b2_s3"])):
        with tempfile.TemporaryDirectory() as d:
            train(TrainConfig(**{**cfg, "steps": 10 ** 6, "eval_every": 10 ** 7, "eval_pairs": 64, "threads": 2,
                                 "device": "cuda"}, out=d, max_minutes=seconds / 60), lambda s: None)
            z = json.loads((Path(d) / "log.jsonl").read_text().splitlines()[-1])
            out[name] = 60_000 * z["minutes"] / z["step"]
            print(f"{torch.cuda.get_device_name()}: {name} {out[name]:.1f} ms per step", flush=True)  # stays in the app log
    return torch.cuda.get_device_name(), out


@app.local_entrypoint()
def bench(gpus: str = "A10,A100-40GB,L4", wait: int = 240):
    end = time.time() + wait
    calls = {g: speed.with_options(gpu=g).spawn() for g in gpus.split(",")}
    for g, c in calls.items():
        try:
            card, ms = c.get(timeout=max(1, end - time.time()))
        except TimeoutError:  # the card may be sold out, do not hold back the others
            print(f"{g}: no result in {wait} s", flush=True)
            c.cancel()
            continue
        print(f"{card} ({g})", flush=True)
        for name, v in ms.items():
            h = v * 50_000 / 3.6e6
            print(f"   {name:16} {v:6.1f} ms per step   {60 * h:5.0f} min and ${h * PRICE.get(g, float('nan')):.2f} per network")


@app.local_entrypoint()
def main(stage: str = "strict", only: str = "", folder: str = ""):
    failed = series.remote(stage, only, folder or stage)
    print("failed: " + ", ".join(failed) if failed else "all networks are finished")
