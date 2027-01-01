"""Use the whole machine: measure it, choose how many runs to train at once, train them.

  python scripts/parallel.py --stage feasibility
  python scripts/parallel.py --bench-only

One small network cannot fill a GPU, so several are trained side by side: some on the GPU,
some on CPU cores. Which split is fastest differs between machines and is measured first.
Stop with Ctrl-C at any time; the same command continues from the last checkpoint.
"""
import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from experiments import stages  # noqa: E402


def cores():
    """All cores except the ones the system calls efficiency cores."""
    if platform.system() == "Darwin":
        ask = lambda key: subprocess.check_output(["sysctl", "-n", key], stderr=subprocess.DEVNULL, text=True).strip()
        try:
            n = 0
            for i in range(int(ask("hw.nperflevels"))):
                if ask(f"hw.perflevel{i}.name").lower() != "efficiency":
                    n += int(ask(f"hw.perflevel{i}.physicalcpu"))
            if n:
                return n
        except (subprocess.CalledProcessError, ValueError, OSError):
            pass
    return os.cpu_count() or 1


def env(threads):
    e = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1", PYTHONUNBUFFERED="1")
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        e[k] = str(threads)
    return e


SPEED = """
import json, sys, time
sys.path.insert(0, {root!r})
import numpy as np, torch
from euclid.train import TrainConfig
import euclid.train as t
marks = []
real = t.lr_at
def tick(step, c):
    if step != tick.last:  # asked once per parameter group, so several times per step
        marks.append(time.time())
        tick.last = step
    return real(step, c)
tick.last = -1
t.lr_at = tick
c = TrainConfig(**json.loads({cfg!r}))
t.train(c, lambda s: None)
if c.device == "mps": torch.mps.synchronize()
if c.device == "cuda": torch.cuda.synchronize()
skip = min(5, len(marks) - 2)
print("MS", 1000 * (time.time() - marks[skip]) / (len(marks) - skip))
"""


def measure(slots, seconds, base):
    """ms per training step of every slot when all of them work at the same time."""
    procs = []
    with tempfile.TemporaryDirectory() as d:
        for i, (dev, thr) in enumerate(slots):
            cfg = {**base, "steps": 10 ** 7, "eval_every": 10 ** 8, "eval_pairs": 32, "device": dev,
                   "threads": thr, "max_minutes": seconds / 60, "out": f"{d}/{i}", "seed": i}
            procs.append(subprocess.Popen([sys.executable, "-c", SPEED.format(root=str(HERE.parent), cfg=json.dumps(cfg))],
                                          env=env(thr), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        out = [p.communicate() for p in procs]
    ms = []
    for (o, err), slot in zip(out, slots):
        line = [x for x in o.splitlines() if x.startswith("MS ")]
        if not line:
            print(f"   {slot} failed: {err.strip().splitlines()[-1] if err.strip() else 'no output'}")
            return None
        ms.append(float(line[0].split()[1]))
    return ms


def makespan(ms, work):
    """Hours to finish `work` (steps per run) if each free slot takes the next run."""
    free = [0.0] * len(ms)
    for steps in sorted(work, reverse=True):
        i = min(range(len(ms)), key=lambda j: free[j] + steps * ms[j])
        free[i] += steps * ms[i]
    return max(free) / 3.6e6


def choose(work, seconds, base):
    import torch
    gpu = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
    n, most = cores(), len(work)  # more slots than runs would stay empty
    plans = []
    if gpu:
        plans += [[(gpu, 1)] * k for k in (1, 2, 3, 4) if k <= most]
        for k in (1, 2):
            for m in sorted({min(most - k, n // 4), min(most - k, n - k)}):
                if m > 0:
                    plans.append([(gpu, 1)] * k + [("cpu", max(1, min(6, (n - k) // m)))] * m)
    plans += [[("cpu", max(1, min(6, n // k)))] * k for k in sorted({min(most, n // 4 or 1), min(most, n)})]
    print(f"{platform.processor() or platform.machine()}: {n} cores, GPU: {gpu or 'none'}")
    best = None
    for slots in plans:
        ms = measure(slots, seconds, base)
        if ms is None:
            continue
        h = makespan(ms, work)
        what = " + ".join(f"{sum(s == q for s in slots)} x {q[0]}" + (f" ({q[1]} threads)" if q[1] > 1 else "")
                          for q in dict.fromkeys(slots))
        print(f"   {what:32} {min(ms):7.0f}..{max(ms):.0f} ms per step   {1000 * sum(1 / m for m in ms):6.1f} steps/s"
              f"   this stage: {h:5.1f} h", flush=True)
        if best is None or h < 0.97 * best[0]:
            best = (h, slots, ms)
    if best is None:
        raise SystemExit("no configuration works on this machine")
    return best


def last(path):
    try:
        return json.loads(path.read_text().splitlines()[-1])
    except (OSError, IndexError, ValueError):
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="feasibility", choices=list(stages()))
    p.add_argument("--root", default="runs")
    p.add_argument("--bench-only", action="store_true")
    p.add_argument("--bench-seconds", type=float, default=12)
    p.add_argument("--set", nargs="*", default=[], help="overrides, e.g. steps=2000")
    q = p.parse_args()
    root = Path(q.root) / q.stage
    todo = [n for n in stages()[q.stage] if not (root / n / "report.json").exists()]
    over = dict(kv.split("=") for kv in q.set)
    work = [int(over.get("steps", stages()[q.stage][n]["steps"])) for n in todo]
    if not todo:
        print(f"{q.stage}: everything is done")
        return
    print(f"stage {q.stage}: {len(todo)} runs to go. Measuring this machine...", flush=True)
    hours, slots, ms = choose(work, q.bench_seconds, stages()[q.stage][todo[0]])
    print(f"\nchosen: {len(slots)} at a time, about {hours:.1f} h for this stage"
          " (evaluations and a hot machine come on top)\n", flush=True)
    if q.bench_only:
        return
    root.mkdir(parents=True, exist_ok=True)
    # The fastest slots take work first; the queue goes in the planned order.
    free = [s for _, s in sorted(zip(ms, slots), key=lambda z: z[0])]
    running, queue, failed, seen, beat = {}, list(todo), [], {}, 0.0

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        while queue or running:
            while queue and free:
                name, (dev, thr) = queue.pop(0), free.pop(0)
                f = open(root / f"{name}.txt", "a")
                cmd = [sys.executable, str(HERE / "experiments.py"), "--stage", q.stage, "--run", name,
                       "--root", str(root), "--set", f"device={dev}", f"threads={thr}", *q.set]
                running[subprocess.Popen(cmd, env=env(thr), stdout=f, stderr=subprocess.STDOUT)] = (name, (dev, thr))
                print(f"started {name} on {dev}", flush=True)
            time.sleep(2)
            for pr in [x for x in running if x.poll() is not None]:
                name, slot = running.pop(pr)
                free.append(slot)
                ok = (root / name / "report.json").exists()
                failed += [] if ok else [name]
                print(f"{'FINISHED' if ok else 'FAILED, see ' + str(root / (name + '.txt'))} {name}", flush=True)
            for name, _ in running.values():
                z = last(root / name / "log.jsonl")
                if z and seen.get(name) != z["step"] and (time.time() - beat > 60 or name not in seen):
                    print(f"  {time.strftime('%H:%M')} {name:34} step {z['step']:6d}  val {z['val']:.3f}  "
                          f"balanced {z['balanced']:.3f}  unseen gcd {z['unseen_strict']:.3f}", flush=True)
                    seen[name] = z["step"]
                    beat = time.time() if name == list(running.values())[-1][0] else beat
    except KeyboardInterrupt:
        print("\nstopping; run the same command to continue", flush=True)
        for pr in running:
            pr.terminate()
        for pr in running:
            pr.wait()
        raise SystemExit(130)
    subprocess.run([sys.executable, str(HERE / "collect.py"), "--root", str(root), "--out", str(root) + "_summary"])
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
