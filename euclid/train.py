"""Train one network. Every setting is in the config; every run is resumable.

  python -m euclid.train --out runs/a --supervision answer
  python -m euclid.train --out runs/b --supervision remainder     # positive control
  python -m euclid.train --out runs/c --tied 0 --max_loops 8      # no looping

supervision
  answer       loss on the final answer only, at a random number of loops
  remainder | subtractive | stein
               shows (x, y) after every loop. With --answer_from_trace 1 the answer is
               read from x itself, so the network has to run the algorithm: this is the
               positive control for the detector. With 0 the answer has a head and a
               loss of its own, and the network is free to bypass the steps it shows.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import algorithms as A
from .data import STRICT_PRIMES, PairPool, to_digits
from .model import LoopedGCD, ModelConfig, NetSystem, pick_device, save


@dataclass
class TrainConfig:
    out: str = "runs/default"
    supervision: str = "answer"
    answer_from_trace: int = 1
    base: int = 2
    limit: int = 256          # operands are 1..limit-1
    d: int = 64
    heads: int = 4
    layers: int = 2
    inject: int = 1
    tied: int = 1
    max_loops: int = 16       # training loops are drawn from min_loops..max_loops
    min_loops: int = 4
    gcd_alpha: float = 1.0
    log_operands: int = 0
    holdout_multiples: int = 0  # 1: withhold every GCD divisible by 11, 13 or 19, not only 11, 13, 19
    batch: int = 1024
    steps: int = 50_000
    lr: float = 1e-3
    warmup: int = 500
    weight_decay: float = 0.05
    clip: float = 1.0
    seed: int = 0
    eval_every: int = 1000
    eval_pairs: int = 4096
    keep_models: int = 0      # also keep the model every so many steps, in models/ (a multiple of eval_every)
    max_minutes: float = 0.0  # stop cleanly after this long (0: no limit)
    device: str = "auto"
    threads: int = 0
    amp: int = 0
    compile: int = 0

    @property
    def width(self):
        w = 1
        while self.base ** w < self.limit:
            w += 1
        return w


def trace_targets(name, a, b, T, base, width):
    """Digits of (x, y) after each of 1..T steps: [T, N, width, 2]. For Stein both are
    shifted back by the common power of two, so x is always a multiple of the GCD."""
    x, y, k = A.trace(name, a, b, T)
    return np.stack([to_digits(x[1:] << k[1:], base, width), to_digits(y[1:] << k[1:], base, width)], -1)


def lr_at(step, c):
    if step < c.warmup:
        return c.lr * (step + 1) / c.warmup
    p = min(1.0, (step - c.warmup) / max(1, c.steps - c.warmup))
    return c.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))


def evaluate(model, pools, T, n, extra_T=()):
    """Accuracy on fixed samples. `balanced` averages over GCD classes 1..30."""
    sysm, out = NetSystem(model), {}
    for name, pool in pools.items():
        i = np.random.default_rng(123).permutation(len(pool))[:n]
        a, b, g = pool.a[i], pool.b[i], pool.g[i]
        Tm = max((T, *extra_T))
        pred = sysm.run(a, b, Tm)["pred"]
        ok = pred == g[None]
        out[name] = float(ok[T].mean())
        if name == "unseen_gcd":  # without pairs where copying the smaller number is enough
            out["unseen_strict"] = float(ok[T][(a % b != 0) & (b % a != 0)].mean())
        for t in extra_T:
            out[f"{name}@{t}"] = float(ok[t].mean())
        if name == "val":
            per = {int(c): float(ok[T][g == c].mean()) for c in np.unique(g) if c <= 30}
            out["balanced"] = float(np.mean(list(per.values())))
            out["gcds_known"] = [c for c, v in per.items() if v >= 0.9]
            S = A.steps("remainder", a, b)
            out["by_remainder_steps"] = {int(s): round(float(ok[T][S == s].mean()), 3) for s in np.unique(S)}
    return out


def train(c: TrainConfig, log=print):
    if c.threads:
        torch.set_num_threads(c.threads)
    dev = pick_device(c.device)
    out = Path(c.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(c), indent=1))
    torch.manual_seed(c.seed)
    rng = np.random.default_rng(c.seed)
    traced = c.supervision != "answer"
    if traced and c.supervision not in A.ITERATIVE:
        raise ValueError(c.supervision)
    model = LoopedGCD(ModelConfig(base=c.base, width=c.width, d=c.d, heads=c.heads, layers=c.layers,
                                  rel_clip=c.width, inject=bool(c.inject), tied=bool(c.tied),
                                  max_loops=c.max_loops, trace_vars=2 if traced else 0,
                                  trace_answer=traced and bool(c.answer_from_trace))).to(dev)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    rest = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": c.weight_decay},
                             {"params": rest, "weight_decay": 0.0}], lr=c.lr, betas=(0.9, 0.98))
    primes = STRICT_PRIMES if c.holdout_multiples else ()
    pools = {s: PairPool(c.limit, s, c.gcd_alpha, bool(c.log_operands), holdout_primes=primes)
             for s in ("train", "val", "unseen_gcd")}
    start, spent, ck = 0, 0.0, out / "checkpoint.pt"
    if ck.exists():
        z = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(z["model"])
        opt.load_state_dict(z["opt"])
        rng.bit_generator.state = z["rng"]
        start, spent = z["step"], z["spent"]
        log(f"resumed at step {start}")
        if (out / "log.jsonl").exists():  # steps after the checkpoint are trained again, do not log them twice
            rows = [r for r in (out / "log.jsonl").read_text().splitlines() if json.loads(r)["step"] <= start]
            (out / "log.jsonl").write_text("".join(r + "\n" for r in rows))
    fwd = torch.compile(model) if c.compile else model
    amp = torch.autocast(dev.type, torch.bfloat16, enabled=bool(c.amp))

    def checkpoint(step):
        z = {"model": model.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state,
             "step": step, "spent": spent + time.time() - t0}
        torch.save(z, out / "tmp.pt")
        (out / "tmp.pt").replace(ck)
        save(out / "model.pt", model, {"step": step, "train": asdict(c)})
        if c.keep_models and step % c.keep_models == 0:
            (out / "models").mkdir(exist_ok=True)
            save(out / "models" / f"{step:06d}.pt", model, {"step": step, "train": asdict(c)})

    enc = lambda v: torch.as_tensor(to_digits(v, c.base, c.width), device=dev)
    t0, run_loss, done = time.time(), [], False
    if start == 0:
        log(f"{sum(p.numel() for p in model.parameters())} parameters, {dev}, "
            f"{len(pools['train'])} training pairs")
    step = start
    while step < c.steps and not done:
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, c)
        a, b, g = pools["train"].sample(c.batch, rng)
        T = int(rng.integers(c.min_loops, c.max_loops + 1))
        with amp:
            h, hs = fwd(enc(a), enc(b), T, keep=True)
            loss = 0.0
            if not model.cfg.trace_answer:
                loss = F.cross_entropy(model.logits(h).flatten(0, 1).float(), enc(g).flatten())
            if traced:
                tt = torch.as_tensor(trace_targets(c.supervision, a, b, T, c.base, c.width), device=dev)
                lt = torch.stack([model.trace_logits(x) for x in hs[1:]]).float()
                loss = loss + F.cross_entropy(lt.flatten(0, 3), tt.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), c.clip)
        opt.step()
        run_loss.append(loss.detach())
        step += 1
        done = bool(c.max_minutes) and time.time() - t0 > 60 * c.max_minutes
        if step % c.eval_every == 0 or step == c.steps or done:
            model.eval()
            more = (2 * c.max_loops,) if c.tied else ()
            m = evaluate(model, pools, c.max_loops, c.eval_pairs, (c.min_loops, *more))
            model.train()
            row = {"step": step, "minutes": round((spent + time.time() - t0) / 60, 2),
                   "loss": float(torch.stack(run_loss).mean()), **m}
            run_loss = []
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            log(f"{step:7d} {row['minutes']:6.1f}m loss {row['loss']:.4f} train {m['train']:.3f} "
                f"val {m['val']:.3f} balanced {m['balanced']:.3f} unseen gcd {m['unseen_strict']:.3f} "
                f"known {len(m['gcds_known'])}" + (f" x2 loops {m[f'val@{more[0]}']:.3f}" if more else ""))
            checkpoint(step)
    return model.eval()


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(TrainConfig):
        p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return TrainConfig(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    train(parse(), log=lambda s: print(s, flush=True))
