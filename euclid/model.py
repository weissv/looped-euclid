"""A small weight-tied transformer on a digit canvas, and its untied twin.

Position i of the canvas holds the i-th digit of a and the i-th digit of b
(least significant first), between two edge tokens. The same block is applied
T times; the GCD is read off the canvas digit by digit. Attention uses only
relative positions, so a trained network can be run on a wider canvas.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data import from_digits, to_digits


@dataclass
class ModelConfig:
    base: int = 2
    width: int = 8            # digits per number
    d: int = 64
    heads: int = 4
    layers: int = 2           # layers inside one loop
    mlp: int = 4
    rel_clip: int = 8         # relative distances beyond this share one bias
    inject: bool = True       # add the input embedding before every loop
    tied: bool = True         # False: a separate block per loop (no looping)
    max_loops: int = 16       # number of blocks when tied=False
    trace_vars: int = 0       # numbers read by the step head (networks that are shown the steps)
    trace_answer: bool = False  # the answer IS the first number of the step head


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.h, self.clip = c.heads, c.rel_clip
        self.n1, self.n2 = nn.RMSNorm(c.d), nn.RMSNorm(c.d)
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.o = nn.Linear(c.d, c.d, bias=False)
        self.rel = nn.Parameter(torch.zeros(c.heads, 2 * c.rel_clip + 1))
        self.up, self.down = nn.Linear(c.d, c.mlp * c.d), nn.Linear(c.mlp * c.d, c.d)

    def forward(self, x):
        n, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(n, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        p = torch.arange(L, device=x.device)
        bias = self.rel[:, (p[None] - p[:, None]).clamp(-self.clip, self.clip) + self.clip]
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, attn_mask=bias[None].to(q.dtype))
                       .transpose(1, 2).reshape(n, L, d))
        return x + self.down(F.relu(self.up(self.n2(x))))


class LoopedGCD(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.ea, self.eb = nn.Embedding(cfg.base, cfg.d), nn.Embedding(cfg.base, cfg.d)
        self.edge = nn.Parameter(torch.randn(2, cfg.d) * 0.5)
        n_blocks = 1 if cfg.tied else cfg.max_loops
        self.blocks = nn.ModuleList(nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
                                    for _ in range(n_blocks))
        self.state_norm = nn.RMSNorm(cfg.d)
        self.head = nn.Linear(cfg.d, cfg.base)
        self.trace_head = nn.Linear(cfg.d, cfg.trace_vars * cfg.base) if cfg.trace_vars else None
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02 if m is not self.head else 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.ea.weight, std=0.5)
        nn.init.normal_(self.eb.weight, std=0.5)

    def embed(self, da, db):
        e = self.ea(da) + self.eb(db)
        n = e.shape[0]
        return torch.cat([self.edge[0].expand(n, 1, -1), e, self.edge[1].expand(n, 1, -1)], 1)

    def loop(self, h, e, t=0):
        if self.cfg.inject:
            h = h + e
        for layer in self.blocks[0 if self.cfg.tied else t]:
            h = layer(h)
        return self.state_norm(h)

    def logits(self, h):
        if self.cfg.trace_answer:
            return self.trace_logits(h)[..., 0, :]
        return self.head(h[:, 1:-1])

    def trace_logits(self, h):
        n, L, _ = h.shape
        return self.trace_head(h[:, 1:-1]).view(n, L - 2, self.cfg.trace_vars, self.cfg.base)

    def forward(self, da, db, T, keep=False):
        e = self.embed(da, db)
        h = torch.zeros_like(e) if self.cfg.inject else e
        hs = [h]
        for t in range(T):
            h = self.loop(h, e, t)
            if keep:
                hs.append(h)
        return (h, hs) if keep else h


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save(path, model, extra=None):
    torch.save({"cfg": asdict(model.cfg), "state": model.state_dict(), "extra": extra or {}}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    m = LoopedGCD(ModelConfig(**ck["cfg"])).to(device)
    m.load_state_dict(ck["state"])
    return m.eval(), ck["extra"]


class NetSystem:
    """A trained network behind the interface the detector uses."""

    def __init__(self, model, width=None, batch=4096):
        self.m = model.eval()
        self.width = width or model.cfg.width
        self.base, self.batch = model.cfg.base, batch
        self.dev = next(model.parameters()).device

    def _enc(self, v):
        return torch.as_tensor(to_digits(v, self.base, self.width), device=self.dev)

    @torch.no_grad()
    def run(self, a, b, T, states=False, truth=None):
        """preds [T+1, N]; p_true [T+1, N] if truth is given; states [T+1, N, D]."""
        P, Q, S = [], [], []
        for i in range(0, len(a), self.batch):
            s = slice(i, i + self.batch)
            _, hs = self.m(self._enc(a[s]), self._enc(b[s]), T, keep=True)
            lp = torch.stack([self.m.logits(h).log_softmax(-1) for h in hs])
            P.append(from_digits(lp.argmax(-1).cpu().numpy(), self.base))
            if truth is not None:
                y = self._enc(truth[s]).expand(T + 1, -1, -1)
                Q.append(lp.gather(-1, y[..., None])[..., 0].sum(-1).exp().cpu().numpy())
            if states:
                S.append(torch.stack(hs).flatten(2).float().cpu().numpy())
        return {"pred": np.concatenate(P, 1),
                "p_true": np.concatenate(Q, 1) if truth is not None else None,
                "states": np.concatenate(S, 1) if states else None}

    @torch.no_grad()
    def resume(self, state, a, b, t0, n):
        """Continue from a (possibly edited) state at loop t0 for n more loops."""
        out = []
        for i in range(0, len(a), self.batch):
            s = slice(i, i + self.batch)
            e = self.m.embed(self._enc(a[s]), self._enc(b[s]))
            h = torch.as_tensor(state[s], dtype=e.dtype, device=self.dev).view_as(e)
            for t in range(n):
                h = self.m.loop(h, e, t0 + t)
            out.append(from_digits(self.m.logits(h).argmax(-1).cpu().numpy(), self.base))
        return np.concatenate(out)
