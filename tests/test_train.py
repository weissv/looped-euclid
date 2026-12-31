import numpy as np
from euclid import algorithms as A
from euclid.data import from_digits
from euclid.train import TrainConfig, trace_targets, train
from euclid.model import load


def test_trace_targets_keep_the_gcd():
    a, b = np.random.default_rng(0).integers(1, 256, (2, 500))
    for n in A.ITERATIVE:
        t = trace_targets(n, a, b, 5, 2, 8)
        x, y = from_digits(t[..., 0], 2), from_digits(t[..., 1], 2)
        assert (np.gcd(x, y) == np.gcd(a, b)[None]).all()


def test_resume_is_exact(tmp_path):
    kw = dict(limit=16, d=16, heads=2, layers=1, batch=32, min_loops=1, max_loops=2, eval_every=5,
              eval_pairs=64, device="cpu", warmup=2)
    q = lambda s: None
    train(TrainConfig(out=str(tmp_path / "a"), steps=10, **kw), q)
    c = TrainConfig(out=str(tmp_path / "b"), steps=10, max_minutes=1e-9, **kw)
    for _ in range(10):
        train(c, q)
    x, y = load(tmp_path / "a" / "model.pt")[0], load(tmp_path / "b" / "model.pt")[0]
    assert all(np.allclose(p.detach(), r.detach(), atol=1e-6) for p, r in zip(x.parameters(), y.parameters()))


def test_supervised_and_untied_run(tmp_path):
    for i, kw in enumerate((dict(supervision="stein"), dict(tied=0), dict(holdout_multiples=1))):
        train(TrainConfig(out=str(tmp_path / str(i)), limit=16, d=16, heads=2, layers=1, batch=16, steps=3,
                          min_loops=2, max_loops=3, eval_every=3, eval_pairs=32, device="cpu", **kw), lambda s: None)
