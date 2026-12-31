import numpy as np
import torch
from euclid import data as D
from euclid.model import LoopedGCD, ModelConfig, NetSystem, load, save


def test_digits_roundtrip():
    v = np.arange(1000)
    for b, w in ((2, 10), (6, 4), (10, 3)):
        assert (D.from_digits(D.to_digits(v, b, w), b) == v).all()


def test_splits_disjoint_and_cover():
    p = {s: D.PairPool(64, s) for s in ("train", "val", "test", "unseen_gcd")}
    sets = {s: set(zip(q.a.tolist(), q.b.tolist())) for s, q in p.items()}
    assert sum(map(len, sets.values())) == 63 * 63 == len(set().union(*sets.values()))
    assert {(b, a) for a, b in sets["test"]} == sets["test"]
    assert not set(p["train"].g) & set(D.HOLDOUT_GCDS)
    assert 0.07 < len(p["test"]) / 63 ** 2 < 0.13


def test_default_split_is_the_one_used_so_far():
    p = D.PairPool(1024, "train")
    assert len(p) == 826_837 and (p.g % 22 == 0).any()


def test_strict_split_withholds_every_multiple():
    kw = dict(holdout_primes=D.STRICT_PRIMES)
    p = {s: D.PairPool(256, s, **kw) for s in ("train", "val", "test", "unseen_gcd")}
    old = {s: D.PairPool(256, s) for s in p}
    pairs = lambda q: set(zip(q.a.tolist(), q.b.tolist()))
    assert sum(map(len, p.values())) == 255 ** 2 == len(set().union(*map(pairs, p.values())))
    for s in ("train", "val", "test"):
        for h in D.STRICT_PRIMES:
            assert not ((p[s].a % h == 0) & (p[s].b % h == 0)).any()
            assert (p[s].a % h == 0).any()  # one of the two numbers still may be a multiple
        assert pairs(p[s]) < pairs(old[s])  # nothing moves between splits
    assert pairs(old["unseen_gcd"]) < pairs(p["unseen_gcd"])


def test_gcd_law_of_sampler():
    p = D.PairPool(256, "train", gcd_alpha=1.0)
    _, _, g = p.sample(200_000, np.random.default_rng(0))
    r = (g == 1).mean() / (g == 2).mean()
    assert 1.9 < r < 2.1


def test_resume_equals_run_and_wider_canvas():
    torch.manual_seed(0)
    m = LoopedGCD(ModelConfig(d=32, layers=1))
    s = NetSystem(m)
    a, b = np.arange(1, 50), np.arange(50, 99)
    r = s.run(a, b, 6, states=True, truth=np.gcd(a, b))
    assert (s.resume(r["states"][2], a, b, 2, 4) == r["pred"][6]).all()
    assert r["p_true"].max() <= 1.0001
    assert NetSystem(m, width=12).run(a, b, 3)["pred"].shape == (4, 49)


def test_save_load(tmp_path):
    m = LoopedGCD(ModelConfig(d=32, layers=1, tied=False, max_loops=3)).eval()
    save(tmp_path / "m.pt", m, {"x": 1})
    m2, ex = load(tmp_path / "m.pt")
    da = torch.randint(0, 2, (4, 8))
    assert ex == {"x": 1} and torch.allclose(m(da, da, 3), m2(da, da, 3))
