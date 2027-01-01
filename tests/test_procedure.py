"""scripts/procedure.py must recognise what it is meant to find, in programs and in trained networks, and nothing else."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import procedure as P  # noqa: E402
from euclid import simulators as S  # noqa: E402
from euclid.algorithms import smooth_numbers  # noqa: E402
from euclid.model import LoopedGCD, NetSystem, load  # noqa: E402


class ResidueSim(S.SimSystem):
    """Keeps a and b modulo 30 only."""

    def _trajectory(self, a, b, T):
        u, v = (np.broadcast_to(w % 30, (T + 1, len(w))) for w in (a, b))
        return np.gcd(np.gcd(u, v), 30), u, v, np.zeros_like(u)


def steps(system, limit=256):
    m = P.moves(system, limit, n=1000)
    return {n for n, v in m.items() if v["closer"] >= P.STEP}, {n: round(v["closer"], 2) for n, v in m.items()}


@pytest.mark.parametrize("make,want", [
    (lambda: S.IterativeSim("remainder"), {"add"}),
    (lambda: S.IterativeSim("subtractive"), {"add", "reflect"}),
    (lambda: S.IterativeSim("stein"), {"double"}),
    (lambda: ResidueSim(), {"residue"}),
    (lambda: S.SieveSim(smooth_numbers([2, 3, 5, 7], 255), 4), set()),
    (lambda: S.InputHolderSim(), set()),
    (lambda: S.DelaySim("size"), set())])
def test_moves_of_known_programs(make, want):
    found, scores = steps(make())
    assert found == want, scores


@pytest.mark.parametrize("run,limit,want", [
    ("feasibility/stein_b2_s0", 256, {"double"}), ("strict/strict_stein_b2_s3", 1024, {"double"}),
    ("feasibility/subtractive_plus_answer_b2_s0", 256, {"add", "reflect"}),
    ("strict/strict_subtractive_plus_answer_b2_s3", 1024, {"add", "reflect"})])
def test_moves_of_networks_shown_the_steps(run, limit, want):
    m, _ = load(ROOT / "results" / run / "model.pt")
    found, scores = steps(NetSystem(m), limit)
    assert found == want, scores
    torch.manual_seed(0)
    found, scores = steps(NetSystem(LoopedGCD(m.cfg).eval()), limit)
    assert found == set() and max(scores.values()) < P.TRACE, scores


@pytest.mark.parametrize("run,subtracts", [("feasibility/stein_b2_s0", False), ("feasibility/subtractive_plus_answer_b2_s0", True)])
def test_further_moves(run, subtracts):
    m, _ = load(ROOT / "results" / run / "model.pt")
    v = {n: x["closer"] for n, x in P.moves(NetSystem(m), 256, n=1000, names=P.MORE).items()}
    assert (min(v["add exact"], v["reflect exact"], v["add twice"]) >= 0.95) == subtracts and v["triple"] <= 0.70, v


def test_neighbours_are_fair():
    rng = np.random.default_rng(2)
    a, b = rng.integers(1, 512, (2, 3000))
    m = a + b
    c = P.neighbour(a, b, m, rng, 1024)
    k = c > 0
    assert k.mean() > 0.3 and (np.gcd(c, b) == np.gcd(a, b))[k].all() and ((c != a) & (c != m))[k].all()
    assert (8 * abs(c - m) <= m)[k].all() and ((c & -c) == (m & -m))[k].all()


def test_programs_that_subtract_and_halve_are_right():
    rng = np.random.default_rng(3)
    a, b = rng.integers(1, 1024, (2, 5000))
    for name in P.MIXED:
        s = P.A.init_state(a, b)
        for _ in range(40):
            s = P.mixed_step(name, s)
            assert (np.gcd(s[0], s[1]) << s[2] == np.gcd(a, b)).all() and (s[1] > 0).all(), name
        assert (s[0] << s[2] == np.gcd(a, b)).all(), name
    for key, (u, v, _, live) in P.mixed_candidates(a, b).items():
        assert (np.gcd(u, v) == np.gcd(a, b))[live].all(), key


def test_pattern_separates_the_networks_it_was_made_on():
    read = lambda n: json.loads((ROOT / "results" / f"procedure_{n}.json").read_text())
    for kind, want in (("known", False), ("explore", True)):
        one, two, sw = read(kind), read(f"{kind}_more"), read(f"{kind}_mixed")
        for n in sw:
            closer = {k: v["closer"] for k, v in {**one[n]["moves"], **two[n]["moves"]}.items()}
            assert all(P.pattern(closer, sw[n]["named"]).values()) == want, n
            assert not want or P.pattern(closer, sw[n]["named"])["swap"]


def test_route_and_candidates():
    rng = np.random.default_rng(0)
    a, b = rng.integers(1, 256, (2, 6000))
    over = lambda s: P.reading({"swap": {}, "moves": {}, "route": P.route(s, a, b, 16)})["route"]
    assert over(S.IterativeSim("stein")) == over(S.IterativeSim("remainder")) == "multiples"
    assert over(S.SieveSim(smooth_numbers([2, 3, 5, 7], 255), 4)) == "divisors"
    for key, (u, v, _, live) in P.candidates(a, b).items():
        assert (np.gcd(u, v) == np.gcd(a, b))[live].all(), key


def test_control_pairs_are_fair():
    rng = np.random.default_rng(1)
    a, b = rng.integers(1, 512, (2, 3000))
    m = 2 * a
    c = P.control(a, b, m, rng)
    k = c > 0
    assert k.mean() > 0.3 and (np.gcd(c, b) == np.gcd(a, b))[k].all() and ((c != a) & (c != m))[k].all()
    assert (P.bits(c ^ a) <= P.bits(m ^ a))[k].all() and ((c & -c) == (m & -m))[k].all()
