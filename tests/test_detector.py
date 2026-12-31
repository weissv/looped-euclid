"""The detector must name the algorithm of programs we wrote, and refuse the traps."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from calibrate import CASES, confirmed  # noqa: E402
from euclid.detector import full_report, solve_time  # noqa: E402


@pytest.mark.parametrize("name", list(CASES))
def test_known_programs(name):
    make, want = CASES[name]
    r = full_report(make(1), T=32, seed=1, n_boot=50)
    assert confirmed(r["verdict"]["overall"]) == want, r["verdict"]


def test_solve_time_needs_the_answer_to_stay():
    pred = np.array([[3, 1, 3], [1, 3, 3], [3, 3, 3], [3, 3, 1]])
    assert solve_time(pred, np.array([3, 3, 3])).tolist() == [2, 1, 4]


class Answers:
    """A program given only by its answers."""

    def __init__(self, f):
        self.f = f

    def run(self, a, b, T):
        return {"pred": self.f(a, b)[None]}


def test_withheld_primes_tell_euclid_from_checking_primes():
    from euclid.data import STRICT_PRIMES
    from euclid.detector import prime_test

    def without_11(a, b):
        g = np.gcd(a, b)
        while (g % 11 == 0).any():
            g = np.where(g % 11 == 0, g // 11, g)
        return g
    r = prime_test(Answers(np.gcd), 512, 1, STRICT_PRIMES)
    assert all(v["accuracy"] == v["multiples"] == v["copying"] == 1 and v["dropped"] == v["ones"] == 0 for v in r.values())
    r = prime_test(Answers(without_11), 512, 1, STRICT_PRIMES)
    assert r[11]["accuracy"] == r[11]["multiples"] == 0 and r[11]["dropped"] == r[11]["ones"] == 1
    assert r[13]["accuracy"] == 1 and r[13]["dropped"] == 0
    r = prime_test(Answers(lambda a, b: np.ones_like(a)), 512, 1, STRICT_PRIMES)  # unsure, not prime by prime
    assert all(v["ones"] == 1 and v["dropped"] == 0 for v in r.values())
    r = prime_test(Answers(np.gcd), 512, 1)  # default split: only the primes themselves are withheld
    assert all(v["n"] > 0 and v["n_multiples"] == 0 for v in r.values())


def test_digit_swap_prediction():
    from euclid.detector import _hybrid
    # low 3 binary digits of 37 = 100101 with the high digits of 88 = 1011000
    assert _hybrid(np.array([37]), np.array([88]), np.array([3]), 2)[0] == 0b1011101
    assert _hybrid(np.array([1234]), np.array([5678]), np.array([2]), 10)[0] == 5634


PILOT = Path(__file__).resolve().parents[1] / "results" / "pilot"


@pytest.mark.parametrize("run,want", [("stein_as_answer", "stein"),
                                      ("subtraction_plus_answer", "subtractive steps, early answer"),
                                      ("answer_only", "not learned")])
def test_trained_networks_from_the_pilot(run, want):
    """The one true positive control among real networks must stay recognised."""
    from euclid.model import NetSystem, load
    m, ex = load(PILOT / run / "model.pt")
    T = {"stein_as_answer": 15}.get(run, ex["train"]["max_loops"])
    r = full_report(NetSystem(m), limit=ex["train"]["limit"], T=T, n_boot=50)
    assert r["verdict"]["overall"] == want
