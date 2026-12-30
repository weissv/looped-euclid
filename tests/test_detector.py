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
