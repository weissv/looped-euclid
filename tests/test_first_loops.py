"""scripts/first_loops.py must name the step a known network is at, and nothing where the state is not used."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import first_loops as F  # noqa: E402
from euclid import simulators as S  # noqa: E402
from euclid.model import NetSystem, load  # noqa: E402


@pytest.mark.parametrize("run,limit,step", [("feasibility/stein_b2_s0", 256, "stein"), ("feasibility/subtractive_plus_answer_b2_s0", 256, "subtractive")])
def test_names_the_step_of_known_networks(run, limit, step):
    m, ex = load(ROOT / "results" / run / "model.pt")
    r = F.measure(NetSystem(m), limit, ex["train"]["max_loops"], loops=(1, 2), cases=15000)["loops"]
    assert [F.winner(r[t]) for t in (1, 2)] == [(f"{step} 1", "named"), (f"{step} 2", "named")]


def test_programs_that_do_no_step():
    r = F.measure(S.InputHolderSim(), 256, 16, loops=(1, 2), cases=15000)["loops"]
    assert F.winner(r[1]) == F.winner(r[2]) == ("input", "named")
    r = F.measure(S.DelaySim("size"), 256, 16, loops=(1, 2), cases=15000)["loops"]  # the state is never used
    assert F.winner(r[1])[0] == F.winner(r[2])[0] == "none"


def test_every_candidate_keeps_the_gcd():
    a, b = np.random.default_rng(0).integers(1, 1024, (2, 5000))
    a, b = a[a != b], b[a != b]
    for name, (u, v) in F.holds(a, b).items():
        assert (np.gcd(u, v) == np.gcd(a, b))[(u > 0) & (v > 0)].all(), name
