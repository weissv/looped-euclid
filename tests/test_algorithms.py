import math
import numpy as np
import pytest
from euclid import algorithms as A


def slow_steps(name, a, b):
    s = 0
    if name == "remainder":
        a, b = max(a, b), min(a, b)
        while b:
            a, b, s = b, a % b, s + 1
    elif name == "subtractive":
        while a and b:
            if a < b:
                a, b = b, a
            a, s = a - b, s + 1
    else:
        while a != b:
            if a % 2 == 0 and b % 2 == 0:
                a, b = a // 2, b // 2
            elif a % 2 == 0:
                a //= 2
            elif b % 2 == 0:
                b //= 2
            else:
                a, b = max(a, b), min(a, b)
                a = (a - b) // 2
                if a == 0:
                    raise AssertionError
            s += 1
    return s


@pytest.mark.parametrize("name", A.ITERATIVE)
def test_steps_and_answer_exhaustive(name):
    n = 90
    a, b = [v.ravel() for v in np.meshgrid(np.arange(1, n), np.arange(1, n))]
    st = A.steps(name, a, b)
    assert all(slow_steps(name, int(x), int(y)) == s for x, y, s in zip(a, b, st))
    x, y, k = A.trace(name, a, b, int(st.max()))
    assert (A.readout((x[-1], y[-1], k[-1])) == np.gcd(a, b)).all()
    # gcd is invariant along the whole trajectory
    for t in range(x.shape[0]):
        assert (np.gcd(x[t], y[t]) << k[t] == np.gcd(a, b)).all()


def test_known_pairs():
    pairs = {(267, 165): (9, 10, 7), (267, 264): (2, 89, 10), (1000, 1): (1, 1000, 9),
             (233, 144): (11, 12, 12), (37, 15): (3, 11, 6)}
    for (a, b), want in pairs.items():
        assert tuple(int(A.steps(n, [a], [b])[0]) for n in A.ITERATIVE) == want


def test_sieve_full_list_is_gcd():
    r = np.random.default_rng(0)
    a, b = r.integers(1, 300, (2, 2000))
    assert (A.sieve(a, b, range(1, 300)) == np.gcd(a, b)).all()
    assert A.smooth_numbers([2, 3], 20) == [1, 2, 3, 4, 6, 8, 9, 12, 16, 18]


def test_rejects_zero():
    with pytest.raises(ValueError):
        A.init_state([0], [3])


@pytest.mark.parametrize("name", ["centered", "shift"])
def test_relatives_reach_the_gcd(name):
    a, b = np.random.default_rng(1).integers(1, 1000, (2, 3000))
    x, y, _ = A.trace(name, a, b, int(A.steps(name, a, b).max()))
    assert (x[-1] == np.gcd(a, b)).all() and (y[-1] == 0).all()
