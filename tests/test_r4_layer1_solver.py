"""Packet R4: exponential integration of the dynamic (unsteady) diagenesis
layer 1 (``layer1_solver = "exponential"``, aquatox.diagenesis
``freeze_layer1`` / ``layer1_means``). The explicit method stays the
default and unchanged."""
import copy
import math
from datetime import datetime
from pathlib import Path

import pytest

from aquatox import diagenesis as D
from aquatox import modes

ROOT = Path(__file__).resolve().parent.parent


# --- the one-box solution -------------------------------------------------

def _numeric_mean(c0, p, lam, h, n=200000):
    """Mean of C(t) = C* + (C0 - C*) e^(-lam t) over [0, h] by the midpoint rule."""
    cs = p / lam
    dt = h / n
    return sum(cs + (c0 - cs) * math.exp(-lam * (i + 0.5) * dt) for i in range(n)) / n


@pytest.mark.parametrize("c0,p,lam,h", [(1.0, 3.0, 2.0, 0.4), (5.0, 0.1, 125.0, 0.3),
                                        (0.0, 7.0, 0.05, 1.0), (2.0, 0.0, 250.0, 0.01)])
def test_step_mean_matches_the_analytic_solution(c0, p, lam, h):
    assert D._step_mean(c0, p, lam, h) == pytest.approx(_numeric_mean(c0, p, lam, h), rel=1e-8, abs=1e-12)


def test_step_mean_limits():
    c0, p, lam = 2.0, 3.0, 4.0
    # lam h -> 0: the mean of a straight line C0 + (P - lam C0) t
    h = 1e-9
    assert D._step_mean(c0, p, lam, h) == pytest.approx(c0 + (p - lam * c0) * h / 2, rel=1e-12)
    assert D._phi(1e-8) == pytest.approx(1.0 - 5e-9, rel=1e-15) and D._phi(1e-7) < 1.0
    # the series and the closed form join smoothly
    x = 0.99e-6
    assert D._phi(x) == pytest.approx(-math.expm1(-x) / x, rel=1e-12)
    # lam h -> infinity: the quasi-steady C* = P/lam
    assert D._step_mean(c0, p, lam, 1e6) == pytest.approx(p / lam, rel=1e-6)
    # lam = 0: linear growth
    assert D._step_mean(c0, p, 0.0, 2.0) == pytest.approx(c0 + p)


def test_exact_solution_from_the_rk_update():
    """With constant P and lam the RK update C0 + h(P - lam*Cbar) is the
    exact C(h) = C* + (C0 - C*) e^(-lam h), for any lam h."""
    c0, p = 3.0, 0.5
    for lam, h in ((0.1, 0.5), (125.0, 0.5), (250.0, 0.02)):
        cbar = D._step_mean(c0, p, lam, h)
        exact = p / lam + (c0 - p / lam) * math.exp(-lam * h)
        assert c0 + h * (p - lam * cbar) == pytest.approx(exact, rel=1e-10, abs=1e-14)


def test_option_is_checked():
    assert modes.check_layer1_solver(None) == "explicit"
    with pytest.raises(ValueError):
        modes.check_layer1_solver("implicit")


# --- on the lake A bed ----------------------------------------------


def _warm(sim):
    """One day of July 2011 (explicit), so the food web has evaluated once."""
    method = sim.env.diagenesis.layer1_solver
    sim.set_layer1_solver("explicit")
    sim.run(time_start=datetime(2011, 7, 1), time_end=datetime(2011, 7, 2))
    sim.set_layer1_solver(method)
    return sim


def _frozen(sim):
    """The step start: CalculateSOD and the freeze, as the solver does."""
    D.calculate_sod(sim.env.diagenesis, sim.state_vars, sim.env)
    D.freeze_layer1(sim.env.diagenesis, sim.state_vars, sim.env)
    return sim.env.diagenesis


def _sv(sim, name):
    return next(sv for sv in sim.state_vars if sv.name == name)


