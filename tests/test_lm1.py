"""Packet LM1: the Levenberg-Marquardt core (aquatox.calibration.lm) and its
identifiability report, on synthetic problems -- no AQUATOX runs."""
import math

import numpy as np
import pytest

from aquatox.calibration import lm

T = np.linspace(0.0, 6.0, 40)
TRUE = np.log([1.3, 0.8, 1.5])          # theta = log(multiplier) of a1/k1-rate/offset
LOWER, UPPER = [math.log(0.5)] * 3, [math.log(2.0)] * 3
SIGMA = 0.05


def _model(theta):
    a, k1, c = np.exp(theta)
    return 2.0 * a * np.exp(-0.7 * k1 * T) + 1.0 * np.exp(-0.15 * T) + 0.5 * c


def _noise(values, rel=1e-3):
    """Deterministic in the model's output, rough between nearby outputs: the
    size and kind of noise the adaptive solver's tolerance (1e-3) puts on a
    run. Seeded by the output, not by theta: a parameter that changes nothing
    in the equations leaves the run bit for bit the same (also its step
    sequence), so it must not change the noise either."""
    seed = abs(hash(tuple(np.round(np.asarray(values, float), 12)))) % (2 ** 32)
    return 1.0 + rel * np.random.default_rng(seed).standard_normal(len(values))


OBS = _model(TRUE)


def problem(calls=None, fail=None, obs=OBS, model=_model):
    def f(points):
        if calls is not None:
            calls.append(len(points))
        out = []
        for p in points:
            if fail is not None and fail(p):
                out.append(None)
            else:
                y = model(np.asarray(p))
                out.append(list((y * _noise(y) - obs) / SIGMA))
        return out
    return f


@pytest.mark.parametrize("start", [[0.0, 0.0, 0.0], [math.log(0.6), math.log(1.8), math.log(0.7)],
                                   [math.log(1.9), math.log(0.55), math.log(1.9)]])
def test_converges_from_three_starts_despite_solver_noise(start):
    res = lm.solve(problem(), start, LOWER, UPPER, lm.Settings(mu=1e-6))
    assert np.max(np.abs(np.asarray(res.theta) - TRUE)) < 0.02, (res.theta, res.stop_reason)
    assert res.cost < 0.01 * res.start_cost
    assert res.stop_reason in ("ftol", "xtol", "no_improvement")
    assert res.runs < 200


def test_the_regularisation_pulls_towards_the_start():
    weak = lm.solve(problem(), [0.0] * 3, LOWER, UPPER, lm.Settings(mu=1e-6))
    strong = lm.solve(problem(), [0.0] * 3, LOWER, UPPER, lm.Settings(mu=1e3))
    assert np.linalg.norm(strong.theta) < np.linalg.norm(weak.theta)


def test_bounds_are_respected():
    seen = []

    def f(points):
        seen.extend(points)
        return problem()(points)
    # the truth of the first parameter is outside the box: the solution sits on the bound
    lo, hi = [math.log(0.5), math.log(0.5), math.log(0.5)], [math.log(1.1), math.log(2.0), math.log(2.0)]
    res = lm.solve(f, [0.0] * 3, lo, hi, lm.Settings(mu=1e-6))
    pts = np.asarray(seen)
    assert np.all(pts >= np.asarray(lo) - 1e-12) and np.all(pts <= np.asarray(hi) + 1e-12)
    assert res.theta[0] == pytest.approx(hi[0])


def test_a_failed_evaluation_in_the_lambda_round_is_skipped():
    k = {"n": 0}

    def fail(p):
        # every third lambda candidate fails (not the start or a Jacobian column)
        k["n"] += 1
        return k["n"] > 4 and k["n"] % 3 == 0 and not np.allclose(p, 0.0)
    res = lm.solve(problem(fail=fail), [0.0] * 3, LOWER, UPPER, lm.Settings(mu=1e-6, max_iterations=40))
    assert np.max(np.abs(np.asarray(res.theta) - TRUE)) < 0.03


def test_a_failed_jacobian_column_is_retried_at_half_step_then_frozen():
    calls = []
    h = 0.1 * (UPPER[1] - LOWER[1]) / 2
    # parameter 1's forward points fail at the full step and the half step
    fail = lambda p: abs(abs(p[1] - 0.0) - h) < 1e-9 or abs(abs(p[1] - 0.0) - h / 2) < 1e-9
    res = lm.solve(problem(calls, fail=fail), [0.0] * 3, LOWER, UPPER, lm.Settings(mu=1e-6, max_iterations=1))
    assert (0, 1) in res.frozen_events
    assert calls[:2] == [4, 1]                    # n + 1, then the one retried column
    assert res.iterations[0].frozen == [1]
    assert res.theta[1] == 0.0                    # frozen for this iteration


def test_batch_sizes_jacobian_and_lambda_rounds():
    calls = []
    st = lm.Settings(mu=1e-6, max_iterations=3)
    lm.solve(problem(calls), [0.0] * 3, LOWER, UPPER, st)
    n, ladder = 3, len(st.lambdas)
    assert calls[0] == n + 1                      # the start and one column per parameter
    assert calls[1] <= ladder and calls[1] >= ladder - 2   # the ladder at once (identical projections merged)
    assert calls[2] == n                          # later Jacobian rounds reuse the accepted point
    central = []
    lm.solve(problem(central), [0.0] * 3, LOWER, UPPER, lm.Settings(mu=1e-6, max_iterations=1, central=True))
    assert central[0] == 2 * n + 1


def test_resume_from_the_stored_rounds_gives_the_same_result():
    st = lm.Settings(mu=0.1)
    full = lm.solve(problem(), [0.0] * 3, LOWER, UPPER, st)
    stored = []

    class Killed(Exception):
        pass

    def checkpoint(k, rec, rounds):
        stored[:] = [dict(r) for r in rounds]

    def dying(points, _f=problem(), _n={"k": 0}):
        _n["k"] += 1
        if _n["k"] > 4:
            raise Killed()
        return _f(points)
    with pytest.raises(Killed):
        lm.solve(dying, [0.0] * 3, LOWER, UPPER, st, on_round=checkpoint)
    assert len(stored) == 4
    calls = []
    resumed = lm.solve(problem(calls), [0.0] * 3, LOWER, UPPER, st, rounds=stored)
    assert resumed.theta == full.theta and resumed.cost == full.cost and resumed.runs == full.runs
    assert sum(calls) == full.runs - sum(len(r["points"]) for r in stored)
    with pytest.raises(lm.LMError):
        lm.solve(problem(), [0.1] * 3, LOWER, UPPER, st, rounds=stored)


def test_the_start_run_failing_is_an_error():
    with pytest.raises(lm.LMError):
        lm.solve(problem(fail=lambda p: True), [0.0] * 3, LOWER, UPPER)


# --- identifiability ------------------------------------------------------------

def test_a_parameter_without_effect_returns_to_its_prior():
    def model(theta):
        return _model(theta[:3])                  # the fourth parameter does nothing
    lo, hi = LOWER + [math.log(0.5)], UPPER + [math.log(2.0)]
    f = problem(model=model)
    res = lm.solve(f, [0.0] * 4, lo, hi, lm.Settings(mu=0.1))
    rep = lm.identifiability(f, res.theta, lo, hi, ["a", "k1", "c", "dead"], mu=0.1)
    assert rep.verdict == ["informed", "informed", "informed", "returned to prior"]
    assert rep.ratio[3] == pytest.approx(1 / math.sqrt(0.1), rel=1e-3)   # exactly the prior
    assert rep.sensitivity[3] == 0.0 and min(rep.sensitivity[:3]) > 0
    assert rep.runs == 8
    assert any("dead" in u and "not determined" in u for u in rep.undetermined)


def test_two_compensating_parameters_show_as_one_combination():
    def model(theta):
        # growth and mortality: only their difference matters
        return _model(np.array([theta[0] - theta[3], theta[1], theta[2]]))
    lo, hi = LOWER + [math.log(0.5)], UPPER + [math.log(2.0)]
    f = problem(model=model, obs=_model(TRUE))
    res = lm.solve(f, [0.0] * 4, lo, hi, lm.Settings(mu=1e-3))
    rep = lm.identifiability(f, res.theta, lo, hi, ["growth", "k1", "c", "mortality"], mu=1e-3)
    v = np.asarray(rep.eigenvectors[0])
    assert abs(v[0]) == pytest.approx(abs(v[3]), abs=0.02) and abs(v[0]) > 0.69
    assert v[0] * v[3] > 0                        # growth + mortality together is free
    assert "growth" in rep.undetermined[0] and "mortality" in rep.undetermined[0]
    assert rep.correlation[0][3] == pytest.approx(1.0, abs=0.01)
    assert rep.condition_number > 1e4


def test_compensation_by_a_ratio_gives_correlation_minus_one():
    # residuals depend on theta0 + theta1 (e.g. a rate and its multiplier on the other side)
    def model(theta):
        return _model(np.array([theta[0] + theta[1], 0.0, theta[2]]))
    f = problem(model=model, obs=_model(np.array([0.2, 0.0, 0.1])))
    rep = lm.identifiability(f, [0.1, 0.1, 0.1], LOWER, UPPER, ["a", "b", "c"], mu=1e-3)
    assert rep.correlation[0][1] == pytest.approx(-1.0, abs=0.01)
    assert "a" in rep.undetermined[0] and "b" in rep.undetermined[0]


def test_combination_text():
    assert lm.combination([0.7071, 0.0, -0.7071], ["a", "b", "c"]) == "0.71 a - 0.71 c"
    assert lm.combination([-0.6, 0.8, 0.0], ["a", "b", "c"]) == "0.80 b - 0.60 a"


# --- the spec (LM1.2): reads the optional Finnish study study, runs nothing ----------------------

import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYH = ROOT / "LakePyhajarviFinland.txt"
needs_pyh = pytest.mark.needs_file("LakePyhajarviFinland.txt")


def lm_problems(raw):
    from aquatox.calibration import spec as sp
    with pytest.raises(sp.SpecError) as exc:
        sp.check(raw)
    return "\n".join(exc.value.problems)


def test_steps_below_xtol_are_not_run():
    """At the minimum every lambda's step is ~0: no lambda round is run (it
    would only measure the solver's noise) and the search stops with xtol."""
    calls = []

    def f(points):
        calls.append(len(points))
        return [list(np.asarray(p) - 0.3) for p in points]
    res = lm.solve(f, [0.3, 0.3], [-1.0, -1.0], [1.0, 1.0], lm.Settings(mu=0.0))
    assert calls == [3] and res.stop_reason == "xtol" and res.runs == 3
    assert res.theta == pytest.approx([0.3, 0.3])


# --- the engine (step 3/4): rounds through Runner.evaluate, no AQUATOX run ---

A_TRUE, D_TRUE = 1.1, 0.006


class _Fake:
    """A fake evaluator result: the vector the run was given."""

    ok, reason, seconds = True, "", 0.0

    def __init__(self, vector):
        self.vector = dict(vector)


def _fake_score(camp, result, observations):
    """Residuals of 12 observations per target, smooth in log(a), log(d),
    zero (but for a fixed 1 % 'noise') at A_TRUE, D_TRUE."""
    a = next(v for k, v in result.vector.items() if k.endswith(":p_max"))
    d = next(v for k, v in result.vector.items() if k.endswith(":decay_max_refr"))
    u, v = math.log(a / A_TRUE), math.log(d / D_TRUE)
    m, res = {}, {}
    for j, t in enumerate(camp.targets):
        rs = []
        for i in range(12):
            r = 0.4 * math.sin(i + j) * u + 0.3 * math.cos(2 * i) * v + 0.2 * u * u + 0.01 * math.sin(7 * i + j)
            res[f"{t}|1992-01-{i + 1:02d}|s|s|surface|"] = [r, 1.0]
            rs.append(r)
        rmse = math.sqrt(sum(r * r for r in rs) / len(rs))
        m[f"fit:{t}:rmse"] = m[f"val:{t}:rmse"] = rmse
    return {"status": "ok", "reason": "", "seconds": 0.01, "metrics": m, "budget": {}, "violations": [],
            "solver": {}, "constraints": {}, "residuals": res}


@pytest.fixture
def fake_runs(monkeypatch):
    from aquatox.calibration import engine
    calls = []

    def worker(job):
        vec = {e.key: e.value for e in job[1].entries.values()}
        calls.append(vec)
        return _Fake(vec)
    monkeypatch.setattr(engine, "_worker", worker)
    monkeypatch.setattr(engine, "score", _fake_score)
    return calls


