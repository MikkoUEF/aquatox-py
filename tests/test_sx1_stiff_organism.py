"""Packet SX1: a stiff, near-extinct organism must not throttle the
adaptive solver (Corrected mode only; aquatox.solver STIFF_BIOMASS,
``quasi_steady_update``, CLAUDE.md 5.122)."""
import math

import pytest

from aquatox import solver as S


# --- the exact update -------------------------------------------------------

def _numeric_mean(b0, src, lam, h, n=200000):
    steady = src / lam
    dt = h / n
    return sum(steady + (b0 - steady) * math.exp(-lam * (i + 0.5) * dt) for i in range(n)) / n


@pytest.mark.parametrize("b0,src,lam,h", [(1e-8, 1e-5, 1e3, 0.5), (3e-9, 2e-6, 135.0, 0.02),
                                          (5e-7, 0.0, 2500.0, 0.1), (1e-9, 4e-4, 16000.0, 1.0)])
def test_update_is_the_exact_solution_and_its_mean(b0, src, lam, h):
    end, mean = S.quasi_steady_update(b0, src, lam, h)
    steady = src / lam
    assert end == pytest.approx(steady + (b0 - steady) * math.exp(-lam * h), rel=1e-12, abs=1e-30)
    assert mean == pytest.approx(_numeric_mean(b0, src, lam, h), rel=1e-6, abs=1e-30)   # midpoint rule
    # the change is the frozen input less the loss at the mean: what the
    # other states receive in the stages is what the organism loses
    assert end - b0 == pytest.approx(h * (src - lam * mean), rel=1e-9, abs=1e-24)


def test_for_a_large_lambda_h_the_update_is_input_over_loss():
    end, _ = S.quasi_steady_update(2e-8, 1e-5, 1000.0, 0.005)      # lambda h = 5
    assert abs(end - 1e-8) / (2e-8 - 1e-8) == pytest.approx(math.exp(-5.0))
    end, _ = S.quasi_steady_update(2e-8, 1e-5, 1000.0, 0.5)
    assert end == pytest.approx(1e-8, rel=1e-12)


# --- the adaptive step ------------------------------------------------------

def _toy(lam, src, k_slow=0.3):
    """y0 decays slowly; y1 is an organism fed at a constant rate ``src``
    and lost at ``lam`` x y1 into y2 (its detritus)."""
    def f(t, y):
        return [-k_slow * y[0], src - lam * y[1], lam * y[1]]
    return f


def test_a_stiff_small_organism_stops_limiting_the_step():
    lam, src = 1.0e4, 1.0e-5            # B* = 1e-9 mg/L, relaxation time 1e-4 d
    f = _toy(lam, src)
    y = [1.0, 1.2e-9, 0.5]
    plain = S.adaptive_step(f, 0.0, y, 0.5, 1e-3, 1e-10)
    rule = S.adaptive_step(f, 0.0, y, 0.5, 1e-3, 1e-10, stiff_watch=[1])
    assert plain.step_used < 1e-3 and plain.rejected_limits and set(plain.rejected_limits) == {1}
    assert rule.step_used == 0.5 and rule.quasi_steady == [1] and rule.attempts == 1
    assert rule.values[1] == pytest.approx(src / lam, rel=1e-9)
    assert rule.values[0] == pytest.approx(math.exp(-0.15), rel=1e-6)
    # y1 + y2 gain exactly the input over the step
    assert (rule.values[1] + rule.values[2]) - (y[1] + y[2]) == pytest.approx(src * 0.5, rel=1e-9)


def test_the_rule_leaves_large_slow_and_unwatched_states_alone():
    for lam, src, y1 in ((1.0e4, 0.1, 1.2e-5),          # stiff, but above STIFF_BIOMASS
                         (0.1, 1e-8, 2e-7),              # small, but lambda h = 0.05 < 2
                         (-0.5, 1e-8, 2e-7)):            # growing
        f = _toy(lam, src)
        y = [1.0, y1, 0.5]
        plain = S.adaptive_step(f, 0.0, y, 0.5, 1e-3, 1e-10)
        rule = S.adaptive_step(f, 0.0, y, 0.5, 1e-3, 1e-10, stiff_watch=[1])
        assert rule.quasi_steady == []
        assert rule.values == plain.values and rule.step_used == plain.step_used
    # not watched: the plain step
    f = _toy(1.0e4, 1.0e-5)
    y = [1.0, 1.2e-9, 0.5]
    assert S.adaptive_step(f, 0.0, y, 0.5, 1e-3, 1e-10, stiff_watch=[]).values == \
        S.adaptive_step(f, 0.0, y, 0.5, 1e-3, 1e-10).values


def test_stats_count_the_checks_and_their_evaluations():
    stats = S.SolverStats()
    S.adaptive_step(_toy(1.0e4, 1.0e-5), 0.0, [1.0, 1.2e-9, 0.5], 0.5, 1e-3, 1e-10,
                    stiff_watch=[0, 1], stats=stats)
    # y0 is 1 mg/L: not small, so no finite difference for it
    assert stats.stiff_checks == 1 and stats.evaluations == 1
    assert "quasi_steady" in stats.summary() and stats.summary()["stiff_checks"] == 1


# --- whole runs ---------------------------------------------------------------

import contextlib
import io
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BURBOT = "LgGameFish1: [Burbot]"


def _run(study, mode, start=None, days=None, rule=True, ice=None, layer1="explicit"):
    from aquatox.core import Simulation
    from aquatox.io_utils import ScenarioIO
    with contextlib.redirect_stdout(io.StringIO()):
        env, state_vars = ScenarioIO.load_initial_conditions(str(study))
        solver = S.ODESolver.from_setup(env.setup)
        solver.quasi_steady_rule = rule
        sim = Simulation(env=env, state_vars=state_vars, solver=solver).set_mode(mode) \
            .set_layer1_solver(layer1)
        if ice is not None:
            from aquatox import ice as _ice
            _ice.set_ice(sim, _ice.build(ice_series=str(ice)))
        start = start or env.setup.first_day
        end = start + timedelta(days=days) if days else env.setup.last_day
        sim.run(time_end=end, dt_days=env.setup.store_step_size, time_start=start)
    return sim


@pytest.mark.parametrize("study", [
    "LakePyhajarviFinland.txt", "Lake Jesup FL.txt", "Onondaga Lake NY Sed Diagenesis.txt",
    pytest.param("Lake Ontario PCBs.txt", marks=pytest.mark.slow),         # ~15 min
    pytest.param("Skensved Denmark TCE.txt", marks=pytest.mark.slow),      # ~15 min
])
def test_bundled_studies_without_such_an_organism_are_unchanged(study, untracked_file):
    """No organism of these studies is small and stiff: a year in Corrected
    mode is bit for bit the plain solver's, although small organisms that
    limit a step are tested (finite differences without side effects).
    Lake George is the sixth bundled study: see the next test."""
    path = untracked_file(study)
    on = _run(path, "corrected", days=365)
    off = _run(path, "corrected", days=365, rule=False)
    assert on.solver.stats.quasi_steady == {}
    assert on.output_results() == off.output_results()
    assert on.solver.stats.accepted == off.solver.stats.accepted


@pytest.mark.needs_file("Lake George NY.txt")
def test_lake_george_mysid_is_the_rule_in_a_bundled_study():
    """Lake George's epilimnion Mysid (TMax 16, 20-22 deg C in summer 1971)
    is the bundled case of the stiff, near-extinct organism: in Corrected
    mode the rule moves it, the run takes a fraction of the steps, and every
    other output stays within the file's relative error (1e-3) of the plain
    solver. In Aquatox mode the rule is off: not even a test is made."""
    start = datetime(1971, 6, 20)
    on = _run(ROOT / "Lake George NY.txt", "corrected", start=start, days=30)
    off = _run(ROOT / "Lake George NY.txt", "corrected", start=start, days=30, rule=False)
    assert on.solver.stats.quasi_steady.get("PredInvt1: [Mysid]", 0) > 0
    assert on.solver.stats.accepted < off.solver.stats.accepted / 2
    rel_error = on.solver.relative_error
    for (t, a), (_, b) in zip(on.output_results(), off.output_results()):
        for name, va in a.items():
            vb = b[name]
            if not isinstance(va, float) or name in on.solver.stats.quasi_steady:
                continue
            assert abs(va - vb) <= rel_error * max(abs(vb), 1e-12), (t, name, va, vb)
    aq = _run(ROOT / "Lake George NY.txt", "aquatox", start=start, days=10)
    assert aq.solver.stats.stiff_checks == 0 and aq.solver.stats.quasi_steady == {}


REFERENCE = Path(__file__).resolve().parent / "data" / "sx1_s4_burbot_reference.csv"


