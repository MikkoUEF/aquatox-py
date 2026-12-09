# tests/test_hydraulics.py
"""Velocity and washout, manual 3.2 and 3.3."""
from datetime import datetime
from pathlib import Path

import pytest

from aquatox.hydraulics import (
    average_flow,
    habitat_velocity_factors,
    habitat_weighted_velocity,
    run_velocity,
    washout_rate,
)
from aquatox.io_utils import ScenarioIO

ROOT = Path(__file__).resolve().parent.parent


# ---- eq. 15-16: velocity ---------------------------------------------------

def test_average_flow_is_the_mean_of_inflow_and_discharge():
    assert average_flow(inflow=100.0, discharge=50.0) == pytest.approx(75.0)


def test_run_velocity_matches_hand_computed_example():
    # 86400 m3/d through 1 m2 is 1 m/s = 100 cm/s: a clean round-trip check
    # of the unit conversion in eq. (15) (m3/d -> m3/s -> cm/s).
    assert run_velocity(avg_flow=86400.0, xsec_area=1.0) == pytest.approx(100.0)


def test_run_velocity_is_zero_without_a_cross_section():
    """No bundled scenario supplies XSecArea (CLAUDE.md 5.11/5.13); calling
    with a non-positive area must not raise or divide by zero."""
    assert run_velocity(avg_flow=100.0, xsec_area=0.0) == 0.0
    assert run_velocity(avg_flow=100.0, xsec_area=-5.0) == 0.0


# ---- Table 4: habitat velocity conversion factors --------------------------

@pytest.mark.parametrize("discharge,expected", [
    (0.0, (1.0, 1.6, 0.36)),
    (2.59e5 - 1.0, (1.0, 1.6, 0.36)),
    (2.59e5, (1.0, 1.3, 0.46)),
    (5.18e5, (1.0, 1.1, 0.56)),
    (7.77e5, (1.0, 1.0, 0.66)),
    (1e9, (1.0, 1.0, 0.66)),
])
def test_habitat_velocity_factors_match_table_4(discharge, expected):
    assert habitat_velocity_factors(discharge) == pytest.approx(expected)


def test_habitat_weighted_velocity_reduces_to_run_velocity_when_all_run():
    weighted = habitat_weighted_velocity(
        run_vel=50.0, discharge=1e5, pct_run=100.0, pct_riffle=0.0, pct_pool=0.0
    )
    assert weighted == pytest.approx(50.0)


def test_habitat_weighted_velocity_uses_skensveds_real_percentages():
    """Skensved is the only bundled scenario with real riffle/pool
    percentages (50/45/5, CLAUDE.md 5.12) -- ground the weighting in the one
    real case that exists rather than only invented numbers."""
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "Skensved Denmark TCE.txt"))
    discharge = 1.0e5  # below the first Table 4 threshold
    run_f, riffle_f, pool_f = habitat_velocity_factors(discharge)
    run_vel = 20.0
    expected = (
        env.pct_run / 100.0 * run_vel * run_f
        + env.pct_riffle / 100.0 * run_vel * riffle_f
        + env.pct_pool / 100.0 * run_vel * pool_f
    )
    weighted = habitat_weighted_velocity(
        run_vel, discharge, env.pct_run, env.pct_riffle, env.pct_pool
    )
    assert weighted == pytest.approx(expected)
    # Riffles are faster and dominate the site (50%), so the weighted
    # velocity must exceed the plain run velocity at this low discharge.
    assert weighted > run_vel


# ---- eq. 17: washout --------------------------------------------------------

def test_washout_rate_matches_hand_computed_example():
    # Discharge/Volume = 0.1 /d, times a concentration of 5.0 g/m3.
    assert washout_rate(state_value=5.0, discharge=100.0, volume=1000.0) == pytest.approx(0.5)


def test_washout_rate_is_zero_without_volume():
    assert washout_rate(state_value=5.0, discharge=100.0, volume=0.0) == 0.0


def test_washout_is_zero_for_a_negative_discharge():
    """TStateVariable.Washout: Disch < Small gives no washout, not a gain."""
    assert washout_rate(state_value=5.0, discharge=-100.0, volume=1000.0) == 0.0


def test_washout_rate_against_a_real_scenarios_flows():
    """Grounded in the optional Finnish study's real discharge and volume on one date, not
    only invented numbers."""
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "LakePyhajarviFinland.txt"))
    day = datetime(1992, 1, 15)
    discharge = env.get_outflow(day)
    assert discharge > 0.0
    rate = washout_rate(state_value=1.0, discharge=discharge, volume=env.volume)
    assert rate == pytest.approx(discharge / env.volume)
