# tests/test_mean_discharge.py
"""MeanDischarge (eq. 70's sinking-turbulence impedance, eq. 165-167) is
recomputed during the run -- Environment.recompute_mean_discharge,
CLAUDE.md 5.45. Before this, the file's own ``MeanDischarge: 0`` was used
as-is, zeroing every alga's Sediment term (5.41)."""
from datetime import datetime
from pathlib import Path

import pytest

from aquatox.core import Simulation
from aquatox.regression import read_reference_aquatox_txt

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = str(ROOT / "LakePyhajarviFinland.txt")
REFERENCE = ROOT / "tests" / "references" / "LakePyhajarviFinland.txt"
CYCLOTELLA = "Diatoms1: [Cyclotella nana]"


@pytest.fixture(scope="module")
def parsed():
    return Simulation.parse_scenario(FINNISH_STUDY)


def _sim(parsed):
    env, state_vars = parsed
    return Simulation.from_parsed(env, state_vars)


def test_mean_of_the_coming_year_of_table3_discharge(parsed):
    """Constant volume: discharge = inflow - evaporation, averaged over the
    year starting at ``t`` (a series constant within each year)."""
    env = _sim(parsed).env
    env.volume_method = "constant"
    env.evap_m3_per_day = 1000.0
    env.inflow_series = {
        datetime(2001, 1, 1): 5000.0, datetime(2001, 12, 31): 5000.0,
        datetime(2002, 1, 1): 9000.0, datetime(2002, 12, 31): 9000.0,
    }
    assert env.recompute_mean_discharge(datetime(2001, 1, 1)) == pytest.approx(4000.0)
    assert env.mean_discharge == pytest.approx(4000.0)
    assert env.recompute_mean_discharge(datetime(2002, 1, 1)) == pytest.approx(8000.0)


def test_no_flow_series_keeps_the_files_value(parsed):
    env = _sim(parsed).env
    env.inflow_series = {}
    env.outflow_series = {}
    env.mean_discharge = 1234.0
    assert env.recompute_mean_discharge(datetime(1992, 1, 1)) == 1234.0


def test_finnish_study_values_match_those_implied_by_windows(parsed):
    """5.45: eq. (70) solved for MeanDischarge from Windows' own columns
    gives ~418,000 (Jan-Jun 1992), ~339,000 (after the 1992-06-23
    overturn) and ~323,700 (1993)."""
    env = _sim(parsed).env
    assert env.mean_discharge == 0.0  # the file's own saved value
    assert env.recompute_mean_discharge(datetime(1992, 1, 1)) == pytest.approx(418_688, rel=1e-4)
    assert env.recompute_mean_discharge(datetime(1992, 6, 23)) == pytest.approx(339_000, rel=0.01)
    assert env.recompute_mean_discharge(datetime(1993, 1, 1)) == pytest.approx(323_700, rel=1e-3)


def test_run_recomputes_at_its_start(parsed):
    sim = _sim(parsed)
    sim.run(time_start=datetime(1992, 1, 1), time_end=datetime(1992, 1, 2), dt_days=1.0)
    assert sim.env.mean_discharge == pytest.approx(418_688, rel=1e-4)


@pytest.mark.needs_file("tests/references/LakePyhajarviFinland.txt")
def test_cyclotella_sinking_matches_windows_jan_to_mar_1992(parsed):
    """Specific Sediment rate (/d) vs Windows' column read as %/d (5.41's
    convention). Independent of the (still different) biomass, so it pins
    eq. (70) itself. 1992-01-01 is excluded: every Windows process column
    reads ~1/10 of its steady value on the first reporting day."""
    ref = read_reference_aquatox_txt(REFERENCE)
    windows = ref.series["Cyclotella nana Sediment"]
    sim = _sim(parsed)
    sim.algal_diagnostics_target = CYCLOTELLA
    sim.run(time_start=datetime(1992, 1, 1), time_end=datetime(1992, 3, 1), dt_days=1.0)
    ours = dict(sim.algal_diagnostics)
    for day in (datetime(1992, 1, 15), datetime(1992, 2, 1), datetime(1992, 2, 15), datetime(1992, 3, 1)):
        terms = ours[day]
        specific = terms["Sediment"] / terms["biomass"]
        assert specific == pytest.approx(windows[day] / 100.0, rel=0.05), day
