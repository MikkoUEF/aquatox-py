# tests/test_boundary_loading.py
"""The ``Loading`` term of every organism's mass balance (eq. 34, eq. 91),
from the variable's own four loading slots -- Environment.boundary_loading,
CLAUDE.md 5.44. Before this, every loading slot except the water volume's
was parsed and never read, so the whole system was closed to its inflow."""
from datetime import datetime
from pathlib import Path

import pytest

from aquatox.core import Simulation
from aquatox.loadings import LoadingRecord, LoadingSlot
from aquatox.state import Animal

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = str(ROOT / "LakePyhajarviFinland.txt")
REFERENCE = ROOT / "tests" / "references" / "LakePyhajarviFinland.txt"
T = datetime(1992, 3, 1)


@pytest.fixture(scope="module")
def parsed():
    return Simulation.parse_scenario(FINNISH_STUDY)


def _env(parsed, inflow, volume=1.0e6, area=2.0e5):
    env, state_vars = parsed
    sim = Simulation.from_parsed(env, state_vars)
    sim.env.inflow_series = {T: inflow}
    sim.env.volume = volume
    sim.env.area = area
    return sim.env


def _record(inflow=None, point=None, nonpoint=None, precip=None, no_user_load=False):
    return LoadingRecord(
        no_user_load=no_user_load,
        inflow=LoadingSlot("inflow", const_load=inflow),
        point_source=LoadingSlot("point_source", const_load=point),
        direct_precip=LoadingSlot("direct_precip", const_load=precip),
        nonpoint_source=LoadingSlot("nonpoint_source", const_load=nonpoint),
    )


def test_all_four_slots_in_their_own_units(parsed):
    """inflow g/m3 * Q/V, point and nonpoint g/d / V, precip g/m2/d * A / V."""
    env = _env(parsed, inflow=5.0e4)
    record = _record(inflow=2.0, point=100.0, nonpoint=300.0, precip=0.01)
    expected = (2.0 * 5.0e4 + 100.0 + 300.0 + 0.01 * 2.0e5) / 1.0e6
    assert env.boundary_loading(record, T) == pytest.approx(expected)


def test_negative_inflow_contributes_nothing(parsed):
    """Windows' own InflowH2O is 0 wherever this project's inflow series is
    negative (CLAUDE.md 5.44); a negative inflow must not pull mass out."""
    env = _env(parsed, inflow=-6.4e5)
    assert env.boundary_loading(_record(inflow=1.0e-5), T) == 0.0


def test_no_user_load_switches_every_slot_off(parsed):
    env = _env(parsed, inflow=5.0e4)
    record = _record(inflow=2.0, point=100.0, no_user_load=True)
    assert env.boundary_loading(record, T) == 0.0


def test_missing_record_is_zero(parsed):
    env = _env(parsed, inflow=5.0e4)
    assert env.boundary_loading(None, T) == 0.0


def test_series_slot_wins_over_its_constant(parsed):
    env = _env(parsed, inflow=1.0e6)
    slot = LoadingSlot("inflow", const_load=99.0, declared_count=1, raw_series="01/03/1992,  3.0E+0000")
    record = _record()
    record.inflow = slot
    assert slot.has_series
    assert env.boundary_loading(record, T) == pytest.approx(3.0 * 1.0e6 / 1.0e6)


@pytest.mark.needs_file("tests/references/LakePyhajarviFinland.txt")
def test_rotifer_holds_through_winter_like_windows():
    """The measured consequence: Windows' Rotifer stays near 2e-8 mg/L from
    January to March, fed by its 1e-5 mg/L inflow loading; without the
    loading term ours fell to 2e-13 (five orders of magnitude)."""
    from aquatox.regression import read_reference_aquatox_txt

    env, state_vars = Simulation.parse_scenario(FINNISH_STUDY)
    sim = Simulation.from_parsed(env, state_vars)
    rotifer = next(sv for sv in sim.state_vars if isinstance(sv, Animal) and "Rotifer" in sv.name)
    sim.run(time_start=datetime(1992, 1, 1), time_end=T, dt_days=1.0)

    windows = read_reference_aquatox_txt(str(REFERENCE)).series["Rotifer, Keratella"][T]
    assert 0.5 * windows < rotifer.value < 2.0 * windows


def test_animal_diagnostics_record_the_full_budget(parsed):
    """Opt-in animal budget instrumentation (the animal counterpart of H1's
    algal_diagnostics): each reporting day records Load, the non-food-web
    losses, and the food-web Consumption/Defecation/Predation."""
    env, state_vars = parsed
    sim = Simulation.from_parsed(env, state_vars)
    target = next(sv for sv in sim.state_vars if isinstance(sv, Animal) and "Rotifer" in sv.name)
    sim.animal_diagnostics_target = target.name
    sim.run(time_start=datetime(1992, 1, 1), time_end=datetime(1992, 1, 3), dt_days=1.0)
    assert len(sim.animal_diagnostics) == 3
    _, terms = sim.animal_diagnostics[0]
    for key in ("Load", "Respiration", "Excretion", "Mortality", "Washout-Drift",
                "Consumption", "Defecation", "Predation", "biomass"):
        assert key in terms, key
    assert terms["Load"] > 0.0
