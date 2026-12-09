# tests/test_algal_diagnostics.py
"""Packet H1: opt-in algal-budget diagnostic instrumentation, and the real
finding it produced. See aquatox/algae.py's plant_net_rate docstring and
CLAUDE.md 5.41 for the full derivation. The diagnostic-instrumentation
tests below still pin H1's own measurement; the Sediment test was updated
for 5.45's MeanDischarge fix, and the two predation tests were updated in place for H3's fix (CLAUDE.md
5.43) rather than kept as a stale record of the bug -- see each test's
own docstring for what it used to pin and why.
"""
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aquatox.algae import plant_net_rate
from aquatox.core import Simulation
from aquatox.state import Plant

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = str(ROOT / "LakePyhajarviFinland.txt")
REFERENCE = ROOT / "tests" / "references" / "LakePyhajarviFinland.txt"
CYCLOTELLA = "Diatoms1: [Cyclotella nana]"


@pytest.fixture(scope="module")
def parsed():
    return Simulation.parse_scenario(FINNISH_STUDY)


def _find_plant(state_vars, name):
    return next(sv for sv in state_vars if isinstance(sv, Plant) and sv.name == name)


def test_diagnostics_none_does_not_change_the_return_value(parsed):
    """The opt-in parameter must be a pure instrumentation addition --
    calling with and without ``diagnostics`` must return the identical
    rate for the identical state."""
    env, state_vars = parsed
    sim = Simulation.from_parsed(env, state_vars)
    plant = _find_plant(sim.state_vars, CYCLOTELLA)

    rate_without = plant_net_rate(plant, datetime(1992, 1, 1), 1.0, sim.env, sim.state_vars)
    rate_with = plant_net_rate(
        plant, datetime(1992, 1, 1), 1.0, sim.env, sim.state_vars, diagnostics={}
    )
    assert rate_without == rate_with


def test_diagnostics_dict_carries_every_named_term(parsed):
    env, state_vars = parsed
    sim = Simulation.from_parsed(env, state_vars)
    plant = _find_plant(sim.state_vars, CYCLOTELLA)

    terms = {}
    plant_net_rate(plant, datetime(1992, 1, 1), 1.0, sim.env, sim.state_vars, diagnostics=terms)

    for key in (
        "biomass", "Photosyn", "Respir", "Excret", "Other Mort", "Sediment",
        "Washout", "Lt_LIM", "N_LIM", "PO4_LIM", "CO2_LIM", "Temp_LIM",
        "Nutr_LIM", "PProd_LIM", "net_growth",
    ):
        assert key in terms, key


def test_simulation_algal_diagnostics_target_records_one_row_per_day(parsed):
    env, state_vars = parsed
    sim = Simulation.from_parsed(env, state_vars)
    sim.algal_diagnostics_target = CYCLOTELLA
    sim.run(time_start=datetime(1992, 1, 1), time_end=datetime(1992, 1, 10), dt_days=1.0)

    assert len(sim.algal_diagnostics) == 10
    dates = [t for t, _ in sim.algal_diagnostics]
    assert dates == sorted(dates)
    assert dates[0] == datetime(1992, 1, 1)


def test_algal_diagnostics_target_none_leaves_it_empty(parsed):
    """Default behaviour -- the overwhelming majority of callers -- is
    completely unaffected."""
    env, state_vars = parsed
    sim = Simulation.from_parsed(env, state_vars)
    sim.run(time_start=datetime(1992, 1, 1), time_end=datetime(1992, 1, 5), dt_days=1.0)
    assert sim.algal_diagnostics == []


def test_sediment_is_no_longer_zero(parsed):
    """CLAUDE.md 5.41's secondary finding, now fixed (5.45): this test used
    to pin Sediment == 0.0 every day, because Environment.mean_discharge
    read the file's own literal ``MeanDischarge: 0``. The run now
    recomputes it (tests/test_mean_discharge.py pins the values)."""
    env, state_vars = parsed
    assert env.mean_discharge == 0.0

    sim = Simulation.from_parsed(env, state_vars)
    sim.algal_diagnostics_target = CYCLOTELLA
    sim.run(time_start=datetime(1992, 1, 1), time_end=datetime(1992, 1, 10), dt_days=1.0)
    assert all(terms["Sediment"] > 0.0 for _, terms in sim.algal_diagnostics)


@pytest.mark.needs_file("tests/references/LakePyhajarviFinland.txt")
def test_predation_no_longer_saturates_once_prey_is_scarce():
    """H1's own diagnosis, now fixed by H3 -- this test used to pin the
    bug (CLAUDE.md 5.41 still has the original numbers: predation
    saturating at -1.0/d, 100% of standing biomass consumed per day,
    within a month, while Windows' own reference showed exactly 0.0
    throughout). H3 wired eq. (94)'s SatFeeding saturation-kinetics term
    into aquatox.foodweb.FoodWeb.compute_rates() (CLAUDE.md 5.43), and
    this pins the fixed behaviour: predation on a scarce prey no longer
    runs away to the hard "can't exceed 100% of prey" cap.
    """
    env, state_vars = Simulation.parse_scenario(FINNISH_STUDY)
    sim = Simulation.from_parsed(env, state_vars)
    plant = _find_plant(sim.state_vars, CYCLOTELLA)

    t = datetime(1992, 1, 1)
    end = datetime(1992, 1, 31)
    worst_specific = 0.0
    while t <= end:
        food_web_rates = sim.env.food_web.compute_rates(t, 1.0, sim.env, sim.state_vars)
        biomass = plant.value
        our_predation = food_web_rates.get(CYCLOTELLA, 0.0)
        if biomass > 0:
            specific = our_predation / biomass
            worst_specific = min(worst_specific, specific)
        sim.run(time_start=t, time_end=t + timedelta(days=1), dt_days=1.0)
        t += timedelta(days=1)

    # Nowhere near the old -1.0/d (100%/day) saturation.
    assert worst_specific > -0.5, worst_specific


def test_fhalfsat_and_bmin_are_now_read_by_the_food_web(parsed):
    """The root cause H1 named, now fixed by H3: both eq. (94)'s FHalfSat
    and eq. (95)'s BMin are real, correctly parsed AnimalParams fields
    (packets D4/D5, F2's own _ANIMAL_FIELDS) that
    aquatox.foodweb.FoodWeb.compute_rates() now actually reads (CLAUDE.md
    5.43), not just parses and discards."""
    env, state_vars = parsed
    rotifer = next(
        sv for sv in state_vars
        if getattr(sv, "params", None) is not None
        and getattr(sv.params, "name", None) == "Rotifer, Keratella"
    )
    assert rotifer.params.f_half_sat == pytest.approx(0.2)
    assert rotifer.params.b_min == pytest.approx(0.06)

    import inspect
    from aquatox import foodweb as fw
    source = inspect.getsource(fw.FoodWeb.compute_rates)
    assert "f_half_sat" in source
    assert "b_min" in source
