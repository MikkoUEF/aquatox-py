# tests/test_foodweb.py
"""aquatox.foodweb, manual 4.3 eq. (91)-(100) (packet D4).

No test file existed for this module before this packet -- it was
previously-untested existing code (predator/prey weighted consumption,
adaptive preferences via the scenario's own TrophInt blocks) that
Animal.consumption_rate's permanent 0.0 placeholder made a silent no-op.
D4's job was making it real: a genuine, temperature-corrected CMax
(``_effective_consumption_rate``) and crediting egested mass to detritus
instead of letting it vanish (a real mass-balance gap, see the docstring
in aquatox/foodweb.py and CLAUDE.md 5.16/5.24).
"""
import math
from datetime import timedelta
from pathlib import Path

import pytest

from aquatox.core import Simulation
from aquatox.state import Animal, Detritus, EnvironmentalDriver
from aquatox.foodweb import (
    FoodWeb,
    FoodWebInteraction,
    _defecation_sinks,
    _effective_consumption_rate,
)
from aquatox import photosynthesis as ps

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# _effective_consumption_rate
# ---------------------------------------------------------------------------

class _FakeParams:
    def __init__(self, **kw):
        self.q10 = kw.get("q10", 2.0)
        self.t_opt = kw.get("t_opt", 20.0)
        self.t_max = kw.get("t_max", 35.0)
        self.t_ref = kw.get("t_ref", 2.0)
        self.use_allom_c = kw.get("use_allom_c", False)
        self.ca = kw.get("ca")
        self.cb = kw.get("cb")
        self.mean_weight = kw.get("mean_weight")
        self.c_max = kw.get("c_max")


class _FakePredator:
    def __init__(self, params=None, consumption_rate=0.0):
        self.params = params
        self.consumption_rate = consumption_rate


def test_effective_consumption_rate_uses_direct_cmax_times_tcorr():
    params = _FakeParams(c_max=2.0)
    predator = _FakePredator(params)
    rate = _effective_consumption_rate(predator, temperature=20.0)
    expected_tcorr = ps.temp_correction(20.0, 20.0, 35.0, 2.0, 2.0)
    assert rate == pytest.approx(2.0 * expected_tcorr)


def test_effective_consumption_rate_uses_allometric_cmax():
    params = _FakeParams(use_allom_c=True, ca=0.628, cb=-0.3, mean_weight=300.0, c_max=999.0)
    predator = _FakePredator(params)
    rate = _effective_consumption_rate(predator, temperature=20.0)
    c_max = 0.628 * 300.0 ** -0.3
    expected_tcorr = ps.temp_correction(20.0, 20.0, 35.0, 2.0, 2.0)
    assert rate == pytest.approx(c_max * expected_tcorr)


def test_effective_consumption_rate_falls_back_without_params_or_temperature():
    predator = _FakePredator(params=None, consumption_rate=1.5)
    assert _effective_consumption_rate(predator, temperature=20.0) == pytest.approx(1.5)
    params = _FakeParams()
    predator2 = _FakePredator(params, consumption_rate=1.5)
    assert _effective_consumption_rate(predator2, temperature=None) == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# _defecation_sinks
# ---------------------------------------------------------------------------

def test_defecation_goes_half_and_half_to_sedimented_detritus():
    """AQUATOX's source: all defecation is sedimented detritus, split by
    Def2SedLabDetr = 0.5 (CLAUDE.md 5.48)."""
    water = Detritus(name="water labile", value=1.0, units="g/m3", type="labile", layer="water", phase="particulate")
    sed_lab = Detritus(name="sed labile", value=1.0, units="g/m3", type="labile", layer="sediment")
    sed_refr = Detritus(name="sed refr", value=1.0, units="g/m3", type="refractory", layer="sediment")
    sinks = dict((sv.name, f) for sv, f in _defecation_sinks([water, sed_lab, sed_refr]))
    assert sinks == {"sed labile": 0.5, "sed refr": 0.5}


# ---------------------------------------------------------------------------
# Mass balance: predator gain + prey loss + detritus gain nets to zero
# ---------------------------------------------------------------------------

def _mk_animal(name, value, consumption_rate, assimilation_eff=0.7):
    return Animal(
        name=name, value=value, units="g/m3", biomass=value,
        max_growth=0.0, mortality_rate=0.0, feeding_prefs={},
        consumption_rate=consumption_rate, assimilation_eff=assimilation_eff,
    )


def test_predation_conserves_mass_between_predator_prey_and_detritus():
    predator = _mk_animal("Pred", value=1.0, consumption_rate=0.5, assimilation_eff=0.7)
    prey = _mk_animal("Prey", value=10.0, consumption_rate=0.0)
    sed_lab = Detritus(name="L detr sed", value=0.0, units="g/m3", type="labile", layer="sediment")
    sed_refr = Detritus(name="R detr sed", value=0.0, units="g/m3", type="refractory", layer="sediment")

    food_web = FoodWeb(interactions=[
        FoodWebInteraction(predator="Pred", prey="Prey", observations=1, params=[], diet_percent=1.0, habitat_code=None),
    ])
    rates = food_web.compute_rates(t=None, dt_days=1.0, env=None, state_vars=[predator, prey, sed_lab, sed_refr])

    assert rates["Prey"] == pytest.approx(-0.5)          # ingestion = CMax*biomass = 0.5*1.0
    assert rates["Pred"] == pytest.approx(0.5 * 0.7)      # assimilated fraction
    # egested fraction, credited not vanished, half to each sedimented pool
    assert rates["L detr sed"] == pytest.approx(0.5 * 0.3 * 0.5)
    assert rates["R detr sed"] == pytest.approx(0.5 * 0.3 * 0.5)
    # Net mass change across the four compartments is exactly zero.
    assert sum(rates.values()) == pytest.approx(0.0)


def test_predation_without_a_detritus_compartment_still_conserves_predator_prey():
    """If a scenario has no sedimented detritus at all, egested
    mass has nowhere to go -- documented, not silently invented a sink."""
    predator = _mk_animal("Pred", value=1.0, consumption_rate=0.5, assimilation_eff=0.7)
    prey = _mk_animal("Prey", value=10.0, consumption_rate=0.0)
    food_web = FoodWeb(interactions=[
        FoodWebInteraction(predator="Pred", prey="Prey", observations=1, params=[], diet_percent=1.0, habitat_code=None),
    ])
    rates = food_web.compute_rates(t=None, dt_days=1.0, env=None, state_vars=[predator, prey])
    assert rates["Prey"] == pytest.approx(-0.5)
    assert rates["Pred"] == pytest.approx(0.35)
    assert set(rates) == {"Prey", "Pred"}


def test_last_consumption_and_defecation_are_tracked_for_spec_dyn_action():
    predator = _mk_animal("Pred", value=2.0, consumption_rate=0.5, assimilation_eff=0.6)
    prey = _mk_animal("Prey", value=10.0, consumption_rate=0.0)
    food_web = FoodWeb(interactions=[
        FoodWebInteraction(predator="Pred", prey="Prey", observations=1, params=[], diet_percent=1.0, habitat_code=None),
    ])
    food_web.compute_rates(t=None, dt_days=1.0, env=None, state_vars=[predator, prey])
    ingestion = 0.5 * 2.0
    assert food_web.last_consumption["Pred"] == pytest.approx(ingestion)
    assert food_web.last_defecation["Pred"] == pytest.approx(ingestion * 0.4)


# ---------------------------------------------------------------------------
# End-to-end: the food web is no longer a no-op on real data
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# eq. (94)/(95): SatFeeding saturation kinetics and the BMin floor
# (packet H3, CLAUDE.md 5.43 -- H1, 5.41, found these missing entirely)
# ---------------------------------------------------------------------------

class _FeedingParams:
    """A minimal params stand-in carrying only what eq. (94)/(95) need."""
    def __init__(self, f_half_sat=None, b_min=None):
        self.f_half_sat = f_half_sat
        self.b_min = b_min


def _mk_animal_with_params(name, value, consumption_rate, params, assimilation_eff=0.7):
    a = _mk_animal(name, value, consumption_rate, assimilation_eff)
    a.params = params
    return a


def test_sat_feeding_reduces_ingestion_when_prey_is_scarce_relative_to_fhalfsat():
    """eq. (94): with FHalfSat=1.0 and only 0.01 g/m3 of (weighted) prey
    available, SatFeeding = 0.01/(0.01+1.0) ~= 0.0099 -- ingestion should
    be reduced to about 1% of the unsaturated ceiling, not the full
    CMax*biomass the pre-H3 code always applied regardless of scarcity."""
    predator = _mk_animal_with_params(
        "Pred", value=1.0, consumption_rate=0.5,
        params=_FeedingParams(f_half_sat=1.0, b_min=0.0),
    )
    prey = _mk_animal("Prey", value=0.01, consumption_rate=0.0)
    food_web = FoodWeb(interactions=[
        FoodWebInteraction(predator="Pred", prey="Prey", observations=1, params=[], diet_percent=1.0, habitat_code=None),
    ])
    rates = food_web.compute_rates(t=None, dt_days=1.0, env=None, state_vars=[predator, prey])

    unsaturated_ingestion = 0.5 * 1.0  # CMax * biomass_pred, no SatFeeding
    sat_feeding = 0.01 / (0.01 + 1.0)
    expected_consumed = unsaturated_ingestion * sat_feeding
    assert -rates["Prey"] == pytest.approx(expected_consumed)
    assert -rates["Prey"] < unsaturated_ingestion * 0.02  # far below the old, unsaturated ceiling


def test_sat_feeding_approaches_the_old_ceiling_when_prey_is_abundant():
    """eq. (94) is a smooth saturation, not a step function: with prey
    biomass far above FHalfSat, SatFeeding approaches 1.0 and consumption
    approaches the old, unsaturated CMax*biomass_pred ceiling -- the fix
    must not throttle predation when prey is genuinely plentiful."""
    predator = _mk_animal_with_params(
        "Pred", value=1.0, consumption_rate=0.5,
        params=_FeedingParams(f_half_sat=0.1, b_min=0.0),
    )
    prey = _mk_animal("Prey", value=1000.0, consumption_rate=0.0)
    food_web = FoodWeb(interactions=[
        FoodWebInteraction(predator="Pred", prey="Prey", observations=1, params=[], diet_percent=1.0, habitat_code=None),
    ])
    rates = food_web.compute_rates(t=None, dt_days=1.0, env=None, state_vars=[predator, prey])
    unsaturated_ingestion = 0.5 * 1.0
    assert -rates["Prey"] == pytest.approx(unsaturated_ingestion, rel=1e-3)


def test_bmin_excludes_prey_below_the_minimum_feeding_threshold():
    """eq. (95): Food = Biomass - BMin, floored at 0 -- a predator will
    not forage prey below its own BMin threshold at all, independent of
    SatFeeding. Real Rotifer, Keratella value from LakePyhajarviFinland.txt:
    BMin=0.06 g/m3 (CLAUDE.md 5.41)."""
    predator = _mk_animal_with_params(
        "Pred", value=1.0, consumption_rate=0.5,
        params=_FeedingParams(f_half_sat=0.2, b_min=0.06),
    )
    prey = _mk_animal("Prey", value=0.05, consumption_rate=0.0)  # below BMin
    food_web = FoodWeb(interactions=[
        FoodWebInteraction(predator="Pred", prey="Prey", observations=1, params=[], diet_percent=1.0, habitat_code=None),
    ])
    rates = food_web.compute_rates(t=None, dt_days=1.0, env=None, state_vars=[predator, prey])
    assert "Prey" not in rates  # excluded entirely, not just reduced


def test_no_params_falls_back_to_the_pre_h3_unsaturated_behaviour():
    """A predator with no AnimalParams (params=None, e.g. a synthetic test
    animal or a real one this project could not match to a record, 5.24)
    must not crash and must fall back to the old, unsaturated behaviour --
    FHalfSat=0 makes SatFeeding exactly 1.0, and BMin=0 makes Food exactly
    Biomass, both identical to what compute_rates() did before H3."""
    predator = _mk_animal("Pred", value=1.0, consumption_rate=0.5)  # params=None
    prey = _mk_animal("Prey", value=10.0, consumption_rate=0.0)
    food_web = FoodWeb(interactions=[
        FoodWebInteraction(predator="Pred", prey="Prey", observations=1, params=[], diet_percent=1.0, habitat_code=None),
    ])
    rates = food_web.compute_rates(t=None, dt_days=1.0, env=None, state_vars=[predator, prey])
    assert rates["Prey"] == pytest.approx(-0.5)


def test_food_web_produces_real_nonzero_consumption_on_finnish_study():
    """Before packet D4, Animal.consumption_rate was permanently 0.0, so
    compute_rates() computed nothing for any of the six bundled scenarios
    -- this is the regression pin that it now does."""
    sim = Simulation.load_scenario(str(ROOT / "LakePyhajarviFinland.txt"))
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=5))
    assert sim.env.food_web is not None
    assert sim.env.food_web.last_consumption
    assert any(v > 0.0 for v in sim.env.food_web.last_consumption.values())
