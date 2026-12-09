"""Packet H9a (an internal note, CLAUDE.md 5.69):
TAnimal.IngestSpecies' FoodDilution (animal.inc :1426-1465) and the
InorgSed60Day / InorgSedDep it reads (State.inc :682-705, :2386-2427)."""
import math
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aquatox.core import Environment, Simulation, day_number
from aquatox.foodweb import FoodWeb, FoodWebInteraction, food_dilution
from aquatox.state import Animal

ROOT = Path(__file__).resolve().parent.parent
T0 = datetime(2011, 6, 1)


class _Params:
    def __init__(self, guild, sorting, f_half_sat=0.0, b_min=0.0):
        self.guild_taxa = guild
        self.sorting = sorting
        self.f_half_sat = f_half_sat
        self.b_min = b_min
        self.n2org = self.p2org = None


class _Env:
    """Only what FoodDilution reads: InorgSedConc (mg/L), InorgSedDep
    (kg/m2/d), Volume (m3) and SurfArea (m2)."""
    def __init__(self, inorg=0.0, dep=0.0, volume=1.0e6, area=1.0e5):
        self.inorg, self.dep, self.volume, self.area = inorg, dep, volume, area

    def inorganic_sediment(self, t, state_vars):
        return self.inorg

    def inorg_sed_dep(self, t, state_vars):
        return self.dep


def test_suspension_feeder_unsorted():
    """Sorting 0: FdSub / (FdSub + Sed), both mg/L."""
    env = _Env(inorg=4.0)
    assert food_dilution(_Params("Susp Feeder", 0.0), 1.0, env, T0, []) == pytest.approx(1.0 / 5.0)


def test_suspension_feeder_sorting_09():
    """Sorting 0.9 leaves a tenth of the sediment in the ingested mix."""
    env = _Env(inorg=4.0)
    assert food_dilution(_Params("Susp Feeder", 0.9), 1.0, env, T0, []) == pytest.approx(1.0 / 1.4)
    assert food_dilution(_Params("Clam", 0.9), 1.0, env, T0, []) == pytest.approx(1.0 / 1.4)


def test_sorting_one_never_dilutes():
    env = _Env(inorg=4.0, dep=0.5)
    assert food_dilution(_Params("Susp Feeder", 1.0), 1.0, env, T0, []) == 1.0
    assert food_dilution(_Params("Sed Feeder", 1.0), 1.0, env, T0, []) == 1.0


def test_sediment_feeder_uses_deposition_per_area():
    """Sed = InorgSedDep * 1000 * 0.001 g/m2; FdSub = Food * Volume / SurfArea."""
    env = _Env(dep=0.3, volume=2.0e6, area=1.0e5)
    fd_sub = 0.5 * 2.0e6 / 1.0e5          # 10 g/m2
    sed = 0.3 * 1000.0 * 0.001            # 0.3 g/m2
    assert food_dilution(_Params("Sed Feeder", 0.0), 0.5, env, T0, []) == pytest.approx(fd_sub / (fd_sub + sed))


def test_snail_and_grazer_use_pconstant_001():
    env = _Env(dep=0.3, volume=2.0e6, area=1.0e5)
    fd_sub = 10.0
    sed = 0.3 * 1000.0 * 0.01
    for guild in ("Snail", "Grazer"):
        assert food_dilution(_Params(guild, 0.0), 0.5, env, T0, []) == pytest.approx(fd_sub / (fd_sub + sed))


def test_no_sediment_returns_one():
    assert food_dilution(_Params("Susp Feeder", 0.0), 1.0, _Env(inorg=0.0), T0, []) == 1.0
    assert food_dilution(_Params("Sed Feeder", 0.0), 1.0, _Env(dep=0.0), T0, []) == 1.0


def test_other_guilds_and_spelling():
    """Guild matching is on Windows' exact Guild_Taxa strings."""
    env = _Env(inorg=4.0, dep=0.5)
    for guild in ("Pred Invert", "Forage Fish", "Game Fish", "susp feeder", "SuspFeeder", None):
        assert food_dilution(_Params(guild, 0.0), 1.0, env, T0, []) == 1.0


def _animal(name, value, rate, params):
    a = Animal(
        name=name, value=value, units="g/m3", biomass=value,
        max_growth=0.0, mortality_rate=0.0, feeding_prefs={},
        consumption_rate=rate, assimilation_eff=1.0,
    )
    a.params = params
    return a


def test_dilution_scales_numerator_not_sumprey():
    """IngestS = CMax * Pref * Food * FoodDilution / (SumPrey + FHalfSat) *
    State: the denominator keeps the undiluted food (animal.inc :1492-1504)."""
    params = _Params("Susp Feeder", 0.0, f_half_sat=1.0)
    predator = _animal("Pred", 1.0, 0.5, params)
    prey = _animal("Prey", 1.0, 0.0, _Params("Pred Invert", 1.0))
    web = FoodWeb(interactions=[
        FoodWebInteraction(predator="Pred", prey="Prey", observations=1, params=[], diet_percent=1.0, habitat_code=None),
    ])
    env = _Env(inorg=3.0)
    rates = web.compute_rates(t=T0, dt_days=1.0, env=env, state_vars=[predator, prey])
    dilution = 1.0 / (1.0 + 3.0)
    assert -rates["Prey"] == pytest.approx(0.5 * 1.0 * dilution / (1.0 + 1.0) * 1.0)


def _environment():
    return Environment(volume=1.0e6, area=1.0e5, depth_mean=10.0, depth_max=20.0,
                       inflow_series={}, outflow_series={})


def test_inorg_sed_60day_trapezoid_and_daily_cache():
    """InorgSed60Day: trapezoidal mean back through the step history,
    stopping after the first point more than 60 days old; the current value
    with no history; computed once a day."""
    env = _environment()
    env.inorganic_solids_mode = "tss"
    env.tss_forcing_mode = "constant"
    env.tss_constant = 6.0
    now = datetime(2011, 3, 1)
    assert env.inorg_sed_60day(now, []) == 6.0            # no history
    env.inorg_sed_60day_cache = None
    d = day_number(now)
    env.record_inorg_sed(d - 70.0, 100.0)                 # beyond 60 days, included as the last point
    env.record_inorg_sed(d - 10.0, 2.0)
    expected = ((6.0 + 2.0) / 2.0 * 10.0 + (2.0 + 100.0) / 2.0 * 60.0) / 70.0
    assert env.inorg_sed_60day(now, []) == pytest.approx(expected)
    env.tss_constant = 50.0
    assert env.inorg_sed_60day(now + timedelta(hours=6), []) == pytest.approx(expected)   # same day: cached


def test_history_keeps_61_days():
    env = _environment()
    for day in range(100):
        env.record_inorg_sed(float(day), 1.0)
    assert env.inorg_sed_history[0][0] == 99.0
    assert env.inorg_sed_history[-1][0] == 38.0


def test_inorg_sed_dep_formula():
    """0.270 ln(SS60) - 0.072 kg/m2/d, floored at 0 (State.inc :697-705)."""
    env = _environment()
    env.inorganic_solids_mode = "tss"
    env.tss_forcing_mode = "constant"
    env.tss_constant = 5.0
    assert env.inorg_sed_dep(T0, []) == pytest.approx(0.270 * math.log(5.0) - 0.072)
    env.inorg_sed_60day_cache = None
    env.tss_constant = 1.0
    assert env.inorg_sed_dep(T0 + timedelta(days=1), []) == 0.0


