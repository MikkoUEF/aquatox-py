# tests/test_light_climate.py
"""Eq. (39)'s light climate as AQUATOX's source computes it (CLAUDE.md
5.47): photoperiod with 248 in radians (tests/test_light.py), DepthBottom
(TPlant.DepthBottom) and adaptive light saturation (TPlant.LightSat,
eq. 49-51)."""
import math
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from aquatox import algae
from aquatox import photosynthesis as ps
from aquatox.core import Simulation
from aquatox.regression import read_reference_aquatox_txt

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = str(ROOT / "LakePyhajarviFinland.txt")
REFERENCE = ROOT / "tests" / "references" / "LakePyhajarviFinland.txt"
CYCLOTELLA = "Diatoms1: [Cyclotella nana]"


def _env(**kw):
    base = dict(
        depth_max=25.0, depth_mean=5.4, use_bathymetry=True, is_stratified=False,
        max_zmix=12.56, pct_riffle=0.0, pct_pool=0.0,
    )
    base.update(kw)
    env = SimpleNamespace(**base)
    env.get_depth = lambda: env.depth_mean
    return env


def _plant(plant_type="Phytoplankton", surface_floating=False):
    return SimpleNamespace(params=SimpleNamespace(plant_type=plant_type, surface_floating=surface_floating))


def test_mixed_lake_with_bathymetry_uses_zmax():
    assert algae.depth_bottom(_plant(), _env(), 10.0, 1.0, 1.0, 0.3) == 25.0


def test_stratified_uses_the_mixing_depth():
    assert algae.depth_bottom(_plant(), _env(is_stratified=True), 18.0, 1.0, 1.0, 0.3) == 12.56


def test_without_bathymetry_uses_the_mean_depth():
    assert algae.depth_bottom(_plant(), _env(use_bathymetry=False), 10.0, 1.0, 1.0, 0.3) == 5.4


def test_phytoplankton_sit_in_the_top_two_metres_under_ice():
    assert algae.depth_bottom(_plant(), _env(), 1.0, 1.0, 0.0, 0.3) == 2.0


@pytest.mark.parametrize("nutr_limit,wind,expected", [(0.5, 1.0, 0.1), (0.5, 5.0, 3.0), (0.1, 1.0, 25.0), (0.1, 5.0, 25.0)])
def test_surface_floaters(nutr_limit, wind, expected):
    """Only a healthy floater (NutrLimit > 0.25) rises (CLAUDE.md 5.81)."""
    plant = _plant(surface_floating=True)
    assert algae.depth_bottom(plant, _env(), 10.0, nutr_limit, wind, 0.3) == expected


def test_periphyton_limited_to_the_euphotic_depth():
    assert algae.depth_bottom(_plant("Periphyton"), _env(), 10.0, 1.0, 1.0, 1.0) == pytest.approx(4.605)


def test_z_opt_is_shallow_when_saturation_exceeds_the_brightest_day():
    assert ps.z_opt(100.0, 50.0, 0.3) == 0.1
    assert ps.z_opt(22.5, 72.0, 0.2) == pytest.approx(math.log(72.0 / 22.5) / 0.2)


def _adaptive_plant(z_opt=5.0):
    params = SimpleNamespace(light_sat=22.5, use_adaptive_light=True, min_light_sat=22.5, max_light_sat=300.0)
    return SimpleNamespace(params=params, z_opt=z_opt)


def test_adaptive_light_weights_the_last_three_days():
    t = datetime(1992, 7, 10)
    d = t.toordinal()
    env = SimpleNamespace(daily_light_history={d - 1: 400.0, d - 2: 300.0, d - 3: 200.0})
    factor = math.exp(-0.2 * 5.0)
    expected = 0.5 * factor * (0.7 * 400.0 + 0.2 * 300.0 + 0.1 * 200.0)
    assert algae.light_saturation(_adaptive_plant(), t, env, 999.0, 0.2) == pytest.approx(expected)


def test_adaptive_light_fills_missing_history_from_today():
    t = datetime(1992, 7, 10)
    env = SimpleNamespace(daily_light_history={})
    expected = 0.5 * 400.0 * math.exp(-0.2 * 5.0)
    assert algae.light_saturation(_adaptive_plant(), t, env, 400.0, 0.2) == pytest.approx(expected)


def test_adaptive_light_is_clamped_to_min_light_sat():
    t = datetime(1992, 1, 10)
    env = SimpleNamespace(daily_light_history={})
    assert algae.light_saturation(_adaptive_plant(), t, env, 3.0, 0.2) == 22.5


def test_non_adaptive_plant_uses_entered_light_sat():
    plant = _adaptive_plant()
    plant.params.use_adaptive_light = False
    assert algae.light_saturation(plant, datetime(1992, 7, 10), SimpleNamespace(), 400.0, 0.2) == 22.5


@pytest.mark.needs_file("tests/references/LakePyhajarviFinland.txt")
def test_cyclotella_winter_light_limitation_matches_windows():
    """Before 5.46/5.47 our Lt_LIM was ~2.3x Windows' in January-March
    1992 (5.44); now within 10 %."""
    sim = Simulation.from_parsed(*Simulation.parse_scenario(FINNISH_STUDY))
    sim.algal_diagnostics_target = CYCLOTELLA
    sim.run(time_start=datetime(1992, 1, 1), time_end=datetime(1992, 3, 20), dt_days=1.0)
    ours = dict(sim.algal_diagnostics)
    ref = read_reference_aquatox_txt(REFERENCE).series["Cyclotella nana Lt_LIM"]
    windows = {k.date(): v for k, v in ref.items()}
    for day in (datetime(1992, 1, 15), datetime(1992, 2, 15), datetime(1992, 3, 15)):
        assert ours[day]["Lt_LIM"] == pytest.approx(windows[day.date()], rel=0.10), day
