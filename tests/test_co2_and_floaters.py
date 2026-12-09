"""CO2 dynamics (TCO2Obj.Derivative) and a surface floater's self-shading
in LtLimit's denominator (TStates.Extinct with IsSurfaceFloater);
CLAUDE.md 5.74-5.75."""
from datetime import datetime
from pathlib import Path

import pytest

from aquatox import oxygen as _oxygen
from aquatox import photosynthesis as _ps
from aquatox.core import Simulation

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = ROOT / "LakePyhajarviFinland.txt"
T0 = datetime(1992, 7, 1)


def test_co2_saturation_at_20_degrees():
    """CO2Sat = 44000 x 10^(2385.73/T - 14.0184 + 0.0152642 T) x 0.00035."""
    t = 293.15
    expected = 44000.0 * 10.0 ** (2385.73 / t - 14.0184 + 0.0152642 * t) * 0.00035
    assert _oxygen.co2_saturation(20.0) == pytest.approx(expected)


def test_co2_rate_is_no_longer_a_placeholder():
    sim = Simulation.load_scenario(str(FINNISH_STUDY))
    sim.env.volume_sv = sim._find_water_volume()
    co2 = next(sv for sv in sim.state_vars if sv.name == "Carbon dioxide")
    co2.value = 5.0   # far above saturation: gas leaves
    assert co2.rate(T0, 1.0, sim.env, sim.state_vars) < 0.0


def test_the_denominator_extinction_only_changes_the_denominator():
    base = _ps.light_limitation_daily(300.0, 0.6, 100.0, 1.0, depth_top=0.0, depth_bottom=5.0)
    shaded = _ps.light_limitation_daily(300.0, 0.6, 100.0, 1.0, depth_top=0.0, depth_bottom=5.0,
                                        extinct_denominator=4.0)
    assert shaded == pytest.approx(base / 4.0)


def test_a_surface_floater_shades_itself_as_if_held_in_its_depth_bottom():
    from aquatox.algae import depth_bottom, floater_extinction, nutrient_limits, water_column_extinction
    from aquatox.state import _find_driver_value

    sim = Simulation.load_scenario(str(FINNISH_STUDY))
    blue = next(sv for sv in sim.state_vars if getattr(getattr(sv, "params", None), "surface_floating", False))
    blue.value = 1.0
    env, svs = sim.env, sim.state_vars
    temp = _find_driver_value(svs, "temperature")
    wind = _find_driver_value(svs, "wind")
    plain = water_column_extinction(blue, T0, env, svs)
    shaded = floater_extinction(blue, T0, env, svs, temp, wind)
    db = depth_bottom(blue, env, temp, nutrient_limits(blue, svs)[3], wind, 0.0)
    extra = blue.params.ecoeff_phyto * blue.value * (env.mean_thickness() / db - 1.0)
    assert shaded - plain == pytest.approx(extra)


def test_only_a_healthy_floater_rises_toward_the_surface():
    """TPlant.DepthBottom: Windows' "else" binds to the wind test, so a
    nutrient-limited floater (NutrLimit <= 0.25) keeps the full depth even
    in wind; a healthy one sits in 0.1 m in calm water and within a 3 m
    Langmuir cell in wind (plant.inc :965-969; CLAUDE.md 5.81)."""
    from aquatox.algae import depth_bottom

    sim = Simulation.load_scenario(str(FINNISH_STUDY))
    blue = next(sv for sv in sim.state_vars if getattr(getattr(sv, "params", None), "surface_floating", False))
    env = sim.env
    env.volume_sv = sim._find_water_volume()
    full = depth_bottom(blue, env, 15.0, 0.2, 5.0, 0.5)
    assert full > 3.0
    assert depth_bottom(blue, env, 15.0, 0.5, 5.0, 0.5) == 3.0
    assert depth_bottom(blue, env, 15.0, 0.5, 1.0, 0.5) == 0.1
