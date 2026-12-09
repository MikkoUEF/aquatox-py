# tests/test_morphometry.py
"""Bathymetric approximations and habitat disaggregation, manual 3.1."""
from pathlib import Path

import pytest

from aquatox.io_utils import ScenarioIO
from aquatox.morphometry import (
    area_fraction,
    habitat_limit,
    littoral_fraction,
    littoral_fraction_with_enclosure,
    shape_parameter,
    volume_fraction,
)

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = [
    "LakePyhajarviFinland.txt",
    "Lake George NY.txt",
    "Lake Jesup FL.txt",
    "Lake Ontario PCBs.txt",
    "Onondaga Lake NY Sed Diagenesis.txt",
    "Skensved Denmark TCE.txt",
]


# ---- eq. 9: shape parameter -----------------------------------------------

def test_shape_parameter_is_bounded():
    assert shape_parameter(z_mean=100.0, z_max=10.0) == 1.0   # would be 57 unclamped
    assert shape_parameter(z_mean=0.0, z_max=10.0) == -1.0
    assert shape_parameter(z_mean=5.0, z_max=10.0) == 0.0      # 6*0.5-3 = 0


@pytest.mark.parametrize("name", SCENARIOS)
def test_shape_parameter_matches_the_files_own_p_shape(name):
    """The file already carries eq. (9)'s result as P_Shape; this equation
    must reproduce it, in every bundled scenario, not just a chosen one."""
    text = (ROOT / name).read_text(encoding="utf-8", errors="ignore")
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / name))
    assert env.shape_parameter is not None
    computed = shape_parameter(env.depth_mean, env.depth_max)
    assert computed == pytest.approx(env.shape_parameter, abs=1e-9)


# ---- eq. 10-11: area and volume fraction ----------------------------------

@pytest.mark.parametrize("p", [-1.0, -0.5, 0.0, 0.5, 1.0])
def test_area_and_volume_fraction_span_zero_to_one(p):
    z_max = 20.0
    assert area_fraction(0.0, z_max, p) == pytest.approx(0.0)
    assert area_fraction(z_max, z_max, p) == pytest.approx(1.0)
    assert volume_fraction(0.0, z_max, p) == pytest.approx(0.0)
    assert volume_fraction(z_max, z_max, p) == pytest.approx(1.0)


@pytest.mark.parametrize("p", [-1.0, -0.5, 0.0, 0.5, 1.0])
def test_area_and_volume_fraction_are_monotonic_in_depth(p):
    z_max = 20.0
    depths = [z_max * i / 10 for i in range(11)]
    areas = [area_fraction(z, z_max, p) for z in depths]
    volumes = [volume_fraction(z, z_max, p) for z in depths]
    assert areas == sorted(areas)
    assert volumes == sorted(volumes)


def test_area_fraction_is_flat_only_at_p_zero():
    """At P=0, AreaFrac reduces to the plain linear Z/ZMax (eq. 10)."""
    assert area_fraction(5.0, 20.0, 0.0) == pytest.approx(0.25)


# ---- eq. 12-13: littoral (euphotic) fraction ------------------------------

def test_littoral_fraction_matches_area_fraction():
    """FracLit (eq. 12) is AreaFrac evaluated at the euphotic depth."""
    assert littoral_fraction(3.0, 20.0, -0.5) == area_fraction(3.0, 20.0, -0.5)


def test_enclosure_wall_area_enlarges_the_littoral_fraction():
    frac_lit = 0.4
    assert littoral_fraction_with_enclosure(frac_lit, area=1000.0, encl_wall_area=0.0) == frac_lit
    enlarged = littoral_fraction_with_enclosure(frac_lit, area=1000.0, encl_wall_area=100.0)
    assert enlarged == pytest.approx(0.4 * 1100.0 / 1000.0)


# ---- Environment wiring ----------------------------------------------------

def test_environment_bathymetry_fields_are_parsed():
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "LakePyhajarviFinland.txt"))
    assert env.use_bathymetry is True
    assert env.shape_parameter == pytest.approx(-1.0)
    assert env.encl_wall_area == pytest.approx(0.0)
    # the optional Finnish study is a lake: no riffle/pool habitat, so it is all "run".
    assert (env.pct_riffle, env.pct_run, env.pct_pool) == (0.0, 100.0, 0.0)


def test_environment_area_and_volume_fraction_use_the_files_shape():
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "LakePyhajarviFinland.txt"))
    assert env.area_fraction(env.depth_max) == pytest.approx(1.0)
    assert env.volume_fraction(0.0) == pytest.approx(0.0)
    assert env.littoral_fraction(env.depth_max) == pytest.approx(1.0)


def test_get_depth_uses_bathymetry_bypass_only_when_disabled():
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "LakePyhajarviFinland.txt"))
    # All six bundled scenarios use bathymetry, so the static mean depth
    # stands in -- inverting eq. (11) for a true dynamic depth has no
    # caller yet (see Environment.get_depth's docstring).
    assert env.use_bathymetry is True
    assert env.get_depth() == pytest.approx(env.depth_mean)

    env.use_bathymetry = False
    env.volume = env.area * 2.0
    assert env.get_depth() == pytest.approx(2.0)


# ---- eq. 14: habitat disaggregation ---------------------------------------

def test_skensved_habitat_percentages_are_read():
    """Skensved is the only bundled stream and the only scenario with real
    riffle/pool percentages -- the four lakes and Onondaga write 0/0."""
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "Skensved Denmark TCE.txt"))
    assert (env.pct_riffle, env.pct_pool) == (50.0, 5.0)
    assert env.pct_run == pytest.approx(45.0)


def test_habitat_limit_sums_only_preferred_habitats():
    percent_habitat = {"riffle": 50.0, "run": 45.0, "pool": 5.0}
    # An organism with no preference for pool is limited to riffle + run.
    limited = habitat_limit({"riffle": 1.0, "run": 1.0, "pool": 0.0}, percent_habitat)
    assert limited == pytest.approx(0.95)
    # A generalist with a preference for every habitat sees the whole site.
    generalist = habitat_limit({"riffle": 1.0, "run": 1.0, "pool": 1.0}, percent_habitat)
    assert generalist == pytest.approx(1.0)
    # No preference anywhere means no available habitat.
    assert habitat_limit({"riffle": 0.0, "run": 0.0, "pool": 0.0}, percent_habitat) == 0.0


def test_area_fraction_is_bounded_as_in_windows():
    """TAQTSite.AreaFrac: 1 below the maximum depth, within [0, 1]
    elsewhere; unbounded, a euphotic depth beyond ZMax gave Skensved's
    macrophytes a negative littoral fraction (CLAUDE.md 5.81)."""
    assert area_fraction(5.0, 1.55, 0.27) == 1.0
    assert 0.0 <= area_fraction(1.5, 1.55, -0.9) <= 1.0
    assert area_fraction(1.0, 1.55, 0.27) == pytest.approx((1 - 0.27) / 1.55 + 0.27 / 1.55 ** 2)
