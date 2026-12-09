# tests/test_macrophytes.py
"""Macrophytes, manual 4.2 (packet D3)."""
from pathlib import Path

import pytest

from aquatox import macrophytes as mp

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Mortality, eq. (88)
# ---------------------------------------------------------------------------

def test_macrophyte_mortality_is_the_inverse_of_tcorr():
    """Unlike algae's high-temperature-only ExcessT (eq. 68), macrophyte
    mortality rises for *both* low and high temperature -- i.e. as TCorr
    falls from 1.0 toward 0.0 in either direction, winter die-back."""
    at_optimum = mp.macrophyte_mortality(kmort=0.001, emort=0.05, t_corr=1.0, biomass=10.0)
    far_from_optimum = mp.macrophyte_mortality(kmort=0.001, emort=0.05, t_corr=0.1, biomass=10.0)
    assert far_from_optimum > at_optimum


def test_macrophyte_mortality_sums_intrinsic_and_toxicant_terms():
    value = mp.macrophyte_mortality(kmort=0.002, emort=0.05, t_corr=1.0, biomass=5.0, poisoned=0.3)
    assert value == pytest.approx(0.002 * 5.0 + 0.3)


# ---------------------------------------------------------------------------
# Free-floating washout, eq. (87)
# ---------------------------------------------------------------------------

def test_free_float_washout_is_negligible_well_below_carrying_capacity():
    value = mp.free_float_washout(state=0.01, k_cap=100.0, z_mean=2.0, discharge=1000.0, volume=10000.0)
    assert value < 1e-5


def test_free_float_washout_approaches_the_plain_rate_near_capacity():
    """As state approaches the capacity (KCap/ZMean), Washout_freefloat
    approaches the plain Discharge/Volume*State rate (the eq. 72
    phytoplankton-style constant rate) -- eq. (87) reduces to it exactly at
    capacity."""
    k_cap, z_mean = 100.0, 2.0
    capacity = k_cap / z_mean
    discharge, volume = 1000.0, 10000.0
    at_capacity = mp.free_float_washout(capacity, k_cap, z_mean, discharge, volume)
    plain_rate = (discharge / volume) * capacity
    assert at_capacity == pytest.approx(plain_rate)


def test_free_float_washout_is_zero_with_no_capacity_or_volume():
    assert mp.free_float_washout(1.0, k_cap=0.0, z_mean=2.0, discharge=10.0, volume=100.0) == 0.0
    assert mp.free_float_washout(1.0, k_cap=10.0, z_mean=2.0, discharge=10.0, volume=0.0) == 0.0


# ---------------------------------------------------------------------------
# Breakage, eq. (89)
# ---------------------------------------------------------------------------

def test_breakage_is_zero_below_velmax():
    assert mp.breakage(velocity_cm_s=50.0, vel_max=300.0, biomass=10.0) == 0.0


def test_breakage_matches_figure_69_at_total_breakage_velocity():
    """Figure 69: VelMax=300 cm/s is where breakage reaches 1.0 g/m2.d for
    biomass=1 (Gradual=20, UnitTime=1 -- eq. 89's own stated constants:
    (320-300)/(20*1) = 1.0)."""
    value = mp.breakage(velocity_cm_s=320.0, vel_max=300.0, biomass=1.0)
    assert value == pytest.approx(1.0)


def test_breakage_scales_with_biomass():
    a = mp.breakage(velocity_cm_s=320.0, vel_max=300.0, biomass=2.0)
    b = mp.breakage(velocity_cm_s=320.0, vel_max=300.0, biomass=4.0)
    assert b == pytest.approx(2.0 * a)


# ---------------------------------------------------------------------------
# Real data: Skensved's Myriophyllum, the only macrophyte in any bundled
# scenario -- and it is "benthic" (checked, not assumed).
# ---------------------------------------------------------------------------

def test_skensved_myriophyllum_is_benthic_not_free_floating_or_bryophyte():
    from aquatox.io_utils import ScenarioIO

    text = (ROOT / "Skensved Denmark TCE.txt").read_text(encoding="utf-8", errors="ignore")
    plants = ScenarioIO.parse_plant_params(text)
    macrophytes = [p for p in plants if p.plant_type == "Macrophytes"]
    assert len(macrophytes) == 1
    assert macrophytes[0].macrophyte_type == "benthic"


@pytest.mark.parametrize("stem", [
    "LakePyhajarviFinland.txt", "Lake George NY.txt", "Lake Jesup FL.txt",
    "Lake Ontario PCBs.txt", "Onondaga Lake NY Sed Diagenesis.txt",
])
def test_no_other_bundled_scenario_has_a_macrophyte(stem):
    """Confirms the free-floating and bryophyte branches in
    aquatox.algae.macrophyte_net_rate are implemented from the manual's
    text only, unverified against any real data -- said plainly in
    CLAUDE.md 5.23, not silently assumed untested."""
    from aquatox.io_utils import ScenarioIO

    text = (ROOT / stem).read_text(encoding="utf-8", errors="ignore")
    plants = ScenarioIO.parse_plant_params(text)
    assert all(p.plant_type != "Macrophytes" for p in plants)
