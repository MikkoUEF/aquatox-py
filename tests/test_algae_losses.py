# tests/test_algae_losses.py
"""Algal losses, manual 4.1 continued (packet D2)."""
import math
from pathlib import Path

import pytest

from aquatox import algae_losses as al
from aquatox.hydraulics import washout_rate

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = [
    "LakePyhajarviFinland.txt",
    "Lake George NY.txt",
    "Lake Jesup FL.txt",
    "Lake Ontario PCBs.txt",
    "Onondaga Lake NY Sed Diagenesis.txt",
    "Skensved Denmark TCE.txt",
]


# ---------------------------------------------------------------------------
# Respiration and photorespiration, eq. (64)-(66)
# ---------------------------------------------------------------------------

def test_dark_respiration_equals_resp20_at_20_degrees():
    assert al.dark_respiration(resp20=0.05, temperature=20.0, biomass=10.0) == pytest.approx(0.5)


def test_dark_respiration_rises_exponentially_with_temperature():
    """Figure 61: roughly an order of magnitude increase from 0 to 40 C."""
    low = al.dark_respiration(0.08, 0.0, 1.0)
    high = al.dark_respiration(0.08, 40.0, 1.0)
    assert high / low == pytest.approx(1.045 ** 40, rel=1e-9)
    assert high > 5 * low


def test_light_stress_is_zero_at_full_light_limitation():
    assert al.light_stress(1.0) == pytest.approx(0.0)
    assert al.light_stress(0.0) == pytest.approx(1.0)


def test_photorespiration_scales_with_photosynthesis_and_light_stress():
    value = al.photorespiration(kresp=0.15, lt_limit=0.4, photosynthesis=2.0)
    assert value == pytest.approx(0.15 * 0.6 * 2.0)


# ---------------------------------------------------------------------------
# Mortality, eq. (67)-(69)
# ---------------------------------------------------------------------------

def test_excess_temperature_mortality_is_50_percent_at_tmax():
    """Manual text: "mortality is 50% per day at the TMax" (Figure 61 -- the
    text's own cross-reference, describing Figure 63's curve)."""
    assert al.excess_temperature_mortality(temperature=35.0, t_max=35.0) == pytest.approx(0.5)


def test_excess_temperature_mortality_is_one_above_tmax():
    """TPlant.Mortality's "6-12-2006 Fixed Logic" (CLAUDE.md 5.89)."""
    assert al.excess_temperature_mortality(temperature=36.0, t_max=35.0) == 1.0


def test_excess_temperature_mortality_is_negligible_below_tmax():
    assert al.excess_temperature_mortality(temperature=25.0, t_max=35.0) < 0.01


def test_stress_mortality_increases_as_nutrients_and_light_worsen():
    good_conditions = al.stress_mortality(emort=0.1, nutr_limit=0.9, lt_limit=0.9)
    bad_conditions = al.stress_mortality(emort=0.1, nutr_limit=0.1, lt_limit=0.1)
    assert 0.0 <= good_conditions < bad_conditions
    assert al.stress_mortality(emort=0.1, nutr_limit=1.0, lt_limit=1.0) == pytest.approx(0.0)


def test_algal_mortality_sums_intrinsic_temperature_and_stress_terms():
    value = al.algal_mortality(kmort=0.002, excess_t=0.01, stress=0.05, biomass=5.0, poisoned=0.3)
    assert value == pytest.approx((0.002 + 0.01 + 0.05) * 5.0 + 0.3)


# ---------------------------------------------------------------------------
# Sinking, eq. (70)-(71)
# ---------------------------------------------------------------------------

def test_sinking_turbulence_impedes_only_above_average_discharge():
    """The manual is explicit: impedance applies "only when discharge
    exceeds mean discharge" -- below-average discharge must not enhance
    sinking by letting the ratio exceed 1."""
    assert al.sinking_turbulence_factor(mean_discharge=100.0, discharge=200.0) == pytest.approx(0.5)
    assert al.sinking_turbulence_factor(mean_discharge=100.0, discharge=50.0) == pytest.approx(1.0)
    assert al.sinking_turbulence_factor(mean_discharge=100.0, discharge=100.0) == pytest.approx(1.0)


def test_sinking_has_no_decel_when_mean_discharge_is_zero():
    """plant.inc:411-412: MeanDischarge < Tiny -> no Decel at all. It used
    to return 0/Q = 0, so the hypolimnion's algae never sank (CLAUDE.md 5.97)."""
    assert al.sinking_turbulence_factor(mean_discharge=0.0, discharge=3.2e6) == 1.0
    assert al.sinking_turbulence_factor(mean_discharge=1e-20, discharge=3.2e6) == 1.0
    assert al.sinking(ksed=0.31, depth=4.4, mean_discharge=0.0, discharge=3.2e6,
                      sed_accel=1.0, biomass=1.0) == pytest.approx(0.31 / 4.4)


def test_sinking_combines_rate_turbulence_and_acceleration():
    value = al.sinking(
        ksed=0.16, depth=2.0, mean_discharge=100.0, discharge=200.0,
        sed_accel=1.0, biomass=4.0,
    )
    assert value == pytest.approx((0.16 / 2.0) * 0.5 * 1.0 * 1.0 * 4.0)


def test_sinking_acceleration_rises_as_conditions_worsen():
    """Figure 65: sinking increases sharply as nutrients (here folded into
    nutr_limit) become scarce."""
    good = al.sinking_acceleration(esed=0.693, lt_limit=1.0, nutr_limit=1.0, t_corr=1.0)
    bad = al.sinking_acceleration(esed=0.693, lt_limit=0.1, nutr_limit=0.1, t_corr=0.5)
    assert good == pytest.approx(1.0)
    assert bad > good


# ---------------------------------------------------------------------------
# Washout, eq. (72) -- reuses B2's washout_rate
# ---------------------------------------------------------------------------

def test_phytoplankton_washout_is_hydraulics_washout_rate():
    """Eq. (72) is exactly eq. (17)'s general construct -- CLAUDE.md 5.21."""
    assert washout_rate(state_value=3.0, discharge=600.0, volume=1200.0) == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# Periphyton sloughing, eq. (73)-(78)
# ---------------------------------------------------------------------------

def test_biovolume_uses_the_right_coefficient_per_growth_form():
    diatom = al.biovolume(biomass=10.0, z_mean=2.0, filamentous=False)
    filamentous = al.biovolume(biomass=10.0, z_mean=2.0, filamentous=True)
    assert diatom == pytest.approx(10.0 / 2.08e-9 * 2.0)
    assert filamentous == pytest.approx(10.0 / 8.57e-9 * 2.0)
    assert filamentous < diatom  # larger coefficient -> smaller biovolume for the same biomass


def test_drag_force_increases_with_velocity_squared():
    slow = al.drag_force(velocity_m_s=0.1, biovol_value=1e6)
    fast = al.drag_force(velocity_m_s=0.2, biovol_value=1e6)
    assert fast == pytest.approx(slow * 4.0)


def test_suboptimal_senescence_is_capped_at_one():
    assert al.suboptimal_senescence(nutr_limit=1.0, lt_limit=1.0, t_corr=1.0) == pytest.approx(1.0)
    assert al.suboptimal_senescence(nutr_limit=0.01, lt_limit=0.01, t_corr=0.01) < 0.01


def test_sloughing_adaptation_scales_with_velocity_squared_over_reference():
    assert al.sloughing_adaptation(velocity_m_s=math.sqrt(0.006634)) == pytest.approx(1.0)


def test_slough_is_all_or_nothing_not_a_continuous_rate():
    """Eq. (76): a fixed fraction lost only once drag exceeds the critical
    force, not a smooth function of the excess."""
    below_threshold = al.slough(
        drag_force_value=1.0, suboptimal=1.0, f_crit=5.0, adaptation=1.0,
        biomass=10.0, frac_sloughed=0.5,
    )
    above_threshold = al.slough(
        drag_force_value=10.0, suboptimal=1.0, f_crit=5.0, adaptation=1.0,
        biomass=10.0, frac_sloughed=0.5,
    )
    assert below_threshold == 0.0
    assert above_threshold == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Chlorophyll a, eq. (79)-(80), and the moss variant
# ---------------------------------------------------------------------------

def test_chlorophyll_a_uses_default_ratios_for_cyanobacteria_and_others():
    cyano_only = al.chlorophyll_a([(1.0, 45.0)])
    other_only = al.chlorophyll_a([(1.0, 28.0)])
    assert cyano_only == pytest.approx(1.0 * 0.526 / 45.0 * 1000.0)
    assert other_only == pytest.approx(1.0 * 0.526 / 28.0 * 1000.0)
    # the same biomass yields less apparent chlorophyll for cyanobacteria's
    # higher carbon:chlorophyll ratio
    assert cyano_only < other_only


def test_periphyton_and_moss_chlorophyll_use_different_factors():
    assert al.periphyton_chlorophyll(afdw=2.0) == pytest.approx(10.0)
    assert al.moss_chlorophyll(afdw=2.0) == pytest.approx(17.82)


# ---------------------------------------------------------------------------
# Residence time / upstream loading, eq. (81)-(83) -- not used by any
# bundled scenario, verified against real data and against the algebra
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stem", SCENARIOS)
def test_no_bundled_scenario_enables_enhanced_phytoplankton_retention(stem):
    """TotalLength: 0 in every bundled scenario is the manual's own stated
    condition for eq. (81)-(83) not applying (CLAUDE.md 5.21) -- not
    guessed, read directly from the file."""
    text = (ROOT / stem).read_text(encoding="utf-8", errors="ignore")
    assert '"TotalLength":  0.00000000000000E+0000' in text


def test_total_river_length_from_watershed_area():
    assert al.total_river_length(watershed_km2=0.0) == pytest.approx(0.0)
    assert al.total_river_length(watershed_km2=100.0) > 0.0


def test_upstream_loading_reduces_to_zero_when_reach_is_the_whole_river():
    """When SiteLength == TotLength, all washout is credited to the
    modelled reach itself, so nothing extra comes from "upstream"."""
    assert al.upstream_loading(washout_biota=5.0, tot_length=10.0, site_length=10.0) == pytest.approx(0.0)


def test_plankton_residence_time_matches_the_defining_algebra():
    value = al.plankton_residence_time(volume=1000.0, discharge=100.0, tot_length=20.0, site_length=5.0)
    assert value == pytest.approx((1000.0 / 100.0) * (20.0 / 5.0))


# ---------------------------------------------------------------------------
# Periphyton-phytoplankton link, eq. (84) -- not used by any bundled
# scenario, verified against Skensved's own data and the algebra
# ---------------------------------------------------------------------------

def test_skensved_does_not_link_periphyton_to_phytoplankton():
    """The only bundled scenario with both plant types has
    LinkPeriPhyto: FALSE (CLAUDE.md 5.21) -- not guessed."""
    text = (ROOT / "Skensved Denmark TCE.txt").read_text(encoding="utf-8", errors="ignore")
    assert '"LinkPeriPhyto": FALSE' in text


def test_sedimentation_to_linked_periphyton_is_weighted_by_mass_share():
    value = al.sedimentation_to_linked_periphyton(
        sink_phyto=10.0, mass_periphyton_a=3.0, mass_all_linked_peri=12.0,
    )
    assert value == pytest.approx(2.5)
    assert al.sedimentation_to_linked_periphyton(10.0, 3.0, 0.0) == pytest.approx(0.0)
