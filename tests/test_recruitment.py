# tests/test_recruitment.py
"""Recruitment and movement, manual 4.3 continued (packet D6)."""
from pathlib import Path

import pytest

from aquatox import recruitment as rc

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
# Gamete loss and recruitment, eq. (126)-(129)
# ---------------------------------------------------------------------------

def test_spawning_window_matches_eq_126():
    # TOpt=20: window is (12, 19)
    assert rc.spawning_window(15.0, t_opt=20.0) is True
    assert rc.spawning_window(11.0, t_opt=20.0) is False   # below 0.6*TOpt
    assert rc.spawning_window(19.5, t_opt=20.0) is False   # at/above TOpt-1.0


def test_gamete_loss_is_zero_outside_the_spawning_window():
    value = rc.gamete_loss(
        temperature=5.0, t_opt=20.0, g_mort=0.1, frac_adults=0.5,
        pct_gamete=0.09, biomass=10.0,
    )
    assert value == 0.0


def test_gamete_loss_matches_the_defining_algebra_inside_the_window():
    value = rc.gamete_loss(
        temperature=15.0, t_opt=20.0, g_mort=0.1, frac_adults=0.5,
        pct_gamete=0.09, biomass=10.0,
    )
    assert value == pytest.approx(0.1 * 0.5 * 0.09 * 1.0 * 10.0)


def test_fraction_adults_is_maximal_at_carrying_capacity():
    at_capacity = rc.fraction_adults(biomass=10.0, k_cap=10.0, z_mean=1.0)
    below_capacity = rc.fraction_adults(biomass=1.0, k_cap=10.0, z_mean=1.0)
    assert at_capacity == pytest.approx(1.0)
    assert 0.0 <= below_capacity < at_capacity


def test_recruit_matches_the_defining_algebra():
    value = rc.recruit(g_mort=0.1, frac_adults=0.5, pct_gamete=0.09, biomass=10.0)
    assert value == pytest.approx((1.0 - 0.1) * 0.5 * 0.09 * 10.0)


# ---------------------------------------------------------------------------
# Washout and drift, eq. (130)-(132)
# ---------------------------------------------------------------------------

def test_zoobenthos_drift_is_dislodge_times_biomass():
    assert rc.zoobenthos_drift(dislodge=0.02, biomass=5.0) == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Entrainment, eq. (133)
# ---------------------------------------------------------------------------

def test_entrainment_saturates_near_velmax():
    below = rc.entrainment(biomass=1.0, max_rate=1.0, velocity_cm_s=100.0, vel_max=400.0)
    at_velmax = rc.entrainment(biomass=1.0, max_rate=1.0, velocity_cm_s=400.0, vel_max=400.0)
    assert below < at_velmax
    assert at_velmax == pytest.approx(1.0)  # e^0 = 1 exactly at VelMax


# ---------------------------------------------------------------------------
# Vertical migration, eq. (134)
# ---------------------------------------------------------------------------

def test_vertical_migration_matches_the_defining_algebra():
    value = rc.vertical_migration(hyp_volume=1000.0, biomass_pred_hypo=2.0, epi_volume=500.0)
    assert value == pytest.approx(1000.0 * 2.0 / 500.0)


def test_vertical_migration_is_zero_with_no_epilimnion_volume():
    assert rc.vertical_migration(1000.0, 2.0, epi_volume=0.0) == 0.0


# ---------------------------------------------------------------------------
# Segment and anadromous migration, eq. (135)-(136), (135b)-(135c)
# ---------------------------------------------------------------------------

def test_migration_to_segment_is_normalised_by_destination_volume():
    value = rc.migration_to_segment(conc_source=2.0, volume_source=100.0, frac_moving=0.1, volume_destination=50.0)
    assert value == pytest.approx(2.0 * 100.0 * 0.1 / 50.0)


def test_anadromous_return_biomass_scales_by_weight_and_survival():
    value = rc.anadromous_return_biomass(
        biomass_departing_juvenile=10.0, mortality_frac=0.2, mean_weight_adult=300.0, mean_weight_juvenile=30.0,
    )
    assert value == pytest.approx(10.0 * 0.8 * 300.0 / 30.0)


def test_anadromous_return_concentration_depurates_over_time_offsite():
    fresh = rc.anadromous_return_concentration(1.0, depuration=0.01, days_offsite=0.0, mean_weight_juvenile=30.0, mean_weight_adult=300.0)
    depurated = rc.anadromous_return_concentration(1.0, depuration=0.01, days_offsite=365.0, mean_weight_juvenile=30.0, mean_weight_adult=300.0)
    assert depurated < fresh


# ---------------------------------------------------------------------------
# Real-data checks behind "not wired" (CLAUDE.md 5.25)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stem", SCENARIOS)
def test_no_bundled_scenario_names_a_promotion_or_recruit_field(stem):
    """The evidence behind leaving GameteLoss/Recruit unwired: no raw
    export names any field starting "Promot" or "Recruit" -- the linkage
    eq. (129) needs between an adult and juvenile size class of the same
    species is not present in the data to read, not merely unparsed."""
    text = (ROOT / stem).read_text(encoding="utf-8", errors="ignore")
    assert "Promot" not in text
    assert "Recruit" not in text
