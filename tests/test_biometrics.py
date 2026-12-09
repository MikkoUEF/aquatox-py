# tests/test_biometrics.py
"""Biological metrics, promotion and emergence, manual 4.3/4.6/4.7
(packet D7)."""
import math
from datetime import timedelta
from pathlib import Path

import pytest

from aquatox.core import Simulation
from aquatox.state import Animal
from aquatox import biometrics as bio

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
# Promotion and emergence, eq. (137)-(138)
# ---------------------------------------------------------------------------

def test_promotion_is_kpro_times_net_growth():
    value = bio.promotion_rate(consumption=10.0, defecation=2.0, respiration=1.0, excretion=0.5, gamete_loss=0.5)
    assert value == pytest.approx(0.5 * (10.0 - 2.0 - 1.0 - 0.5 - 0.5))


def test_insect_emergence_doubles_promotion_inside_the_cue_window():
    # TOpt=20: window is (16, 19)
    value = bio.insect_emergence(temperature=17.0, t_opt=20.0, promotion=0.4)
    assert value == pytest.approx(0.8)


def test_insect_emergence_is_zero_outside_the_window_or_without_growth():
    assert bio.insect_emergence(temperature=5.0, t_opt=20.0, promotion=0.4) == 0.0
    assert bio.insect_emergence(temperature=17.0, t_opt=20.0, promotion=-0.1) == 0.0
    assert bio.insect_emergence(temperature=17.0, t_opt=20.0, promotion=0.0) == 0.0


# ---------------------------------------------------------------------------
# Trophic level, eq. (140b)
# ---------------------------------------------------------------------------

def test_trophic_level_of_an_exclusive_herbivore_is_two():
    """Algae/detritus are trophic level 1.0; consuming 100% of a
    trophic-level-1.0 diet gives (1.0+1.0)*1.0 = 2.0."""
    value = bio.trophic_level([(1.0, 1.0)])
    assert value == pytest.approx(2.0)


def test_trophic_level_of_an_exclusive_predator_on_herbivores_is_three():
    value = bio.trophic_level([(2.0, 1.0)])
    assert value == pytest.approx(3.0)


def test_trophic_level_defaults_to_two_when_not_feeding():
    assert bio.trophic_level([]) == pytest.approx(2.0)


def test_trophic_level_blends_a_mixed_diet():
    value = bio.trophic_level([(1.0, 0.5), (2.0, 0.5)])
    assert value == pytest.approx(0.5 * 2.0 + 0.5 * 3.0)


# ---------------------------------------------------------------------------
# Trophic state indices
# ---------------------------------------------------------------------------

def test_tsi_formulas_match_the_defining_algebra():
    assert bio.tsi_secchi_depth(2.0) == pytest.approx(60.0 - 14.41 * math.log(2.0))
    assert bio.tsi_chlorophyll(10.0) == pytest.approx(9.81 * math.log(10.0) + 30.6)
    assert bio.tsi_total_phosphorus(0.05) == pytest.approx(14.42 * math.log(0.05) + 4.15)
    assert bio.tsi_total_nitrogen(1.0) == pytest.approx(54.45 + 14.43 * math.log(1.0))


# ---------------------------------------------------------------------------
# Biomass category sums
# ---------------------------------------------------------------------------

def test_biomass_by_category_sums_the_right_animal_types():
    totals = bio.biomass_by_category([
        ("Plankton Invert", 1.0),
        ("Plankton Invert", 2.0),
        ("Benthic Invert.", 3.0),
        ("Benthic Insect", 4.0),
        ("Fish", 5.0),
    ])
    assert totals["Pelagic Invt. Biomass"] == pytest.approx(3.0)
    assert totals["Benthic Invt. Biomass"] == pytest.approx(7.0)
    assert totals["Fish Biomass"] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Ecosystem bioenergetic metrics
# ---------------------------------------------------------------------------

def test_gpp_npp_and_community_respiration():
    gpp = bio.gross_primary_productivity([5.0, 3.0])
    assert gpp == pytest.approx(8.0)
    npp = bio.net_primary_productivity(gpp, plant_dark_respiration=[1.0, 0.5])
    assert npp == pytest.approx(6.5)
    resp = bio.community_respiration(plant_respiration=[1.0, 0.5], animal_respiration=[2.0])
    assert resp == pytest.approx(3.5)


def test_production_to_respiration_ratio_and_turnover_time():
    assert bio.production_to_respiration_ratio(gpp=10.0, community_resp=5.0) == pytest.approx(2.0)
    assert bio.turnover_time(gpp=2.0, biomass=20.0) == pytest.approx(10.0)
    assert bio.turnover_time(gpp=0.0, biomass=20.0) == math.inf
    assert bio.turnover_time(gpp=0.0, biomass=0.0) == 0.0


# ---------------------------------------------------------------------------
# Steinhaus similarity index, eq. (141)
# ---------------------------------------------------------------------------

def test_steinhaus_similarity_is_one_for_identical_runs():
    assert bio.steinhaus_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_steinhaus_similarity_is_zero_for_fully_disjoint_biomass():
    assert bio.steinhaus_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_steinhaus_similarity_is_between_zero_and_one_for_partial_overlap():
    value = bio.steinhaus_similarity([2.0, 1.0], [1.0, 2.0])
    assert 0.0 < value < 1.0


# ---------------------------------------------------------------------------
# Real-data check behind the %EPT/taxonomic-metric non-implementation
# (CLAUDE.md 5.25)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stem", SCENARIOS)
def test_no_bundled_scenario_populates_benthic_designation(stem):
    text = (ROOT / stem).read_text(encoding="utf-8", errors="ignore")
    assert '"BenthicDesignation": ""' in text
    assert '"BenthicDesignation": "' in text  # the field exists at all
    # and never with a nonempty value
    import re
    values = set(re.findall(r'"BenthicDesignation":\s*"([^"]*)"', text))
    assert values == {""}


# ---------------------------------------------------------------------------
# Real-scenario stability for the newly-wired insect emergence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stem", [
    "LakePyhajarviFinland.txt", "Lake George NY.txt", "Lake Jesup FL.txt",
    "Lake Ontario PCBs.txt", "Onondaga Lake NY Sed Diagenesis.txt",
])
def test_benthic_insect_biomass_stays_finite_and_non_negative(stem):
    sim = Simulation.load_scenario(str(ROOT / stem))
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=30))
    insects = [
        sv for sv in sim.state_vars
        if isinstance(sv, Animal) and sv.params is not None and sv.params.animal_type == "Benthic Insect"
    ]
    for a in insects:
        assert math.isfinite(a.value)
        assert a.value >= -1e-9
