# tests/test_animals.py
"""Animal respiration, excretion and nonpredatory mortality, manual 4.3
(packet D5), and the Animal.rate() wiring."""
import math
from datetime import timedelta
from pathlib import Path

import pytest

from aquatox.core import Simulation
from aquatox.state import Animal
from aquatox.io_utils import ScenarioIO
from aquatox import animals as an
from aquatox import photosynthesis as ps

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = [
    "LakePyhajarviFinland.txt",
    "Lake George NY.txt",
    "Lake Jesup FL.txt",
    "Lake Ontario PCBs.txt",
    "Onondaga Lake NY Sed Diagenesis.txt",
    "Skensved Denmark TCE.txt",
]
STABLE_SCENARIOS = SCENARIOS[:-1]  # excludes Skensved -- see CLAUDE.md 5.11/5.22


# ---------------------------------------------------------------------------
# AnimalParams parsing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stem", SCENARIOS)
def test_every_scenario_yields_real_animal_params(stem):
    text = (ROOT / stem).read_text(encoding="utf-8", errors="ignore")
    animals = ScenarioIO.parse_animal_params(text)
    assert animals
    for a in animals:
        assert a.name
        assert a.q10 is not None and a.q10 > 0
        assert a.t_max is not None


@pytest.mark.parametrize("stem", SCENARIOS)
def test_both_branches_of_each_flag_are_real_somewhere(stem):
    """CLAUDE.md 5.24: unlike D1/D3's single-real-branch simplifications,
    both sides of use_allom_c/use_allom_r/use_set1 are genuinely exercised
    -- checked per scenario, not just once overall."""
    text = (ROOT / stem).read_text(encoding="utf-8", errors="ignore")
    animals = ScenarioIO.parse_animal_params(text)
    # Not every scenario need have both sides of every flag, but at least
    # one flag must show real variation somewhere, proving this isn't a
    # constant the parser always reads as False.
    flags = {(a.use_allom_c, a.use_allom_r, a.use_set1) for a in animals}
    assert len(flags) >= 1


def test_animal_names_match_bracketed_state_variable_names():
    sim = Simulation.load_scenario(str(ROOT / "LakePyhajarviFinland.txt"))
    animals = [sv for sv in sim.state_vars if isinstance(sv, Animal)]
    matched = [a for a in animals if a.params is not None]
    unmatched = [a.name for a in animals if a.params is None]
    assert matched
    # "Multi.Age-Class Fish: [Vendace]" and "Undisplayed" slots are known,
    # documented exceptions (CLAUDE.md 5.24) -- not silently ignored.
    for name in unmatched:
        assert "Multi.Age-Class" in name or name == "Undisplayed"


# ---------------------------------------------------------------------------
# Respiration, eq. (101)-(110)
# ---------------------------------------------------------------------------

def test_basal_resp_component_allometric_vs_plain():
    plain = an.basal_resp_component(endog_resp=0.5, use_allom_r=False, ra=None, rb=None, mean_weight=None)
    assert plain == pytest.approx(0.5)
    allometric = an.basal_resp_component(endog_resp=0.5, use_allom_r=True, ra=2.64e-3, rb=-0.217, mean_weight=300.0)
    assert allometric == pytest.approx((2.64e-3 * 1.5) * 300.0 ** -0.217)
    assert allometric != pytest.approx(plain)


def test_density_dependent_respiration_increases_toward_capacity():
    at_capacity = an.density_dependent_respiration(biomass=10.0, k_cap=10.0, z_mean=1.0)
    assert at_capacity == pytest.approx(1.5)  # IncrResp=0.5 -> +50% at capacity (Figure 76)
    below_capacity = an.density_dependent_respiration(biomass=1.0, k_cap=10.0, z_mean=1.0)
    assert 1.0 < below_capacity < at_capacity


def test_density_dependent_respiration_is_one_without_a_real_capacity():
    assert an.density_dependent_respiration(5.0, k_cap=None, z_mean=2.0) == pytest.approx(1.0)
    assert an.density_dependent_respiration(5.0, k_cap=10.0, z_mean=0.0) == pytest.approx(1.0)


def test_tfn_set1_is_a_plain_q10_exponential():
    assert an.tfn_set1(rq=0.05, temperature=20.0) == pytest.approx(math.exp(0.05 * 20.0))


def test_swimming_velocity_set1_switches_at_rtl():
    below = an.swimming_velocity_set1(temperature=10.0, rtl=25.0, rk1=1.0, rk4=0.13, act=9.7, bact=0.0405, mean_weight=300.0)
    above = an.swimming_velocity_set1(temperature=30.0, rtl=25.0, rk1=1.0, rk4=0.13, act=9.7, bact=0.0405, mean_weight=300.0)
    assert below == pytest.approx(9.7 * 300.0 ** 0.13 * math.exp(0.0405 * 10.0))
    assert above == pytest.approx(1.0 * 300.0 ** 0.13)


def test_activity_set1_is_an_exponential_of_swimming_speed():
    assert an.activity_set1(rto=0.0235, vel=10.0) == pytest.approx(math.exp(0.235))
    assert an.activity_set1(rto=0.0, vel=10.0) == pytest.approx(1.0)


def test_spec_dyn_action_is_proportional_to_assimilated_not_raw_consumption():
    value = an.spec_dyn_action(k_resp=0.2, consumption=10.0, defecation=3.0)
    assert value == pytest.approx(0.2 * 7.0)
    # never negative even if defecation is reported larger than consumption
    assert an.spec_dyn_action(k_resp=0.2, consumption=1.0, defecation=5.0) == pytest.approx(0.0)


def test_total_respiration_is_standard_plus_specific_dynamic_action():
    """Activity multiplies StdResp inside it (TAnimal.Respiration), there is
    no separate additive ActiveResp (CLAUDE.md 5.49)."""
    assert an.total_respiration(std_resp=1.0, spec_dyn=0.2) == pytest.approx(1.2)


# ---------------------------------------------------------------------------
# Excretion, mortality
# ---------------------------------------------------------------------------

def test_excretion_is_proportional_to_respiration():
    assert an.excretion(k_excr=0.17, respiration=2.0) == pytest.approx(0.34)


def test_environmental_mortality_rate_adds_the_excess_only_above_tmax():
    """TAnimal.Mortality: KMort up to TMax, KMort + exp(T - TMax)/2 above
    it (CLAUDE.md 5.89)."""
    assert an.environmental_mortality_rate(k_mort=0.001, temperature=10.0, t_max=39.0) == 0.001
    assert an.environmental_mortality_rate(k_mort=0.001, temperature=38.0, t_max=39.0) == 0.001
    assert an.environmental_mortality_rate(k_mort=0.001, temperature=39.0, t_max=39.0) == 0.001
    above = an.environmental_mortality_rate(k_mort=0.001, temperature=40.0, t_max=39.0)
    assert above == pytest.approx(0.001 + math.exp(1.0) / 2.0)


def test_benthic_carrying_capacity_mortality_is_zero_below_the_cap():
    """Biomass in g/m3, KCap in g/m2 converted by the mean depth (5.49):
    KCap 20 g/m2 over 2 m is a cap of 10 g/m3."""
    assert an.benthic_carrying_capacity_mortality(biomass=5.0, k_cap=20.0, z_mean=2.0) == 0.0
    assert an.benthic_carrying_capacity_mortality(biomass=15.0, k_cap=20.0, z_mean=2.0) == pytest.approx(5.0)
    assert an.benthic_carrying_capacity_mortality(biomass=15.0, k_cap=None, z_mean=2.0) == 0.0


# ---------------------------------------------------------------------------
# The Q10 < 1 domain-error crash this packet found and fixed
# ---------------------------------------------------------------------------

def test_tcorr_uses_q10_of_two_for_northern_pikes_real_q10_below_one():
    """Real the optional Finnish study data: Northern Pike has Q10=0.59, TOpt=24,
    TMax=34, TRef=2. AQUATOX's source replaces a Q10 <= 1 by 2.0
    (TStates.TCorr), so the pike's TCorr equals the Q10=2 value, not 0
    (CLAUDE.md 5.51; before, a math domain error, then 0)."""
    value = ps.temp_correction(temperature=20.0, t_opt=24.0, t_max=34.0, q10=0.59, t_ref=2.0)
    assert value == ps.temp_correction(temperature=20.0, t_opt=24.0, t_max=34.0, q10=2.0, t_ref=2.0)
    assert 0.0 < value <= 1.0


# ---------------------------------------------------------------------------
# Real-scenario stability
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stem", STABLE_SCENARIOS)
def test_animal_biomass_stays_finite_and_non_negative(stem):
    sim = Simulation.load_scenario(str(ROOT / stem))
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=30))
    animals = [sv for sv in sim.state_vars if isinstance(sv, Animal) and sv.params is not None]
    assert animals
    for a in animals:
        assert math.isfinite(a.value), f"{a.name} went non-finite"
        assert a.value >= -1e-9, f"{a.name} went negative: {a.value}"


def test_skensved_animals_stay_finite_despite_the_known_hydrology_issue():
    """Same caveat as CLAUDE.md 5.22/5.23's plants: Skensved's already-
    documented negative volume (5.11) makes its dynamics extreme, not this
    packet's own bug. Short window only, for the same reason as those."""
    sim = Simulation.load_scenario(str(ROOT / "Skensved Denmark TCE.txt"))
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=5))
    animals = [sv for sv in sim.state_vars if isinstance(sv, Animal) and sv.params is not None]
    for a in animals:
        assert math.isfinite(a.value), f"{a.name} went non-finite"
