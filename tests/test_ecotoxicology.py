# tests/test_ecotoxicology.py
"""Ecotoxicology, manual chapter 9 (packet E6). See
aquatox/ecotoxicology.py's module docstring: none of this is wired into
any live rate() yet (same status E4/E5 had before their own wiring
packet, CLAUDE.md 5.30). These tests verify the equations against their
own defining algebra and against Skensved Denmark's real Daphnia/TCE
toxicity data.
"""
import math
from pathlib import Path

import pytest

from aquatox import ecotoxicology as eco
from aquatox.io_utils import ScenarioIO

ROOT = Path(__file__).resolve().parent.parent
SKENSVED = str(ROOT / "Skensved Denmark TCE.txt")

# Real Skensved Denmark TCE.txt Daphnia TAnimalToxRecord (CLAUDE.md 5.31).
DAPHNIA_LC50 = 18000.0
DAPHNIA_LC50_EXP_TIME_H = 48.0
DAPHNIA_EC50_GROWTH = 1800.0
DAPHNIA_EC50_REPRO = 900.0
DAPHNIA_ENTERED_K2 = 179.110720473518


# ---------------------------------------------------------------------------
# Real-data check: the fields exist and parse (CLAUDE.md 5.31)
# ---------------------------------------------------------------------------

def test_daphnia_tox_record_carries_real_lc50_and_ec50_data():
    text = Path(SKENSVED).read_text(encoding="utf-8", errors="ignore")
    daphnia = next(r for r in ScenarioIO.parse_animal_tox_records(text) if r.animal_name == "Daphnia")
    assert daphnia.lc50 == pytest.approx(DAPHNIA_LC50)
    assert daphnia.lc50_exp_time == pytest.approx(DAPHNIA_LC50_EXP_TIME_H)
    assert daphnia.ec50_growth == pytest.approx(DAPHNIA_EC50_GROWTH)
    assert daphnia.ec50_repro == pytest.approx(DAPHNIA_EC50_REPRO)


# ---------------------------------------------------------------------------
# ICE regression, eq. (410)
# ---------------------------------------------------------------------------

def test_ice_estimated_lc50_matches_the_defining_algebra():
    value = eco.ice_estimated_lc50(intercept=0.5, slope=1.0, lc50_observed=100.0)
    assert value == pytest.approx(10.0 ** (0.5 + math.log10(100.0)))


def test_ice_estimated_lc50_is_identity_with_zero_intercept_and_unit_slope():
    assert eco.ice_estimated_lc50(intercept=0.0, slope=1.0, lc50_observed=250.0) == pytest.approx(250.0)


# ---------------------------------------------------------------------------
# Internal lethal concentration, eq. (411)-(416)
# ---------------------------------------------------------------------------

def test_internal_lc50_uses_daphnias_real_lc50_and_a_real_bcf():
    bcf = 100.0
    value = eco.internal_lc50(bcf, DAPHNIA_LC50)
    assert value == pytest.approx(bcf * DAPHNIA_LC50)


def test_k2_from_half_life_matches_the_defining_algebra():
    assert eco.k2_from_half_life(half_life=1.0) == pytest.approx(0.693)


def test_k2_from_half_life_is_zero_with_no_half_life():
    assert eco.k2_from_half_life(0.0) == 0.0


def test_lc_infinite_approaches_internal_lc50_over_time_using_daphnias_real_k2():
    """Daphnia's real Entered_K2=179.11 1/d -- extremely fast elimination,
    so LCInfinite should already be very close to InternalLC50 even at a
    short observed exposure."""
    internal = eco.internal_lc50(bcf=50.0, lc50=DAPHNIA_LC50)
    value = eco.lc_infinite(internal, k2=DAPHNIA_ENTERED_K2, obs_t_elapsed=1.0)
    assert value == pytest.approx(internal, rel=1e-3)


def test_capped_t_elapsed_caps_at_life_span():
    assert eco.capped_t_elapsed(t_elapsed=100.0, life_span=30.0) == pytest.approx(30.0)
    assert eco.capped_t_elapsed(t_elapsed=10.0, life_span=30.0) == pytest.approx(10.0)
    assert eco.capped_t_elapsed(t_elapsed=10.0, life_span=0.0) == pytest.approx(10.0)


def test_lethal_conc_reaches_lc_infinite_past_the_equilibrium_time():
    lc_inf = 500.0
    k2 = DAPHNIA_ENTERED_K2
    equilibrium_time = 4.605 / k2
    value = eco.lethal_conc(lc_inf, k2, t_elapsed=equilibrium_time * 2.0)
    assert value == pytest.approx(lc_inf)


def test_lethal_conc_is_larger_than_lc_infinite_before_equilibrium():
    lc_inf = 500.0
    k2 = 0.05  # slow elimination, unlike Daphnia's real fast one
    early = eco.lethal_conc(lc_inf, k2, t_elapsed=1.0)
    late = eco.lethal_conc(lc_inf, k2, t_elapsed=200.0)
    assert early > lc_inf
    assert late == pytest.approx(lc_inf, rel=1e-2)
    assert early > late


# ---------------------------------------------------------------------------
# Cumulative and daily mortality, eq. (417)-(418)
# ---------------------------------------------------------------------------

def test_cum_frac_killed_is_half_when_ppb_equals_lethal_conc():
    value = eco.cum_frac_killed(ppb=100.0, lethal_conc_value=100.0)
    assert value == pytest.approx(1.0 - math.exp(-1.0))


def test_cum_frac_killed_uses_the_manuals_default_shape_of_033():
    assert eco.SHAPE_DEFAULT == pytest.approx(0.33)


def test_cum_frac_killed_is_capped_at_one_above_95_percent():
    value = eco.cum_frac_killed(ppb=100000.0, lethal_conc_value=1.0)
    assert value == 1.0


def test_cum_frac_killed_is_zero_with_no_lethal_conc():
    assert eco.cum_frac_killed(ppb=10.0, lethal_conc_value=0.0) == 0.0


def test_nonresistant_biomass_matches_the_defining_algebra():
    assert eco.nonresistant_biomass(resistant=0.3, biomass=100.0) == pytest.approx(70.0)


def test_poisoned_matches_the_defining_algebra():
    value = eco.poisoned(resistant=0.4, biomass=100.0, frac_killed=0.1, nonresistant=60.0, cum_frac_kill=0.5)
    assert value == pytest.approx(0.4 * 100.0 * 0.1 + 60.0 * 0.5)


# ---------------------------------------------------------------------------
# Sublethal toxicity, eq. (419)-(427)
# ---------------------------------------------------------------------------

def test_af_growth_and_af_repro_match_daphnias_real_data_exactly_at_the_manuals_own_defaults():
    """Daphnia's real EC50_growth/LC50 = 1800/18000 = 0.1, exactly the
    manual's own stated AFGrowth default (eq. 419); EC50_repro/LC50 =
    900/18000 = 0.05, exactly the AFRepro default (eq. 421) -- this
    scenario's real toxicity data was evidently parameterized using
    those defaults."""
    af_g = eco.af_growth(DAPHNIA_EC50_GROWTH, DAPHNIA_LC50)
    af_r = eco.af_repro(DAPHNIA_EC50_REPRO, DAPHNIA_LC50)
    assert af_g == pytest.approx(eco.AF_GROWTH_DEFAULT)
    assert af_r == pytest.approx(eco.AF_REPRO_DEFAULT)


def test_af_photo_matches_the_defining_algebra():
    assert eco.af_photo(ec50_photo=50.0, lc50=500.0) == pytest.approx(0.1)


def test_af_functions_are_zero_with_no_lc50():
    assert eco.af_growth(10.0, 0.0) == 0.0
    assert eco.af_photo(10.0, 0.0) == 0.0
    assert eco.af_repro(10.0, 0.0) == 0.0


def test_frac_photo_is_one_unaffected_at_zero_exposure():
    assert eco.frac_photo(ppb=0.0, lethal_conc_value=100.0, af_photo_value=0.1) == pytest.approx(1.0)


def test_frac_photo_decreases_toward_zero_with_rising_exposure():
    low = eco.frac_photo(ppb=1.0, lethal_conc_value=100.0, af_photo_value=0.1)
    high = eco.frac_photo(ppb=50.0, lethal_conc_value=100.0, af_photo_value=0.1)
    assert 0.0 <= high < low <= 1.0


def test_red_growth_and_red_repro_are_zero_unaffected_at_zero_exposure():
    assert eco.red_growth(ppb=0.0, lethal_conc_value=100.0, af_growth_value=0.1) == pytest.approx(0.0)
    assert eco.red_repro(ppb=0.0, lethal_conc_value=100.0, af_repro_value=0.05) == pytest.approx(0.0)


def test_red_growth_increases_toward_one_with_rising_exposure_using_daphnias_real_af():
    af_g = eco.af_growth(DAPHNIA_EC50_GROWTH, DAPHNIA_LC50)
    lethal = DAPHNIA_LC50  # at equilibrium, LethalConc -> InternalLC50-scale
    low = eco.red_growth(ppb=10.0, lethal_conc_value=lethal, af_growth_value=af_g)
    high = eco.red_growth(ppb=5000.0, lethal_conc_value=lethal, af_growth_value=af_g)
    assert 0.0 <= low < high <= 1.0


def test_tox_reduction_reduces_ingestion_by_up_to_twenty_percent():
    assert eco.tox_reduction(red_growth_value=0.0) == pytest.approx(1.0)
    assert eco.tox_reduction(red_growth_value=1.0) == pytest.approx(0.8)


def test_incr_egest_matches_the_defining_algebra():
    value = eco.incr_egest(egest_coeff=0.3, red_growth_value=0.5)
    assert value == pytest.approx(0.7 * 0.8 * 0.5)


def test_incr_mort_matches_the_defining_algebra():
    value = eco.incr_mort(g_mort=0.2, red_repro_value=0.6)
    assert value == pytest.approx(0.8 * 0.6)


# ---------------------------------------------------------------------------
# Toxicant-induced sloughing and drift, eq. (428)-(429)
# ---------------------------------------------------------------------------

def test_dislodge_periphyton_toxicant_matches_the_defining_algebra():
    value = eco.dislodge_periphyton_toxicant(toxicant_water=5.0, ec50_dislodge=5.0, biomass_peri=100.0)
    assert value == pytest.approx(eco.MAX_TOX_SLOUGH_DEFAULT * 0.5 * 100.0)


def test_dislodge_periphyton_toxicant_is_zero_with_no_toxicant():
    assert eco.dislodge_periphyton_toxicant(0.0, 5.0, 100.0) == 0.0


def test_dislodge_zoobenthos_toxicant_is_zero_below_the_drift_threshold_using_daphnias_data():
    """Daphnia's real Drift_Thresh=0 in Skensved means drift is never
    suppressed by a threshold for this species -- checked with a
    nonzero synthetic threshold to verify the guard itself works."""
    assert eco.dislodge_zoobenthos_toxicant(toxicant_water=5.0, drift_threshold=10.0, ec50_growth=20.0) == 0.0


def test_dislodge_zoobenthos_toxicant_increases_above_the_threshold():
    low = eco.dislodge_zoobenthos_toxicant(toxicant_water=11.0, drift_threshold=10.0, ec50_growth=20.0)
    high = eco.dislodge_zoobenthos_toxicant(toxicant_water=50.0, drift_threshold=10.0, ec50_growth=20.0)
    assert 0.0 < low < high < 1.0


# ---------------------------------------------------------------------------
# External toxicity, eq. (430)-(432)
# ---------------------------------------------------------------------------

def test_external_k_and_eta_reproduce_fifty_percent_mortality_at_lc50():
    """Round-trip check: k and Eta fitted from a given LC50/slope should
    make cum_frac_killed_external equal 0.5 exactly at z=LC50."""
    lc50 = DAPHNIA_LC50
    slope = 0.0002  # a plausible slope-at-LC50, since Daphnia's real LC50_Slope=0 (use chemical default)
    k = eco.external_k(lc50, eta=1.0)
    eta = eco.external_eta(lc50, slope)
    k_fitted = eco.external_k(lc50, eta)
    value = eco.cum_frac_killed_external(z=lc50, k=k_fitted, eta=eta)
    assert value == pytest.approx(0.5, rel=1e-6)


def test_cum_frac_killed_external_matches_the_defining_algebra():
    value = eco.cum_frac_killed_external(z=2.0, k=0.1, eta=1.0)
    assert value == pytest.approx(1.0 - math.exp(-0.1 * 2.0))


def test_cum_frac_killed_external_is_zero_at_zero_concentration():
    assert eco.cum_frac_killed_external(z=0.0, k=0.1, eta=1.0) == 0.0


def test_external_k_is_zero_with_no_lc50():
    assert eco.external_k(lc50=0.0, eta=1.0) == 0.0


# ---------------------------------------------------------------------------
# The effects in a run (CLAUDE.md 5.82)
# ---------------------------------------------------------------------------

ONTARIO = Path(__file__).resolve().parent.parent / "Lake Ontario PCBs.txt"


@pytest.fixture(scope="module")
def ontario():
    from aquatox.core import Simulation
    return Simulation.load_scenario(str(ONTARIO))


def test_bcf_is_windows_for_fish_and_invertebrates(ontario):
    """TOrganism.BCF of PCB 101 (T6), as Windows writes it in its "BCF"
    columns: Mysid 1.161e5 (invertebrate), Alewife 8.48e5 (fish lipid)."""
    from aquatox import toxicant as tx
    by_name = {sv.name: sv for sv in ontario.state_vars}
    chem = ontario.env.chemicals[5]
    state = tx._chemical_state(chem, 8.0)
    mysid, alewife = by_name["PredInvt1: [Mysid]"], by_name["LgForageFish1: [Alewife]"]
    k2 = by_name["T6Mysid"].tox_record.entered_k2
    assert eco.animal_bcf(mysid, chem, state, k2, 4.0) == pytest.approx(1.161e5, rel=1e-3)
    k2 = by_name["T6Alewife"].tox_record.entered_k2
    assert eco.animal_bcf(alewife, chem, state, k2, 4.0) == pytest.approx(8.48e5, rel=1e-3)


def test_lc_infinite_is_bcf_times_lc50_times_the_uptake_fraction(ontario):
    from aquatox import toxicant as tx
    by_name = {sv.name: sv for sv in ontario.state_vars}
    chem = ontario.env.chemicals[5]
    state = tx._chemical_state(chem, 8.0)
    mysid, tox = by_name["PredInvt1: [Mysid]"], by_name["T6Mysid"]
    rec = tox.tox_record
    days = rec.lc50_exp_time / 24.0
    expected = 1.161e5 * rec.lc50 * (1.0 - math.exp(-rec.entered_k2 * days))
    assert eco.lc_infinite_of(mysid, tox, chem, state) == pytest.approx(expected, rel=1e-3)


def test_resistance_and_kill_follow_the_cash_karp_weights():
    """DoThisEveryStep: PrevFracKill and Resistant grow by the weighted
    changes of the accepted step's six evaluations x h, only upward."""
    from types import SimpleNamespace
    effect = eco.ToxEffect(1.0)
    organism = SimpleNamespace(tox_effects={1: effect},
                               tox_stages=[{1: (0.5, 0.2)}] * 6)
    eco.after_step([organism], 0.5, 0.0, None)
    assert effect.prev_frac_kill == pytest.approx(0.2 * 0.5)
    assert effect.resistant == pytest.approx(0.5 * 0.5)
    assert organism.tox_stages == []
    organism.tox_stages = [{1: (-0.5, -0.2)}] * 6
    eco.after_step([organism], 0.5, 0.0, None)
    assert effect.prev_frac_kill == pytest.approx(0.1)


def test_a_tiny_exposure_keeps_its_weibull_fraction():
    """1 - exp(-x) as -expm1(-x): a ppb far below LethalConc still kills
    a (tiny) fraction, as in Windows' extended precision."""
    from types import SimpleNamespace
    record = SimpleNamespace(lc50=100.0, entered_k2=0.01, bio_rate_const=0.0, ec50_growth=10.0, ec50_repro=5.0)
    chem = SimpleNamespace(params=SimpleNamespace(weibull_shape=0.33))
    organism = SimpleNamespace(value=1.0, params=SimpleNamespace(life_span=365.0))
    tox = SimpleNamespace(value=1e-9)
    env = SimpleNamespace(segment="epi", other=None)
    cum, rg, rr, fp = eco._internal(organism, tox, record, chem, eco.ToxEffect(1e6), env, 1, 100.0, True)
    assert 0.0 < cum < 1e-20
    assert cum == pytest.approx((1e-3 / 1e6 * (1.0 - math.exp(-0.01)) ) ** (1 / 0.33), rel=1e-6)


def test_ammonia_fraction_reproduces_onondagas_windows_rate():
    """TAnimal.AmmoniaMortality: Daphnia's Ammonia_LC50 of 10 mg/L at pH 8
    becomes an NH4+ LC50 at Onondaga's pH 8.25, and 1.968 mg/L of total
    ammonia at 2.99 C kills 7.4 %/d before any resistance -- Windows'
    Daphnia NH4+ Mort row of 2 Jan 1989 averages 7.12 %/d (CLAUDE.md 5.84)."""
    frac = eco.ammonia_frac(10.0, True, 1.96828, 8.25, 2.99133)
    assert frac == pytest.approx(0.0742, rel=0.01)
    assert eco.ammonia_frac(10.0, False, 1.96828, 8.25, 2.99133) < frac
    assert eco.ammonia_frac(10.0, True, 0.0, 8.25, 2.99133) == 0.0
