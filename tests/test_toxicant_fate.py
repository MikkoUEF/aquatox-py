# tests/test_toxicant_fate.py
"""Toxic organic chemical fate, manual 8.1-8.6 (packet E4).

See aquatox/toxicant_fate.py's module docstring: none of this is wired
into Toxicant.rate() yet (CLAUDE.md 5.28) -- three explicit blockers
(no ChemicalParams parser, Toxicant.rate() untouched, KReaer not
implemented). These tests verify the equations against their own
defining algebra and, where meaningful, against Skensved Denmark's
real TCE ChemicalRecord values.
"""
import math

import pytest

from aquatox import toxicant_fate as tf

# Real Skensved Denmark TCE.txt ChemicalRecord values (CLAUDE.md 5.28).
TCE_MOL_WT = 131.39
TCE_HENRY = 6.15e-3
TCE_PKA = 0
TCE_LOG_KOW = 2.42
TCE_KOW = 10 ** TCE_LOG_KOW
TCE_EN = 18000.0
TCE_KM_DEGRDN = 0.0
TCE_KM_DEGR_ANAEROBIC = 5e-4
TCE_KUNCAT = TCE_KACID = TCE_KBASE = 0.0
TCE_PHOTOLYSIS_RATE = 0.0
TCE_KPSED = 60.7


# ---------------------------------------------------------------------------
# Ionization, eq. (312)-(313)
# ---------------------------------------------------------------------------

def test_nondissociated_fraction_is_one_when_pka_is_zero_per_tces_real_data():
    """TCE's real pKa = 0 -- the manual's own stated 'ionization ignored'
    special case, not what eq. 312 literally gives at pKa=0."""
    assert tf.nondissociated_fraction(ph=7.0, pka=TCE_PKA, is_base=False) == 1.0


def test_nondissociated_fraction_acid_decreases_as_ph_rises_above_pka():
    below = tf.nondissociated_fraction(ph=3.0, pka=5.0, is_base=False)
    above = tf.nondissociated_fraction(ph=8.0, pka=5.0, is_base=False)
    assert below > 0.5 > above


def test_nondissociated_fraction_base_decreases_as_ph_falls_below_pka():
    below = tf.nondissociated_fraction(ph=3.0, pka=5.0, is_base=True)
    above = tf.nondissociated_fraction(ph=8.0, pka=5.0, is_base=True)
    assert above > 0.5 > below


def test_nondissociated_fraction_is_half_at_ph_equals_pka():
    assert tf.nondissociated_fraction(ph=5.0, pka=5.0, is_base=False) == pytest.approx(0.5)
    assert tf.nondissociated_fraction(ph=5.0, pka=5.0, is_base=True) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Hydrolysis, eq. (314)-(320)
# ---------------------------------------------------------------------------

def test_hydrogen_and_hydroxide_ion_conc_match_the_defining_algebra():
    assert tf.hydrogen_ion_conc(7.0) == pytest.approx(1e-7)
    assert tf.hydroxide_ion_conc(7.0) == pytest.approx(1e-7)


def test_k_acid_and_base_exp_match_the_defining_algebra():
    assert tf.k_acid_exp(2.0, 7.0) == pytest.approx(2.0 * 1e-7)
    assert tf.k_base_exp(2.0, 7.0) == pytest.approx(2.0 * 1e-7)


def test_arrhenius_adjustment_is_one_at_the_observed_temperature():
    assert tf.arrhenius_adjustment(en=18000.0, kelvin_t=293.15, t_obs=293.15) == pytest.approx(1.0)


def test_arrhenius_adjustment_matches_the_manuals_literal_exponent_with_tces_real_en():
    """TCE's real En = 18000 cal/mol. Verified directly against eq. 320's
    literal exponent (En/(R*KelvinT) - En/(R*TObs)) -- note this makes
    Arrhen *decrease* as KelvinT rises above TObs, the reverse of the
    usual "hotter is faster" Arrhenius intuition; that is what the manual
    itself states (see aquatox_tech_doc_3.2.pdf p.249), not a bug in this
    implementation, so it is pinned here rather than "corrected"."""
    cold = tf.arrhenius_adjustment(en=TCE_EN, kelvin_t=278.15, t_obs=293.15)
    warm = tf.arrhenius_adjustment(en=TCE_EN, kelvin_t=303.15, t_obs=293.15)
    r = tf.R_GAS_CAL
    assert cold == pytest.approx(math.exp(TCE_EN / (r * 278.15) - TCE_EN / (r * 293.15)))
    assert warm == pytest.approx(math.exp(TCE_EN / (r * 303.15) - TCE_EN / (r * 293.15)))
    assert warm < 1.0 < cold


def test_khyd_is_zero_for_tces_real_all_zero_hydrolysis_constants():
    """TCE's real KUnCat = KAcid = KBase = 0 -- essentially no hydrolysis,
    matching real TCE chemistry (a volatile chlorinated solvent)."""
    arrhen = tf.arrhenius_adjustment(TCE_EN, 293.15, 293.15)
    khyd = tf.k_hyd(TCE_KACID, TCE_KBASE, TCE_KUNCAT, ph=7.0, arrhen=arrhen)
    assert khyd == 0.0
    assert tf.hydrolysis_rate(khyd, toxicant_phase=10.0) == 0.0


def test_khyd_is_positive_when_any_catalyzed_pathway_is_nonzero():
    arrhen = 1.0
    khyd = tf.k_hyd(k_acid=1.0, k_base=0.0, k_uncat=0.0, ph=3.0, arrhen=arrhen)
    assert khyd > 0.0


# ---------------------------------------------------------------------------
# Photolysis, eq. (321)-(326)
# ---------------------------------------------------------------------------

def test_screening_factor_is_zero_with_no_incident_radiation():
    assert tf.screening_factor(rad_distr=1.0, rad_distr0=0.0, extinct=0.5, thick=1.0) == 0.0


def test_screening_factor_reduces_to_the_simple_ratio_with_no_extinction():
    value = tf.screening_factor(rad_distr=2.0, rad_distr0=4.0, extinct=0.0, thick=1.0)
    assert value == pytest.approx(0.5)


def test_screening_factor_is_between_zero_and_one_with_real_extinction():
    value = tf.screening_factor(rad_distr=1.0, rad_distr0=1.0, extinct=0.5, thick=2.0)
    assert 0.0 < value < 1.0


def test_light_factor_matches_the_defining_algebra():
    assert tf.light_factor(solar0=250.0, ave_solar=500.0) == pytest.approx(0.5)


def test_light_factor_is_zero_with_no_average_solar_reference():
    assert tf.light_factor(solar0=100.0, ave_solar=0.0) == 0.0


def test_solar_at_top_of_hypolimnion_attenuates_with_depth():
    shallow = tf.solar_at_top_of_hypolimnion(solar=500.0, alpha=0.3, max_zmix=1.0)
    deep = tf.solar_at_top_of_hypolimnion(solar=500.0, alpha=0.3, max_zmix=5.0)
    assert 0.0 < deep < shallow < 500.0


def test_kphot_and_photolysis_rate_are_zero_for_tces_real_photolysis_rate():
    """TCE's real PhotolysisRate = 0."""
    kphot = tf.k_phot(TCE_PHOTOLYSIS_RATE, screening_factor_value=0.8, light_factor_value=0.6)
    assert kphot == 0.0
    assert tf.photolysis_rate(kphot, toxicant_phase=10.0) == 0.0


def test_kphot_matches_the_defining_algebra_with_a_nonzero_rate():
    kphot = tf.k_phot(phot_rate=0.1, screening_factor_value=0.5, light_factor_value=2.0)
    assert kphot == pytest.approx(0.1 * 0.5 * 2.0)


# ---------------------------------------------------------------------------
# Microbial degradation, eq. (327)
# ---------------------------------------------------------------------------

def test_microbial_degradation_preserves_tces_real_anaerobic_pathway_at_low_oxygen():
    """The bug this packet found and fixed: TCE's real KMDegrdn=0 but
    KMDegrAnaerobic=5e-4 -- naively reusing remineralization.do_correction
    (built for detritus) would silently return 0 always, because its own
    'max_rate <= 0' guard discards the aerobic rate before any anaerobic
    blend can apply. At low oxygen the anaerobic pathway must dominate."""
    value = tf.microbial_degradation(
        km_degrdn=TCE_KM_DEGRDN, km_degr_anaerobic=TCE_KM_DEGR_ANAEROBIC,
        oxygen=0.0, temperature=20.0, t_opt=20.0, t_max=35.0,
        ph=7.0, ph_min=5.0, ph_max=9.0, toxicant_phase=1.0,
    )
    assert value == pytest.approx(TCE_KM_DEGR_ANAEROBIC)
    assert value > 0.0


def test_microbial_degradation_suppresses_tces_anaerobic_pathway_at_high_oxygen():
    """TCE's real aerobic rate is 0, so a well-oxygenated water column
    should show a much smaller rate than the anoxic case, not the same
    (undiminished) anaerobic rate."""
    anoxic = tf.microbial_degradation(
        km_degrdn=TCE_KM_DEGRDN, km_degr_anaerobic=TCE_KM_DEGR_ANAEROBIC,
        oxygen=0.0, temperature=20.0, t_opt=20.0, t_max=35.0,
        ph=7.0, ph_min=5.0, ph_max=9.0, toxicant_phase=1.0,
    )
    oxic = tf.microbial_degradation(
        km_degrdn=TCE_KM_DEGRDN, km_degr_anaerobic=TCE_KM_DEGR_ANAEROBIC,
        oxygen=8.0, temperature=20.0, t_opt=20.0, t_max=35.0,
        ph=7.0, ph_min=5.0, ph_max=9.0, toxicant_phase=1.0,
    )
    assert 0.0 <= oxic < anoxic


def test_microbial_degradation_with_no_oxygen_argument_uses_the_aerobic_rate_only():
    value = tf.microbial_degradation(
        km_degrdn=0.02, km_degr_anaerobic=0.0, oxygen=None,
        temperature=20.0, t_opt=20.0, t_max=35.0,
        ph=7.0, ph_min=5.0, ph_max=9.0, toxicant_phase=1.0,
    )
    assert value == pytest.approx(0.02)


def test_microbial_degradation_in_sediment_and_sorbed_phase_are_independent_4x_factors():
    base = tf.microbial_degradation(
        km_degrdn=0.02, km_degr_anaerobic=0.0, oxygen=8.0,
        temperature=20.0, t_opt=20.0, t_max=35.0,
        ph=7.0, ph_min=5.0, ph_max=9.0, toxicant_phase=1.0,
    )
    sediment = tf.microbial_degradation(
        km_degrdn=0.02, km_degr_anaerobic=0.0, oxygen=8.0,
        temperature=20.0, t_opt=20.0, t_max=35.0,
        ph=7.0, ph_min=5.0, ph_max=9.0, toxicant_phase=1.0,
        in_sediment=True,
    )
    sorbed = tf.microbial_degradation(
        km_degrdn=0.02, km_degr_anaerobic=0.0, oxygen=8.0,
        temperature=20.0, t_opt=20.0, t_max=35.0,
        ph=7.0, ph_min=5.0, ph_max=9.0, toxicant_phase=1.0,
        in_sorbed_phase=True,
    )
    both = tf.microbial_degradation(
        km_degrdn=0.02, km_degr_anaerobic=0.0, oxygen=8.0,
        temperature=20.0, t_opt=20.0, t_max=35.0,
        ph=7.0, ph_min=5.0, ph_max=9.0, toxicant_phase=1.0,
        in_sediment=True, in_sorbed_phase=True,
    )
    assert sediment == pytest.approx(base * 4.0)
    assert sorbed == pytest.approx(base * 4.0)
    assert both == pytest.approx(base * 16.0)


def test_microbial_degradation_scales_linearly_with_toxicant_phase():
    low = tf.microbial_degradation(
        km_degrdn=0.02, km_degr_anaerobic=0.0, oxygen=8.0,
        temperature=20.0, t_opt=20.0, t_max=35.0,
        ph=7.0, ph_min=5.0, ph_max=9.0, toxicant_phase=1.0,
    )
    high = tf.microbial_degradation(
        km_degrdn=0.02, km_degr_anaerobic=0.0, oxygen=8.0,
        temperature=20.0, t_opt=20.0, t_max=35.0,
        ph=7.0, ph_min=5.0, ph_max=9.0, toxicant_phase=10.0,
    )
    assert high == pytest.approx(low * 10.0)


# ---------------------------------------------------------------------------
# Volatilization, eq. (328)-(333)
# ---------------------------------------------------------------------------

def test_k_liq_uses_tces_real_molecular_weight():
    value = tf.k_liq(k_reaer=1.0, thick=1.0, mol_wt=TCE_MOL_WT, nondissoc=1.0)
    expected = 1.0 * 1.0 * (tf.MOL_WT_O2 / TCE_MOL_WT) ** 0.25 / 1.0
    assert value == pytest.approx(expected)
    assert value > 0.0


def test_k_liq_is_zero_with_no_molecular_weight_or_no_nondissociated_fraction():
    assert tf.k_liq(k_reaer=1.0, thick=1.0, mol_wt=0.0, nondissoc=1.0) == 0.0
    assert tf.k_liq(k_reaer=1.0, thick=1.0, mol_wt=100.0, nondissoc=0.0) == 0.0


def test_k_gas_increases_with_wind_speed():
    calm = tf.k_gas(wind_m_s=1.0, mol_wt=TCE_MOL_WT)
    windy = tf.k_gas(wind_m_s=5.0, mol_wt=TCE_MOL_WT)
    assert 0.0 < calm < windy


def test_henry_law_dimensionless_uses_tces_real_henry_constant():
    value = tf.henry_law_dimensionless(henry=TCE_HENRY, hlc_salt_factor=1.0, temperature_kelvin=293.15)
    expected = TCE_HENRY * 1.0 / (tf.R_GAS_ATM_M3 * 293.15)
    assert value == pytest.approx(expected)
    assert value > 0.0


def test_henry_law_dimensionless_is_zero_at_absolute_zero_guard():
    assert tf.henry_law_dimensionless(henry=1.0, hlc_salt_factor=1.0, temperature_kelvin=0.0) == 0.0


def test_k_o_vol_is_the_harmonic_combination_of_the_two_resistances():
    value = tf.k_o_vol(k_liq_value=2.0, k_gas_value=3.0, henry_law_value=1.0, nondissoc=1.0)
    expected = 1.0 / (1.0 / 2.0 + 1.0 / (3.0 * 1.0 * 1.0))
    assert value == pytest.approx(expected)


def test_k_o_vol_is_zero_with_no_liquid_phase_transfer():
    assert tf.k_o_vol(k_liq_value=0.0, k_gas_value=3.0, henry_law_value=1.0, nondissoc=1.0) == 0.0


def test_toxicant_saturation_matches_the_defining_algebra():
    value = tf.toxicant_saturation(toxicant_air=0.0, henry_law_value=1.0, nondissoc=1.0)
    assert value == 0.0
    value = tf.toxicant_saturation(toxicant_air=2.0, henry_law_value=0.5, nondissoc=1.0)
    assert value == pytest.approx((2.0 / 0.5) * 1000.0)


def test_volatilization_rate_is_positive_a_loss_when_subtracted_when_water_exceeds_saturation():
    """Per eq. 332 and the manual's own text (p.255): Volatilization is
    positive when the water is more concentrated than air-equilibrium
    saturation -- this positive value represents a loss once subtracted
    elsewhere in the overall mass balance, not a directly-signed net rate."""
    value = tf.volatilization_rate(k_o_vol_value=1.0, thick=1.0, tox_sat=0.0, toxicant_water=10.0)
    assert value == pytest.approx(10.0)
    assert value > 0.0


def test_volatilization_rate_uses_tces_real_henry_and_molwt_to_produce_a_nonzero_rate():
    """End-to-end check with TCE's real Henry=6.15e-3, MolWt=131.39: a
    volatile solvent with zero air concentration (tox_sat=0) should show
    a real, nonzero positive Volatilization term (a loss once subtracted
    elsewhere, per eq. 332)."""
    nondissoc = tf.nondissociated_fraction(ph=7.0, pka=TCE_PKA, is_base=False)
    kliq = tf.k_liq(k_reaer=1.0, thick=1.0, mol_wt=TCE_MOL_WT, nondissoc=nondissoc)
    kgas = tf.k_gas(wind_m_s=3.0, mol_wt=TCE_MOL_WT)
    henry = tf.henry_law_dimensionless(henry=TCE_HENRY, hlc_salt_factor=1.0, temperature_kelvin=293.15)
    kovol = tf.k_o_vol(kliq, kgas, henry, nondissoc)
    tox_sat = tf.toxicant_saturation(toxicant_air=0.0, henry_law_value=henry, nondissoc=nondissoc)
    rate = tf.volatilization_rate(kovol, thick=1.0, tox_sat=tox_sat, toxicant_water=10.0)
    assert kovol > 0.0
    assert rate > 0.0
    assert math.isfinite(rate)


# ---------------------------------------------------------------------------
# Partition coefficients, eq. (334)-(350)
# ---------------------------------------------------------------------------

def test_kom_refr_detr_uses_tces_real_kow_and_matches_the_defining_algebra():
    value = tf.kom_refr_detr(TCE_KOW)
    assert value == pytest.approx(1.38 * TCE_KOW ** 0.82)
    assert value > 0.0


def test_ion_correction_reduces_the_dissociated_fraction_for_an_acid():
    fully_nondissoc = tf.kom_refr_detr(kow=1000.0, nondissoc=1.0, is_base=False)
    fully_dissoc = tf.kom_refr_detr(kow=1000.0, nondissoc=0.0, is_base=False)
    assert fully_dissoc == pytest.approx(0.1 * fully_nondissoc)


def test_ion_correction_reduces_the_dissociated_fraction_for_a_base_more_than_an_acid():
    base_dissoc = tf.kom_refr_detr(kow=1000.0, nondissoc=0.0, is_base=True)
    acid_dissoc = tf.kom_refr_detr(kow=1000.0, nondissoc=0.0, is_base=False)
    assert 0.0 < base_dissoc < acid_dissoc


def test_kom_lab_detr_kom_refr_dom_kom_lab_dom_match_their_defining_algebra():
    assert tf.kom_lab_detr(TCE_KOW) == pytest.approx(23.44 * TCE_KOW ** 0.61 * 0.526)
    assert tf.kom_refr_dom(TCE_KOW) == pytest.approx(2.88 * TCE_KOW ** 0.67 * 0.526)
    assert tf.kom_lab_dom(TCE_KOW) == pytest.approx(0.88 * TCE_KOW * 0.526)


def test_bcf_alga_matches_the_defining_algebra_with_full_nondissociation():
    value = tf.bcf_alga(TCE_KOW, nondissoc=1.0, is_base=False)
    assert value == pytest.approx(2.57 * TCE_KOW ** 0.93)


def test_bcf_alga_second_term_matches_eq_343s_ioncorr_times_a_tenth_of_base():
    """eq. 343's literal second term is IonCorr * 0.257 * KOW^0.93, i.e.
    IonCorr * (0.1 * base) where base = 2.57 * KOW^0.93 -- ten times
    smaller than the KOM_* functions' shared-coefficient pattern would
    give, per the manual's own distinct "0.257" constant for this one
    equation (p.260)."""
    base = 2.57 * 100.0 ** 0.93
    value = tf.bcf_alga(kow=100.0, nondissoc=0.0, is_base=False)
    assert value == pytest.approx(0.1 * (0.1 * base))


def test_bcf_macro_and_invertebrate_formulas_match_their_defining_algebra():
    nondissoc = 1.0
    assert tf.bcf_macro(TCE_KOW, nondissoc) == pytest.approx(0.00575 * TCE_KOW ** 0.98 * (nondissoc + 0.2))
    assert tf.bcf_invertebrate_nondetritivore(TCE_KOW, nondissoc) == pytest.approx(
        0.3663 * TCE_KOW ** 0.7520 * (nondissoc + 0.01)
    )


def test_bcf_invertebrate_detritivore_matches_the_defining_algebra():
    kom = tf.kom_refr_detr(TCE_KOW)
    value = tf.bcf_invertebrate_detritivore(frac_lipid=0.05, kom_refr_detr_value=kom, nondissoc=1.0)
    assert value == pytest.approx((0.05 / 0.526) * kom * 1.01)


def test_bcf_invertebrate_detritivore_is_zero_with_no_detritus_organic_carbon():
    assert tf.bcf_invertebrate_detritivore(0.05, 10.0, 1.0, frac_oc_detritus=0.0) == 0.0


def test_kb_fish_and_bcf_fish_match_the_defining_algebra():
    kb = tf.kb_fish(lipid_fraction=0.05, wet_to_dry=4.0, kow=TCE_KOW, nondissoc=1.0)
    assert kb == pytest.approx(0.05 * 4.0 * TCE_KOW * 1.01)
    at_zero_time = tf.bcf_fish(kb, depuration=0.1, t_elapsed=0.0)
    assert at_zero_time == pytest.approx(0.0)
    long_exposure = tf.bcf_fish(kb, depuration=0.1, t_elapsed=1000.0)
    assert long_exposure == pytest.approx(kb, rel=1e-3)


def test_bcf_fish_approaches_kb_fish_monotonically_with_exposure_time():
    kb = 100.0
    early = tf.bcf_fish(kb, depuration=0.1, t_elapsed=1.0)
    late = tf.bcf_fish(kb, depuration=0.1, t_elapsed=50.0)
    assert 0.0 < early < late < kb
