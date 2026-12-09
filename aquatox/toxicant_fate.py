# aquatox/toxicant_fate.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Toxic organic chemical fate, manual 8.1-8.6 (packet E4): ionization,
hydrolysis, photolysis, microbial degradation, volatilization, and
partition coefficients -- eq. (311)-(350).

**Implemented as a pure, tested equation library; wiring into
``Toxicant.rate()`` is a separate, larger step not attempted here.**
Unlike E1/E3 (5.26, 5.27), this is not because no bundled scenario has
real data -- the opposite, in fact: ``aquatox.state.Toxicant`` already
exists as a real, previously-validated state variable (its own docstring
notes it is "confirmed against Lake Ontario PCBs (16 chemicals) and
Skensved Denmark TCE (1)"), and every ``ChemicalRecord`` carries real,
non-placeholder chapter-8 rate constants -- ``pka``, ``KUnCat``/``KAcid``/
``KBase``, ``PhotolysisRate``, ``KMDegrdn``/``KMDegrAnaerobic``, ``Henry``,
``MolWt``, ``LogKow``, ``KPSed`` -- none of which any parser in this
project reads yet (``Chemical.extra`` exists precisely for them and has
always been empty). Wiring these equations needs: (1) a `ChemicalParams`
parser for the fields above (not built here), (2) real per-chemical
temperature/pH/oxygen/depth/wind context threaded through `Toxicant.rate()`
for each of the water/sediment/algae/macrophyte/animal carrier compartments
eq. (301)-(310) name, and (3) eq. (328)'s `KReaer` (oxygen reaeration,
manual 5.5 eq. 191-195), which this project has not implemented yet
(flagged, not guessed) -- `k_liq` therefore takes it as a plain parameter.
See CLAUDE.md 5.28 for the real Skensved TCE and Lake Ontario PCB
parameter values this module is checked against.
"""
from __future__ import annotations

import math

from . import remineralization as _remin

R_GAS_CAL = 1.987204  # cal/(mol.K), universal gas constant for the Arrhenius law, eq. (320)
R_GAS_ATM_M3 = 8.206e-5  # atm.m3/(mol.K), eq. (331)
MOL_WT_O2 = 32.0
MOL_WT_H2O = 18.0


# ---------------------------------------------------------------------------
# Ionization, eq. (312)-(313)
# ---------------------------------------------------------------------------

def nondissociated_fraction(ph: float, pka: float, is_base: bool) -> float:
    """Nondissoc (eq. 312 for acids, 313 for bases). ``pka == 0`` means
    "ionization is ignored" (the manual's own stated special case, not
    what the raw formula gives at pKa=0 -- literally evaluating eq. 312/313
    there would return a value near 0, not 1.0)."""
    if pka == 0:
        return 1.0
    if is_base:
        return 1.0 / (1.0 + 10.0 ** (pka - ph))
    return 1.0 / (1.0 + 10.0 ** (ph - pka))


# ---------------------------------------------------------------------------
# Hydrolysis, eq. (314)-(320)
# ---------------------------------------------------------------------------

def hydrogen_ion_conc(ph: float) -> float:
    """HIon (eq. 317)."""
    return 10.0 ** (-ph)


def hydroxide_ion_conc(ph: float) -> float:
    """OHIon (eq. 319)."""
    return 10.0 ** (ph - 14.0)


def k_acid_exp(k_acid: float, ph: float) -> float:
    """KAcidExp (eq. 316)."""
    return k_acid * hydrogen_ion_conc(ph)


def k_base_exp(k_base: float, ph: float) -> float:
    """KBaseExp (eq. 318)."""
    return k_base * hydroxide_ion_conc(ph)


def arrhenius_adjustment(en: float, kelvin_t: float, t_obs: float, r: float = R_GAS_CAL) -> float:
    """Arrhen (eq. 320): temperature adjustment for a rate measured at
    ``t_obs`` (Kelvin, the reference temperature), predicted at
    ``kelvin_t`` (Kelvin, the model's current temperature). Matches the
    manual's literal exponent, ``En/(R*KelvinT) - En/(R*TObs)`` -- note
    this makes Arrhen *decrease* as ``kelvin_t`` rises above ``t_obs``,
    the reverse of the usual Arrhenius law's "hotter is faster" intuition;
    that is what eq. (320) itself states, not a bug, so it is implemented
    as written rather than "corrected" to match chemistry intuition."""
    if kelvin_t <= 0 or t_obs <= 0:
        return 1.0
    return math.exp(en / (r * kelvin_t) - en / (r * t_obs))


def k_hyd(k_acid: float, k_base: float, k_uncat: float, ph: float, arrhen: float) -> float:
    """KHyd (eq. 315)."""
    return (k_acid_exp(k_acid, ph) + k_base_exp(k_base, ph) + k_uncat) * arrhen


def hydrolysis_rate(khyd: float, toxicant_phase: float) -> float:
    """Hydrolysis (eq. 314), ug/L.d."""
    return khyd * toxicant_phase


# ---------------------------------------------------------------------------
# Photolysis, eq. (321)-(326)
# ---------------------------------------------------------------------------

def screening_factor(rad_distr: float, rad_distr0: float, extinct: float, thick: float) -> float:
    """ScreeningFactor (eq. 323)."""
    if rad_distr0 <= 0:
        return 0.0
    denom = extinct * thick
    if denom == 0:
        return rad_distr / rad_distr0
    return (rad_distr / rad_distr0) * (1.0 - math.exp(-denom)) / denom


def light_factor(solar0: float, ave_solar: float = 500.0) -> float:
    """LightFactor (eq. 324), default AveSolar = 500 Ly/d (the manual's
    own stated default, "late spring or early summer")."""
    if ave_solar <= 0:
        return 0.0
    return solar0 / ave_solar


def solar_at_top_of_hypolimnion(solar: float, alpha: float, max_zmix: float) -> float:
    """Solar0 for the hypolimnion (eq. 326): attenuated over the
    epilimnion's own thickness. For the epilimnion or an unstratified
    system, Solar0 = Solar directly (eq. 325)."""
    return solar * math.exp(-alpha * max_zmix)


def k_phot(phot_rate: float, screening_factor_value: float, light_factor_value: float) -> float:
    """KPhot (eq. 322)."""
    return phot_rate * screening_factor_value * light_factor_value


def photolysis_rate(kphot: float, toxicant_phase: float) -> float:
    """Photolysis (eq. 321), ug/L.d."""
    return kphot * toxicant_phase


# ---------------------------------------------------------------------------
# Microbial degradation, eq. (327) -- reuses Phase C's remineralization
# corrections (temperature, pH, oxygen) directly, per the manual's own
# citation of eq. 160/59/162.
# ---------------------------------------------------------------------------

def microbial_degradation(
    km_degrdn: float,
    km_degr_anaerobic: float,
    oxygen: float | None,
    temperature: float,
    t_opt: float,
    t_max: float,
    ph: float,
    ph_min: float,
    ph_max: float,
    toxicant_phase: float,
    half_sat_o: float = _remin.HALF_SAT_O_WATER,
    in_sediment: bool = False,
    in_sorbed_phase: bool = False,
) -> float:
    """MicrobialDegrdn (eq. 327). ``in_sediment`` quadruples the rate (the
    manual's own stated sediment/water default ratio); ``in_sorbed_phase``
    quadruples it again (particulate vs dissolved default ratio) -- these
    are two independent 4x factors the manual describes in the same
    paragraph, not one another's alternative.

    The DO correction blends between the aerobic rate (``km_degrdn``) and
    the chemical's own real anaerobic rate (``km_degr_anaerobic``, e.g.
    TCE's real 5e-4 1/d, CLAUDE.md 5.28) as oxygen falls -- computed
    directly here (``rate*factor + (1-factor)*k_anaerobic``) rather than
    by calling ``aquatox.remineralization.do_correction`` and multiplying
    by ``rate`` afterward: that function's own ``max_rate <= 0`` guard
    (built for detritus, where a zero max rate means "this pathway does
    not exist") would silently return 1.0 and discard the aerobic rate,
    losing a real, nonzero anaerobic rate for exactly TCE's own case
    (``KMDegrdn = 0``, ``KMDegrAnaerobic = 5e-4``) -- an edge case this
    project's real data hit, not a hypothetical one.
    """
    rate = km_degrdn
    anaerobic = km_degr_anaerobic
    if in_sediment:
        rate *= 4.0
        anaerobic *= 4.0
    if in_sorbed_phase:
        rate *= 4.0
        anaerobic *= 4.0
    if oxygen is None:
        blended_rate = rate
    else:
        oxygen = max(0.0, oxygen)
        factor = oxygen / (half_sat_o + oxygen) if (half_sat_o + oxygen) > 0 else 0.0
        blended_rate = rate * factor + (1.0 - factor) * anaerobic
    t_corr = _remin.temperature_correction(temperature, t_opt, t_max)
    ph_corr = _remin.ph_correction(ph, ph_min, ph_max)
    return blended_rate * t_corr * ph_corr * toxicant_phase


# ---------------------------------------------------------------------------
# Volatilization, eq. (328)-(333)
# ---------------------------------------------------------------------------

def k_liq(k_reaer: float, thick: float, mol_wt: float, nondissoc: float, mol_wt_o2: float = MOL_WT_O2) -> float:
    """KLiq (eq. 328): water-side transfer velocity. ``k_reaer`` is the
    oxygen reaeration coefficient (manual 5.5, eq. 191-195) -- not
    implemented in this project yet, so this is a plain parameter here,
    not computed internally."""
    if mol_wt <= 0 or nondissoc <= 0:
        return 0.0
    return k_reaer * thick * (mol_wt_o2 / mol_wt) ** 0.25 / nondissoc


def k_gas(wind_m_s: float, mol_wt: float, mol_wt_h2o: float = MOL_WT_H2O) -> float:
    """KGas (eq. 329): air-side transfer velocity."""
    if mol_wt <= 0:
        return 0.0
    return 168.0 * (mol_wt_h2o / mol_wt) ** 0.25 * wind_m_s * 0.5


def henry_law_dimensionless(henry: float, hlc_salt_factor: float, temperature_kelvin: float, r: float = R_GAS_ATM_M3) -> float:
    """HenryLaw (eq. 331), dimensionless. ``hlc_salt_factor`` is 1.0 with
    no salinity modelled (every bundled scenario, CLAUDE.md 5.19/5.24)."""
    if temperature_kelvin <= 0:
        return 0.0
    return henry * hlc_salt_factor / (r * temperature_kelvin)


def k_o_vol(k_liq_value: float, k_gas_value: float, henry_law_value: float, nondissoc: float) -> float:
    """KOVol (eq. 330): total mass transfer coefficient, the harmonic
    combination of the two stagnant-film resistances."""
    if k_liq_value <= 0:
        inv_liq = math.inf
    else:
        inv_liq = 1.0 / k_liq_value
    denom_gas = k_gas_value * henry_law_value * nondissoc
    inv_gas = math.inf if denom_gas <= 0 else 1.0 / denom_gas
    total_resistance = inv_liq + inv_gas
    if not math.isfinite(total_resistance) or total_resistance <= 0:
        return 0.0
    return 1.0 / total_resistance


def toxicant_saturation(toxicant_air: float, henry_law_value: float, nondissoc: float) -> float:
    """ToxSat (eq. 333). ``toxicant_air`` is usually 0 (negligible air
    concentration, the manual's own stated common case)."""
    denom = henry_law_value * nondissoc
    if denom <= 0:
        return 0.0
    return (toxicant_air / denom) * 1000.0


def volatilization_rate(k_o_vol_value: float, thick: float, tox_sat: float, toxicant_water: float) -> float:
    """Volatilization (eq. 332), ug/L.d. Per the manual's own text this is
    a signed exchange term meant to be *subtracted* from the water
    compartment's rate of change, not added directly: it is positive (a
    loss when subtracted) when ``toxicant_water`` exceeds ``tox_sat``, and
    negative (an uptake, i.e. the water concentration "may increase as a
    result of this interchange", the manual's own words) when the
    atmosphere is the more concentrated side."""
    if thick <= 0:
        return 0.0
    return -(k_o_vol_value / thick) * (tox_sat - toxicant_water)


# ---------------------------------------------------------------------------
# Partition coefficients, eq. (334)-(350)
# ---------------------------------------------------------------------------

def _ion_corrected_partition(base_coeff: float, nondissoc: float, is_base: bool) -> float:
    """The repeated eq. (335)/(337)/(339)/(341) pattern: a base coefficient
    for the nondissociated fraction, reduced by ``IonCorr`` (0.01 for
    bases, 0.1 for acids) for the dissociated fraction."""
    ion_corr = 0.01 if is_base else 0.1
    return base_coeff * nondissoc + (1.0 - nondissoc) * ion_corr * base_coeff


def kom_refr_detr(kow: float, nondissoc: float = 1.0, is_base: bool = False) -> float:
    """KOM_RefrDetr (eq. 334, extended to polar compounds by eq. 335)."""
    base = 1.38 * kow ** 0.82
    return _ion_corrected_partition(base, nondissoc, is_base)


def kom_lab_detr(kow: float, nondissoc: float = 1.0, is_base: bool = False) -> float:
    """KOM_LabDetr (eq. 336-337)."""
    base = 23.44 * kow ** 0.61 * 0.526
    return _ion_corrected_partition(base, nondissoc, is_base)


def kom_refr_dom(kow: float, nondissoc: float = 1.0, is_base: bool = False) -> float:
    """KOM_RefrDOM (eq. 338-339)."""
    base = 2.88 * kow ** 0.67 * 0.526
    return _ion_corrected_partition(base, nondissoc, is_base)


def kom_lab_dom(kow: float, nondissoc: float = 1.0, is_base: bool = False) -> float:
    """KOM_LabDOM (eq. 340-341)."""
    base = 0.88 * kow * 0.526
    return _ion_corrected_partition(base, nondissoc, is_base)


def bcf_alga(kow: float, nondissoc: float = 1.0, is_base: bool = False) -> float:
    """BCF_Alga (eq. 342-343). Unlike the KOM_* functions above, eq. 343's
    second term is not ``IonCorr * base`` but ``IonCorr * 0.257 * KOW^0.93``
    -- a coefficient ten times smaller than the first term's 2.57, i.e.
    ``IonCorr * (0.1 * base)``. Verified against the manual's own literal
    "0.257" constant (aquatox_tech_doc_3.2.pdf p.260, eq. 343), not the
    general ``_ion_corrected_partition`` pattern used elsewhere."""
    base = 2.57 * kow ** 0.93
    ion_corr = 0.01 if is_base else 0.1
    return base * nondissoc + (1.0 - nondissoc) * ion_corr * (0.1 * base)


def bcf_macro(kow: float, nondissoc: float) -> float:
    """BCF_Macro (eq. 344-345)."""
    return 0.00575 * kow ** 0.98 * (nondissoc + 0.2)


def bcf_invertebrate_nondetritivore(kow: float, nondissoc: float) -> float:
    """BCF_Invertebrate, nondetritivores (eq. 346-347)."""
    return 0.3663 * kow ** 0.7520 * (nondissoc + 0.01)


def bcf_invertebrate_detritivore(frac_lipid: float, kom_refr_detr_value: float, nondissoc: float, frac_oc_detritus: float = 0.526) -> float:
    """BCF_Invertebrate, detritivores (eq. 348)."""
    if frac_oc_detritus <= 0:
        return 0.0
    return (frac_lipid / frac_oc_detritus) * kom_refr_detr_value * (nondissoc + 0.01)


def kb_fish(lipid_fraction: float, wet_to_dry: float, kow: float, nondissoc: float) -> float:
    """KB_Fish (eq. 349)."""
    return lipid_fraction * wet_to_dry * kow * (nondissoc + 0.01)


def bcf_fish(kb_fish_value: float, depuration: float, t_elapsed: float) -> float:
    """BCF_Fish (eq. 350): the quasi-equilibrium BCF, approaching
    ``kb_fish_value`` as exposure time grows."""
    return kb_fish_value * (1.0 - math.exp(-depuration * t_elapsed))
