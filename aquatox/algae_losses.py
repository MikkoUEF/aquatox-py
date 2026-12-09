# aquatox/algae_losses.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: plant.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Algal losses, manual 4.1 continued (packet D2): respiration,
photorespiration, mortality, sinking, washout and sloughing, chlorophyll a,
residence time, and the periphyton-phytoplankton link.

Companion to ``aquatox/photosynthesis.py`` (D1, growth limitation). Neither
module assembles the full ``dBiomass/dt`` (eq. 34-35) or wires anything into
``Plant.rate()``: doing that correctly needs a scenario-wide light-extinction
pass (every plant's self-shading feeds every other plant's ``LtLimit``, eq.
41-42), which is a real architectural step of its own, not a one-line
addition -- left for the next packet to decide deliberately rather than
rushed here. See CLAUDE.md 5.21.

Where a bundled scenario's own data shows a formula is not exercised (real
`TotalLength`/`LinkPeriPhyto` fields, not guessed), this module still
implements and tests it -- the established "equation before caller" pattern
-- but says so plainly rather than silently.
"""
from __future__ import annotations

import math
from typing import Iterable, Tuple

# ---------------------------------------------------------------------------
# Respiration and photorespiration, eq. (64)-(66)
# ---------------------------------------------------------------------------

def dark_respiration(resp20: float, temperature: float, biomass: float) -> float:
    """Respiration (eq. 64): exponential in temperature (Riley, 1963),
    constrained empirically to Resp20 at 20 deg C. Also applies to
    macrophytes (manual 4.1's own note)."""
    return resp20 * 1.045 ** (temperature - 20.0) * biomass


def light_stress(lt_limit: float) -> float:
    """LightStress (eq. 66): the inverse of light limitation -- excretion
    rises as light becomes more sub- or supra-optimal."""
    return 1.0 - lt_limit


def photorespiration(kresp: float, lt_limit: float, photosynthesis: float) -> float:
    """Excretion / photorespiration (eq. 65): release of photosynthate,
    proportional to photosynthesis and to how far light is from optimal."""
    return kresp * light_stress(lt_limit) * photosynthesis


# ---------------------------------------------------------------------------
# Nonpredatory mortality, eq. (67)-(69)
# ---------------------------------------------------------------------------

def excess_temperature_mortality(temperature: float, t_max: float) -> float:
    """ExcessT (eq. 68): grows exponentially once ambient temperature
    approaches TMax -- reaches 50%/d exactly at TMax (Figure 63) -- and is
    1 above it (TPlant.Mortality, plant.inc :251-253, "6-12-2006 Fixed
    Logic"). CLAUDE.md 5.89."""
    if temperature > t_max:
        return 1.0
    return math.exp(temperature - t_max) / 2.0


def stress_mortality(emort: float, nutr_limit: float, lt_limit: float) -> float:
    """Stress (eq. 69): mortality from combined suboptimal nutrients and
    light, a much gentler exponential response than ExcessT (Figure 64)."""
    return 1.0 - math.exp(-emort * (1.0 - nutr_limit * lt_limit))


def algal_mortality(
    kmort: float,
    excess_t: float,
    stress: float,
    biomass: float,
    poisoned: float = 0.0,
) -> float:
    """Mortality (eq. 67): intrinsic + high-temperature + nutrient/light
    stress, plus any toxicant-induced mortality (``poisoned``, eq. 417,
    chapter 8, out of scope -- defaults to 0.0, no toxicant effect)."""
    return (kmort + excess_t + stress) * biomass + poisoned


# ---------------------------------------------------------------------------
# Sinking, eq. (70)-(71)
# ---------------------------------------------------------------------------

def sinking_turbulence_factor(mean_discharge: float, discharge: float) -> float:
    """The MeanDischarge/Discharge term of eq. (70), impeding sinking under
    turbulence from *above-average* discharge only -- the manual is explicit
    that this impedance applies "only when discharge exceeds mean
    discharge", so the factor is capped at 1.0 rather than let a
    below-average discharge artificially enhance sinking.

    TPlant.Sedimentation (plant.inc:411-413): with MeanDischarge < Tiny
    there is no Decel at all, factor 1 -- always so in the hypolimnion,
    whose MeanDischarge is 0 (packet H11, CLAUDE.md 5.97-5.98); else
    (plant.inc:429-432) MeanDischarge / TotDischarge above the mean, 1 at
    or below it."""
    if mean_discharge < 5e-19 or discharge <= 0:
        return 1.0
    return min(1.0, mean_discharge / discharge)


def sinking(
    ksed: float,
    depth: float,
    mean_discharge: float,
    discharge: float,
    sed_accel: float,
    biomass: float,
    density_factor: float = 1.0,
) -> float:
    """Sink (eq. 70): phytoplankton settling, impeded by turbulence from
    high discharge and accelerated by physiological stress (``sed_accel``,
    eq. 71). ``density_factor`` is salinity's effect (eq. 442, out of scope
    -- defaults to 1.0, no salinity)."""
    if depth <= 0:
        return 0.0
    turbulence = sinking_turbulence_factor(mean_discharge, discharge)
    return (ksed / depth) * turbulence * sed_accel * density_factor * biomass


def sinking_acceleration(
    esed: float,
    lt_limit: float,
    nutr_limit: float,
    t_corr: float,
    frac_photo: float = 1.0,
) -> float:
    """SedAccel (eq. 71): exponential increase in sinking as photosynthetic
    conditions worsen (Smayda, 1974; Collins and Park, 1989). ``frac_photo``
    is the toxicant effect (eq. 421, chapter 8, out of scope -- defaults to
    1.0)."""
    return math.exp(esed * (1.0 - lt_limit * nutr_limit * t_corr * frac_photo))


# ---------------------------------------------------------------------------
# Washout, eq. (72) -- reuses aquatox.hydraulics.washout_rate
# ---------------------------------------------------------------------------

# Eq. (72), Washout_phytoplankton = Discharge/Volume * Biomass, is exactly
# B2's general washout construct (eq. 17, aquatox.hydraulics.washout_rate) --
# not reimplemented here. It needs no channel geometry: Discharge is the
# site's own DischargeLoad (Environment.get_outflow), available for every
# volume method, lake or stream alike.


# ---------------------------------------------------------------------------
# Periphyton sloughing, eq. (73)-(78)
# ---------------------------------------------------------------------------

_BIOVOL_DIA_COEFF = 2.08e-9
_BIOVOL_FIL_COEFF = 8.57e-9


def biovolume(biomass: float, z_mean: float, filamentous: bool = False) -> float:
    """BioVol (eq. 75), mm3/mm2: constant biomass-to-biovolume ratio per
    growth form (Rosemond, 1993)."""
    coeff = _BIOVOL_FIL_COEFF if filamentous else _BIOVOL_DIA_COEFF
    return biomass / coeff * z_mean


def drag_force(velocity_m_s: float, biovol_value: float, unit_area: float = 1.0, drag_coeff: float = 2.53e-4, rho: float = 1000.0) -> float:
    """DragForce (eq. 74), kg.m/s2: the force current exerts on exposed
    periphyton biomass. ``unit_area`` (mm2) is 1.0 for a unit column of the
    periphyton mat, matching BioVol's own per-mm2 normalisation; ``rho`` is
    water density and ``drag_coeff`` the manual's own calibrated 2.53e-4."""
    return rho * drag_coeff * velocity_m_s ** 2 * (biovol_value * unit_area) ** (2.0 / 3.0) * 1e-6


def suboptimal_senescence(nutr_limit: float, lt_limit: float, t_corr: float) -> float:
    """Suboptimal (eq. 77): how far suboptimal conditions have weakened
    periphyton's attachment, desensitised by the manual's own factor of 20
    and capped at 1.0."""
    return min(1.0, nutr_limit * lt_limit * t_corr * 20.0)


def sloughing_adaptation(velocity_m_s: float, reference_velocity_sq: float = 0.006634) -> float:
    """Adaptation (eq. 78): scales the critical dislodging force to a
    site's own mean velocity relative to Rosemond's (1993) reference
    experimental stream (0.006634 (m/s)^2)."""
    return velocity_m_s ** 2 / reference_velocity_sq


def slough(
    drag_force_value: float,
    suboptimal: float,
    f_crit: float,
    adaptation: float,
    biomass: float,
    frac_sloughed: float,
) -> float:
    """Slough (eq. 76): all-or-nothing loss of a fixed fraction of biomass
    once drag exceeds the (adapted, condition-weakened) critical dislodging
    force -- not a continuous rate."""
    if drag_force_value > suboptimal * f_crit * adaptation:
        return biomass * frac_sloughed
    return 0.0


# ---------------------------------------------------------------------------
# Chlorophyll a, eq. (79)-(80), and the moss variant (manual 4.2 text)
# ---------------------------------------------------------------------------

def chlorophyll_a(phytoplankton: Iterable[Tuple[float, float]], c_to_org: float = 0.526) -> float:
    """ChlA (eq. 79), ug/L: total phytoplankton chlorophyll a from biomass
    and each species' own carbon-to-chlorophyll ratio. ``phytoplankton`` is
    an iterable of (biomass_mg_per_L, c_to_chla) pairs -- c_to_chla default
    45 for cyanobacteria, 28 for other phytoplankton (WASP, Ambrose et al.,
    1991) when a scenario supplies no species-specific value."""
    return sum(biomass * c_to_org / c_to_chla for biomass, c_to_chla in phytoplankton) * 1000.0


def periphyton_chlorophyll(afdw: float) -> float:
    """PeriChlor (eq. 80), mg/m2: from ash-free dry weight (Biggs, 1996;
    Rosemond, 1993)."""
    return afdw * 5.0


def moss_chlorophyll(afdw: float) -> float:
    """MossChlor (manual 4.2 text, no numbered eq.): bryophyte AFDW to
    chlorophyll a, mg/m2 (Stream Bryophyte Group, 1999, p. 160) -- a
    different conversion factor from periphyton's eq. (80)."""
    return afdw * 8.91


# ---------------------------------------------------------------------------
# Residence time and upstream loading, eq. (81)-(83)
# ---------------------------------------------------------------------------
# None of the six bundled scenarios enable this ("TotalLength: 0" in every
# one, the manual's own condition for these equations not applying -- see
# CLAUDE.md 5.21), so nothing here has a live caller; implemented and tested
# standalone against the defining algebra only.

def total_river_length(watershed_km2: float) -> float:
    """TotLength (eq. 81), km: estimated from watershed area (Leopold et
    al., 1964) when a site's own total length is not entered directly."""
    return 1.609 * 1.4 * (watershed_km2 * 0.386) ** 0.6


def upstream_loading(washout_biota: float, tot_length: float, site_length: float) -> float:
    """Loading_upstream (eq. 82): plankton production credited from
    upstream reaches beyond the modelled reach, assumed to share the same
    environmental conditions."""
    return washout_biota - washout_biota / (tot_length / site_length)


def plankton_residence_time(volume: float, discharge: float, tot_length: float, site_length: float) -> float:
    """t_residence (eq. 83), d: how long floating biota effectively spend
    in the total river length, not just the modelled reach."""
    if discharge <= 0:
        return math.inf
    return (volume / discharge) * (tot_length / site_length)


# ---------------------------------------------------------------------------
# Periphyton-phytoplankton link, eq. (84)
# ---------------------------------------------------------------------------
# Not used by any bundled scenario (Skensved, the only one with both plant
# types, has LinkPeriPhyto: FALSE -- CLAUDE.md 5.21); implemented and tested
# standalone.

def sedimentation_to_linked_periphyton(
    sink_phyto: float,
    mass_periphyton_a: float,
    mass_all_linked_peri: float,
) -> float:
    """Sed_PeriphytonA (eq. 84): a linked phytoplankton compartment's
    sinking loss redistributed to periphyton compartments, weighted by
    each one's own mass among all compartments linked to it."""
    if mass_all_linked_peri <= 0:
        return 0.0
    return sink_phyto * mass_periphyton_a / mass_all_linked_peri
