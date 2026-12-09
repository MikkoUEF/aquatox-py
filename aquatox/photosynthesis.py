# aquatox/photosynthesis.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: global.pas, plant.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Algal growth limitation, manual chapter 4.1 (packet D1).

``Photosynthesis = PMax * PProdLimit * Biomass * HabitatLimit * SaltEffect``
(eq. 36) is not assembled here -- that is D2's job, once losses (respiration,
mortality, sinking, washout) exist too, so a real net growth rate can be
tested rather than a bare, ever-increasing gain term. This module is
``PProdLimit`` (eq. 37-38) and its inputs: light limitation (eq. 39-51,
including adaptive light and Secchi depth), nutrient limitation (eq. 52-56,
both external and the internal-nutrients option), current limitation for
periphyton (eq. 57), and the suboptimal-temperature correction shared by
every biological rate in the manual (eq. 58-63, "TCorr").

Every bundled scenario's own ``PlantRecord`` supplies real ``PMax``, ``KN``,
``KPO4``, ``KCarbon``, ``Q10``, ``TOpt``, ``TMax``, ``TRef`` per organism --
unlike ``ReminRecord``'s ``Q10_NotUsed``/``TRef_NotUsed`` dead-code flags that
blocked eq. 58-63 for nitrification (``aquatox/nitrogen.py``), these are real,
non-placeholder values (see ``aquatox.io_utils.ScenarioIO.parse_plant_params``
and CLAUDE.md 5.20), so TCorr is genuinely usable here, not guessed.
"""
from __future__ import annotations

import math
from typing import Iterable, Tuple

# ---------------------------------------------------------------------------
# Light limitation, eq. (39)-(51)
# ---------------------------------------------------------------------------

EXTINCT_MIN = 5e-19
EXTINCT_MAX = 25.0


def phyto_self_shading(algae: Iterable[Tuple[float, float]]) -> float:
    """PhytoExtinction (eq. 42): sum of EcoeffPhyto * Biomass over algae/macrophytes
    mixed in the water column (not periphyton, which uses eq. 43 instead).
    ``algae`` is an iterable of (ecoeff_phyto, biomass) pairs."""
    return sum(ecoeff * biomass for ecoeff, biomass in algae)


def periphyton_extinction(periphyton: Iterable[Tuple[float, float]]) -> float:
    """PeriPhytExt (eq. 43): extinction from periphyton growing on a fixed
    substrate, so it depends on biomass per unit area, not depth.
    ``periphyton`` is an iterable of (ecoeff_phyto, biomass) pairs."""
    return math.exp(-sum(ecoeff * biomass for ecoeff, biomass in periphyton))


def total_light_extinction(
    water_extinction: float,
    dom: float,
    ecoeff_dom: float,
    part_detr: float,
    ecoeff_pom: float,
    inorg_sed: float,
    ecoeff_sed: float,
    phyto_extinction: float = 0.0,
) -> float:
    """Extinct (eq. 41), clamped to AQUATOX's own stated computational range.

    ``phyto_extinction`` is eq. (42)'s additive term for algae/macrophytes
    mixed in the water column; periphyton's eq. (43) is multiplicative and
    applied separately as ``PeriphytExt`` in the light-limitation equations,
    not folded in here.
    """
    extinct = (
        water_extinction
        + phyto_extinction
        + ecoeff_dom * dom
        + ecoeff_pom * part_detr
        + ecoeff_sed * inorg_sed
    )
    return min(max(extinct, EXTINCT_MIN), EXTINCT_MAX)


def secchi_depth(extinction: float) -> float:
    """Secchi (eq. 48), m."""
    return 1.2 / extinction


def par_from_solar(solar: float) -> float:
    """Light_TimeStep (eq. 47): ~half of incident solar radiation is
    photosynthetically active."""
    return solar * 0.5


def light_at_top(light_timestep: float, light_sat: float, light_corr: float = 1.0) -> float:
    """LtAtTop at the water surface (eq. 45)."""
    return math.exp(-light_timestep / (light_sat * light_corr))


def light_at_top_hypolimnion(
    light_timestep: float,
    light_sat: float,
    extinct_epi: float,
    depth_top: float,
    light_corr: float = 1.0,
) -> float:
    """LtAtTop at the top of the hypolimnion (eq. 46): light first filters
    through the epilimnion (``extinct_epi``, ``depth_top`` = epilimnion depth)
    before reaching the layer's own top.

    This is Steele's light-response curve (Di Toro et al., 1971) applied to
    Beer-Lambert-attenuated light -- two *nested* exponentials, not a sum of
    exponents: the depth attenuation multiplies the light/LightSat ratio
    *inside* the outer response exponential, which is what gives the curve
    its photoinhibition hump at high light (Figure 52) rather than a plain
    monotonic rise. Reading it as ``exp(a)*exp(b)`` (additive in one
    exponent) cannot reproduce that hump -- checked against Figure 52 by
    ``tests/test_photosynthesis.py``.
    """
    depth_factor = math.exp(-extinct_epi * depth_top)
    return math.exp(-(light_timestep / (light_sat * light_corr)) * depth_factor)


def light_at_depth(
    light_timestep: float,
    light_sat: float,
    extinct_epi: float,
    depth_top: float,
    extinct_vseg: float,
    depth_bottom: float,
    light_corr: float = 1.0,
) -> float:
    """LtAtDepth (eq. 44): light limitation at the bottom of the segment
    being computed. For an unstratified system, or the epilimnion itself,
    ``depth_top`` is 0 (nothing above it) and ``extinct_vseg`` equals
    ``extinct_epi``, matching eq. (39)/(40)'s direct use of a single
    ``Extinct``/``Depth`` pair. See ``light_at_top_hypolimnion`` for why the
    depth attenuation is nested inside the response exponential rather than
    summed with it."""
    depth_factor = math.exp(-extinct_epi * depth_top) * math.exp(-extinct_vseg * depth_bottom)
    return math.exp(-(light_timestep / (light_sat * light_corr)) * depth_factor)


def light_limitation_daily(
    light_timestep: float,
    photoperiod: float,
    light_sat: float,
    extinct: float,
    depth_top: float,
    depth_bottom: float,
    light_corr: float = 1.0,
    periphyt_ext: float = 1.0,
    extinct_denominator: float | None = None,
) -> float:
    """LtLimit_Daily (eq. 39). The 0.85 correction offsets eq. (39)'s own
    15% overestimate of the cumulative 24-hour effect (Kremer and Nixon,
    1978) -- not applied to the hourly form, eq. (40).
    ``extinct_denominator`` is the source's separate E for the
    denominator (a surface floater's, CLAUDE.md 5.75); default ``extinct``."""
    lt_at_top = light_at_top(light_timestep, light_sat, light_corr)
    lt_at_depth = light_at_depth(
        light_timestep, light_sat, extinct, depth_top, extinct, depth_bottom, light_corr
    )
    e = extinct if extinct_denominator is None else extinct_denominator
    return 0.85 * math.e * photoperiod * (lt_at_depth - lt_at_top) * periphyt_ext / (
        e * (depth_bottom - depth_top)
    )


def light_limitation_hourly(
    light_timestep: float,
    light_sat: float,
    extinct: float,
    depth_top: float,
    depth_bottom: float,
    light_corr: float = 1.0,
    periphyt_ext: float = 1.0,
) -> float:
    """LtLimit_Hourly (eq. 40): no photoperiod or 0.85 correction -- both
    are daily-timestep artefacts (see the module-level equation 39 note)."""
    lt_at_top = light_at_top(light_timestep, light_sat, light_corr)
    lt_at_depth = light_at_depth(
        light_timestep, light_sat, extinct, depth_top, extinct, depth_bottom, light_corr
    )
    return math.e * (lt_at_depth - lt_at_top) * periphyt_ext / (extinct * (depth_bottom - depth_top))


def z_opt(light_sat: float, max_daily_light: float, extinct_init_cond: float) -> float:
    """ZOpt_Plant (eq. 51): optimum depth for a plant's growth, approximated
    once at the start of the simulation. 0.1 m (towards the top of the
    water column) when the plant saturates at or above the brightest day,
    as AQUATOX's ``SetStateToInitConds`` does."""
    if light_sat >= max_daily_light:
        return 0.1
    return math.log(light_sat / max_daily_light) / (-extinct_init_cond)


def light_hist(par: float, extinct: float, z_opt_plant: float) -> float:
    """LightHist_n (eq. 50): PAR at a plant's optimum depth, n days back."""
    return par * math.exp(-extinct * z_opt_plant)


def light_sat_calc(
    light_hist_1: float,
    light_hist_2: float,
    light_hist_3: float,
    min_light_sat: float | None = None,
    max_light_sat: float | None = None,
) -> float:
    """LightSatCalc (eq. 49): adaptive light saturation, a weighted average
    of the last three days' light at the plant's optimum depth, clamped to
    the plant's own user-entered min/max (``PlantRecord``'s
    ``MinLightSat``/``MaxLightSat``)."""
    value = 0.7 * light_hist_1 + 0.2 * light_hist_2 + 0.1 * light_hist_3
    if max_light_sat is not None:
        value = min(value, max_light_sat)
    if min_light_sat is not None:
        value = max(value, min_light_sat)
    return value


# ---------------------------------------------------------------------------
# Nutrient limitation, eq. (52)-(56) and the internal-nutrients option, eq. (55b)-(55g)
# ---------------------------------------------------------------------------

def nutrient_limit(concentration: float, half_sat: float, corrected: bool = False) -> float:
    """Michaelis-Menten saturation kinetics (eq. 52-54): PLimit, NLimit or
    CLimit, all the same formula against a different nutrient/half-saturation
    pair.

    Clamped to [0, 1]: the manual's own Figure 57 shows this ratio only
    ever in that range, which holds algebraically for any non-negative
    ``concentration`` -- it is only a real scenario's *negative* available
    nutrient (an accepted, documented gap in this project's still-partial
    nutrient mass balance, CLAUDE.md 5.18) that can drive it far outside
    [0, 1] or near a pole at ``concentration = -half_sat``, which crashed
    ``sinking_acceleration``'s eq. (71) with an OverflowError on real Lake
    Jesup data before this clamp (CLAUDE.md 5.22). A negative available
    nutrient is treated as fully limiting (0.0, not "supernormally
    abundant"), consistent with ``aquatox.nitrogen.denitrification_rate``
    flooring a negative rate at zero for the same kind of out-of-domain
    input.

    ``corrected`` (Corrected mode, packet H13.5): no nutrient, no growth --
    0 at a concentration of 0 even when the half-saturation is 0, where
    AQUATOX gives 1 (plant.inc :1079-1080, TPlant.PO4Limit's ``If (P +
    KPO4) = 0 then PLimit := 1.0``, and NLimit's like it; manual eq. 52-54
    have no such case). The same for N.
    """
    if corrected and concentration <= 0:
        return 0.0
    denominator = concentration + half_sat
    # TPlant.PO4Limit / NLimit (AQUATOX 3.2 plant.inc): a zero sum gives 1,
    # so a half-saturation of 0 never limits; below Small the limit is 0.
    # CLAUDE.md 5.66.
    if denominator == 0:
        return 1.0
    limit = concentration / denominator
    if limit < SMALL:
        return 0.0
    return min(1.0, limit)


#: Windows' Small (global.pas).
SMALL = 1.0e-6


def co2_limit(co2: float, k_carbon: float, c2co2: float = 0.27) -> float:
    """TPlant.CO2Limit: 0 when CO2 is below Small, else Michaelis-Menten on
    its carbon (C2CO2 = 0.27)."""
    if co2 < SMALL:
        return 0.0
    carbon = c2co2 * co2
    return carbon / (carbon + k_carbon) if carbon + k_carbon else 1.0


def carbon_from_co2(co2: float, c2co2: float = 0.27) -> float:
    """Carbon (eq. 55): CO2 -> its carbon content, for CLimit."""
    return c2co2 * co2


def nitrogen_fixation_applies(nitrogen: float, kn: float) -> bool:
    """Cyanobacteria's facultative nitrogen fixation (manual 4.1, "Nutrient
    Limitation"): triggers when external nitrogen falls below half of KN,
    making NLimit = 1.0 regardless of the Michaelis-Menten value."""
    return nitrogen < 0.5 * kn


def overall_nutrient_limit(p_limit: float, n_limit: float, c_limit: float) -> float:
    """NutrLimit (eq. 56): the single most limiting nutrient, not a product
    -- the manual's own stated, evidence-based choice among modelling
    conventions (laboratory single-species studies), not this project's."""
    return min(p_limit, n_limit, c_limit)


def nutrient_limit_internal(min_ratio: float, ratio: float) -> float:
    """Internal-nutrients NLimit/PLimit (eq. 55b): 1 - Min_Ratio/Ratio.
    Not wired live -- see the module docstring and CLAUDE.md 5.20: every
    bundled scenario has ``Internal_Nutrients: FALSE``."""
    return 1.0 - min_ratio / ratio


def phyto_up_n(
    max_n_uptake: float,
    biomass: float,
    ammonia: float,
    nitrate: float,
    n_half_sat: float,
    n_half_sat_internal: float,
    n_ratio: float,
    min_n_ratio: float,
    fixing: bool = False,
) -> float:
    """PhytoUpN (eq. 55e, or 55f when nitrogen-fixing): internal-nutrients
    uptake of nitrogen. Not wired live -- see ``nutrient_limit_internal``."""
    if fixing:
        return max_n_uptake * biomass * 1e3
    available = ammonia + nitrate
    return (
        max_n_uptake
        * biomass
        * 1e3
        * (available / (n_half_sat + available))
        * (n_half_sat_internal / (n_half_sat_internal + (n_ratio - min_n_ratio)))
    )


def phyto_up_p(
    max_p_uptake: float,
    biomass: float,
    soluble_p: float,
    p_half_sat: float,
    p_half_sat_internal: float,
    p_ratio: float,
    min_p_ratio: float,
) -> float:
    """PhytoUpP (eq. 55g): internal-nutrients uptake of phosphorus. Not
    wired live -- see ``nutrient_limit_internal``."""
    return (
        max_p_uptake
        * biomass
        * 1e3
        * (soluble_p / (p_half_sat + soluble_p))
        * (p_half_sat_internal / (p_half_sat_internal + (p_ratio - min_p_ratio)))
    )


# ---------------------------------------------------------------------------
# Current limitation, eq. (57)
# ---------------------------------------------------------------------------

def current_limitation(velocity_cm_s: float, red_still_water: float, vel_coeff: float = 0.057) -> float:
    """VLimit (eq. 57): periphyton's photosynthesis response to current
    velocity -- ``RedStillWater`` at zero flow, rising asymptotically to 1
    (never a true enhancement above the calibrated PMax, hence the min()).

    The manual's own description list for eq. (57) says ``Velocity`` is
    "converted to m/s", but Figure 58's plotted curve (RedStillWater~0.2
    rising to ~1.0 by 60-80 on the x-axis) only reproduces with ``Velocity``
    in **cm/s** against ``VelCoeff = 0.057`` -- in m/s the curve would need
    a physically absurd tens-of-m/s flow to saturate. ``run_velocity`` (eq.
    15, ``aquatox.hydraulics``) already produces cm/s, confirming this is
    the manual's own native unit for these formulas, and that the eq. (57)
    text is the inconsistent one -- resolved by the figure and by B2's
    prior work, not guessed (CLAUDE.md 5.20)."""
    return min(1.0, red_still_water + vel_coeff * velocity_cm_s / (1.0 + vel_coeff * velocity_cm_s))


# ---------------------------------------------------------------------------
# Suboptimal-temperature adjustment, eq. (58)-(63) ("TCorr")
# ---------------------------------------------------------------------------

def acclimation(temperature: float, t_ref: float, xm: float = 2.0, kt: float = 0.5) -> float:
    """Acclimation (eq. 59): signed by whether ``temperature`` is above or
    below ``TRef``, the temperature below which there is no acclimation."""
    magnitude = xm * (1.0 - math.exp(-kt * abs(temperature - t_ref)))
    return magnitude if temperature >= t_ref else -magnitude


def temp_correction(
    temperature: float,
    t_opt: float,
    t_max: float,
    q10: float,
    t_ref: float,
    xm: float = 2.0,
    kt: float = 0.5,
) -> float:
    """TCorr (eq. 58, 60-63): the Stroganov/O'Neill nonlinear, acclimated
    temperature-response used for every biological process rate in the
    manual except decomposition and plant respiration (which use eq. 157
    instead -- see ``aquatox.remineralization.temperature_correction``).

    Returns 0.0 once ``temperature`` reaches or exceeds ``TMax + Acclimation``
    (the process stops), per the manual's own stated rule. A Q10 <= 1
    (Northern Pike, 0.59) is replaced by 2.0, as AQUATOX's source does
    (TStates.TCorr); 5.24 had returned 0.0 there, which stopped the pike
    from eating (CLAUDE.md 5.51).
    """
    if q10 <= 1.0:
        # TStates.TCorr: "if Q10 <= 1.0 then Q10 := 2.0" (CLAUDE.md 5.51).
        q10 = 2.0
    accl = acclimation(temperature, t_ref, xm, kt)
    t_max_accl = t_max + accl
    t_opt_accl = t_opt + accl
    if t_max_accl <= t_opt_accl:
        t_max_accl = t_opt_accl + 1e-20
    vt = (t_max_accl - temperature) / (t_max_accl - t_opt_accl)
    if vt < 0:
        return 0.0
    wt = math.log(q10) * (t_max_accl - t_opt_accl)
    yt = math.log(q10) * (t_max_accl - t_opt_accl + 2.0)
    sqrt_arg = 1.0 + 40.0 / yt if yt != 0 else -1.0
    if sqrt_arg < 0:
        return 0.0
    xt = wt ** 2 * (1.0 + math.sqrt(sqrt_arg)) ** 2 / 400.0
    return vt ** xt * math.exp(xt * (1.0 - vt))


# ---------------------------------------------------------------------------
# Composite: PProdLimit, eq. (37)-(38)
# ---------------------------------------------------------------------------

def production_limitation(
    lt_limit: float,
    nutr_limit: float,
    t_corr: float,
    v_limit: float = 1.0,
    frac_littoral: float = 1.0,
    surf_area_conv: float = 0.0,
    biomass_macro: float = 0.0,
    frac_photo: float = 1.0,
) -> float:
    """PProdLimit for phytoplankton (eq. 37) when ``v_limit``/substrate
    terms are left at their defaults; for periphyton (eq. 38) with the
    substrate (littoral + macrophyte surface) term included. ``frac_photo``
    is the toxicant-effect reduction factor (eq. 421, chapter 8/9, out of
    scope -- defaults to 1.0, no toxicant effect). HabitatLimit (eq. 13,
    streams only) and SaltEffect are eq. (36)'s own terms, multiplied in by
    the caller alongside PMax and Biomass, not this function's job -- see
    the module docstring."""
    substrate = frac_littoral + surf_area_conv * biomass_macro
    return lt_limit * nutr_limit * v_limit * t_corr * frac_photo * substrate
