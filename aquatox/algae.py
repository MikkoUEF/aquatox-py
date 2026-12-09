# aquatox/algae.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: animal.inc, plant.inc, State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Wires D1 (aquatox.photosynthesis) and D2 (aquatox.algae_losses) into a
real net growth rate for phytoplankton and periphyton -- manual eq. (34),
(35), (36). Macrophytes (plant type "Macrophytes") are packet D3 and are not
handled here; ``Plant.rate()`` routes them elsewhere.

This is the "next concrete step" CLAUDE.md 5.21 (packet D2) deferred: the
mutual light-extinction problem it worried about turns out not to need a
separate architectural pass. The adaptive solver already evaluates every
state variable's ``rate()`` against the *same* synchronised trial values
per Runge-Kutta stage (``ODESolver._make_rate_fn`` writes every trial value
into every state variable before calling any ``rate()``), so one plant's
``rate()`` can simply read its siblings' current ``.value`` from
``state_vars`` to compute shared self-shading -- exactly the pattern
``aquatox.state._detrital_nutrient_flux`` already uses for cross-compartment
nutrient coupling. No new architecture, just a normal ``state_vars`` query.

Known, deliberate simplifications (real gaps, not guesses -- see CLAUDE.md
5.22 for the evidence behind each):

- Water-column light extinction (eq. 41) includes the DOM and POM terms:
  the two dissolved and the two particulate water detritus compartments
  (CLAUDE.md 5.48), as AQUATOX's source ``TStates.Extinct`` sums them. The
  coefficients (``ECoeffWater``/``ECoeffDOM``/``ECoeffPOM``/``ECoeffSED``)
  are the study's own, from the site record (CLAUDE.md 5.46); Table 7's
  defaults are only a fallback.
- Light climate follows AQUATOX's source, not only the printed manual
  (CLAUDE.md 5.47): ``depth_bottom`` (ZMax / mixing depth / 2 m under ice /
  surface floaters), adaptive light saturation (eq. 49-51) from
  ``Environment.daily_light_history``, and photoperiod with eq. (27)'s 248
  in radians. Not done: the extra self-shading of surface floaters
  concentrated near the top (manual 4.1, after eq. 46).
- Current limitation (eq. 57, periphyton) and periphyton sloughing (eq.
  73-78) both need a real per-scenario current velocity, which B1/B2
  (5.11, 5.13) already found blocked on missing channel geometry for every
  scenario that has periphyton (Skensved only). ``VLimit`` defaults to 1.0;
  periphyton washout is respiration/excretion/mortality only, no sloughing.
- HabitatLimit (eq. 13, stream habitat preference) is not implemented;
  defaults to 1.0 (no reduction).
- Internal nutrients: not used, since every bundled scenario has
  ``Internal_Nutrients: FALSE`` (5.20) -- external nutrient limitation only.
"""
from __future__ import annotations

import math
from typing import List, Tuple, TYPE_CHECKING

from .hydraulics import record_washout as _record_washout
from . import photosynthesis as _ps
from . import algae_losses as _al
from . import macrophytes as _macro
from . import classify as _classify
from . import detrital_formation as _df
from .hydraulics import washout_rate as _washout_rate

if TYPE_CHECKING:
    from .core import Environment
    from .state import Plant, StateVariable

# Table 7 defaults (manual 4.1), used only when a study's site record does
# not write its own ECoeffWater/ECoeffDOM/ECoeffPOM/ECoeffSED. Every bundled
# study does write them (CLAUDE.md 5.46 corrects 5.22's reading that none
# did); Environment carries the file's values.
WATER_EXTINCTION_DEFAULT = 0.02
ECOEFF_DOM_DEFAULT = 0.03
ECOEFF_POM_DEFAULT = 0.12
ECOEFF_SED_DEFAULT = 0.17


def _extinction_coefficients(env: "Environment") -> dict:
    """Eq. (41)'s coefficients: the study's own, else Table 7's defaults."""
    def pick(value, default):
        return default if value is None else value
    return {
        "water_extinction": pick(getattr(env, "water_extinction", None), WATER_EXTINCTION_DEFAULT),
        "ecoeff_dom": pick(getattr(env, "ecoeff_dom", None), ECOEFF_DOM_DEFAULT),
        "ecoeff_pom": pick(getattr(env, "ecoeff_pom", None), ECOEFF_POM_DEFAULT),
        "ecoeff_sed": pick(getattr(env, "ecoeff_sed", None), ECOEFF_SED_DEFAULT),
    }


def nutrient_limits(plant: "Plant", state_vars: List["StateVariable"],
                    env: "Environment | None" = None,
                    corrected: bool | None = None) -> Tuple[float, float, float, float]:
    """(NLimit, PO4Limit, CO2Limit, NutrLimit) of a plant (TPlant.NutrLimit).
    With ``env``, a fixing cyanobacterium (TPlant.IsFixingN: the BlGreens
    slots, by the setup's NFix_UseRatio rule, CLAUDE.md 5.91) has NLimit 1;
    without it, the KN/2 rule by taxonomic type. ``corrected`` (default:
    ``env``'s mode) gives 0 at zero nutrient (packet H13.5)."""
    params = plant.params
    ammonia = _nutrient_value(state_vars, _classify.KIND_AMMONIA) or 0.0
    nitrate = _nutrient_value(state_vars, _classify.KIND_NITRATE) or 0.0
    phosphorus = _nutrient_value(state_vars, _classify.KIND_PHOSPHORUS)
    co2 = _nutrient_value(state_vars, _classify.KIND_CO2)
    nitrogen_available = ammonia + nitrate

    if corrected is None:
        corrected = _modes.is_corrected(env)
    n_limit = 1.0
    if params.kn is not None:
        is_cyanobacteria = (params.taxonomic_type or "").lower().replace(" ", "").replace("-", "") in {
            t.replace(" ", "").replace("-", "") for t in _CYANOBACTERIA_TAXONOMIC_TYPES
        }
        if env is not None:
            _is_fixing_n = _nutrient_cycling._is_fixing_n
            fixing = _is_fixing_n(plant, state_vars, env)
        else:
            fixing = is_cyanobacteria and _ps.nitrogen_fixation_applies(nitrogen_available, params.kn)
        if fixing:
            n_limit = 1.0
        else:
            n_limit = _ps.nutrient_limit(nitrogen_available, params.kn, corrected)
    p_limit = (
        _ps.nutrient_limit(phosphorus, params.kp, corrected)
        if phosphorus is not None and params.kp is not None else 1.0
    )
    c_limit = (
        _ps.co2_limit(co2, params.kco2)
        if co2 is not None and params.kco2 is not None else 1.0
    )
    return n_limit, p_limit, c_limit, _ps.overall_nutrient_limit(p_limit, n_limit, c_limit)


def site_velocity(env: "Environment", t, dt: float, pref_riffle: float, pref_pool: float) -> float:
    """TStates.Velocity (State.inc :422-540), cm/s, unaveraged, for a lake:
    the mean of the segment's inflow and discharge over the cross-section
    Volume / SiteLength, weighted over riffle, run and pool by the habitat
    preference. Streams need channel geometry and give 0 here."""
    if env.site_type == 1 or not env.site_length_km:
        return 0.0
    xsec = env.volume / (env.site_length_km * 1000.0)
    avg_flow = _hy.average_flow(env.seg_inflow(t), env.seg_discharge(t, dt))
    run = max(_hy.run_velocity(avg_flow, xsec), 0.0)
    pct_run = 100.0 - pref_riffle - pref_pool
    return _hy.habitat_weighted_velocity(run, avg_flow, pct_run, pref_riffle, pref_pool)


def check_slough(plant: "Plant", t, dt: float, env: "Environment", lt_limit: float, t_corr: float) -> None:
    """TPlant.CalcSlough (plant.inc :532-627): start a slough event when the
    drag of the day's velocity on the periphyton's biovolume exceeds
    Suboptimal x FCrit x Adaptation, Suboptimal = NutrLimit (of the step's
    start) x LtLimit x TCorr x 20 (at most 1) and, outside streams,
    Adaptation = 0.003^2 / 0.006634. The event keeps SloughLevel =
    State x (1 - PctSloughed/100) until the biomass reaches it
    (``after_step``). CLAUDE.md 5.78."""
    params = plant.params
    if getattr(plant, "slough_event", False):
        return
    f_crit = params.f_crit or 0.0
    if f_crit <= 5e-19 or plant.value <= 0.0:
        return
    suboptimal = min(1.0, getattr(plant, "nutr_lim_step", 1.0) * lt_limit * t_corr * 20.0)
    zmean = env.get_depth()
    diatom = plant.name.startswith("Diatoms")
    biovol = plant.value / (2.08e-9 if diatom else 8.57e-9) * zmean     # mm3/mm2
    daily_vel = site_velocity(env, t, dt, params.pref_riffle or 0.0, params.pref_pool or 0.0) * 0.01
    avg_vel = 0.003   # m/s outside streams ("based on KCap of 200 g/m2")
    adaptation = avg_vel ** 2 / 0.006634
    drag = 1000.0 * 2.53e-4 * daily_vel ** 2 * biovol ** (2.0 / 3.0) * 1e-6
    if adaptation > 0.0 and drag > suboptimal * f_crit * adaptation:
        plant.slough_event = True
        plant.slough_level = plant.value * (1.0 - (params.frac_sloughed or 0.0))


def after_step(state_vars: List["StateVariable"], corrected: bool = False) -> None:
    """TStates.DoThisEveryStep for plants: a slough event ends once the
    biomass is at or below its level (CheckSloughEvent), and NutrLim_Step
    becomes the NutrLimit of the step's end (SetFracKilled_and_Spawned);
    ``corrected`` as in ``nutrient_limits``."""
    from .state import Plant
    for sv in state_vars:
        if not isinstance(sv, Plant) or sv.params is None:
            continue
        if getattr(sv, "slough_event", False) and sv.value <= sv.slough_level:
            sv.slough_event = False
        if sv.params.plant_type != "Phytoplankton" and sv.params.f_crit:
            sv.nutr_lim_step = nutrient_limits(sv, state_vars, corrected=corrected)[3]


def floater_extinction(plant: "Plant", t, env: "Environment", state_vars: List["StateVariable"],
                       temperature: float, wind: float | None) -> float:
    """E of a surface floater's LtLimit (TStates.Extinct with
    IsSurfaceFloater, State.inc :2540-2546): every surface floater shades
    as if held in its own DepthBottom, ECoeffPhyto x State x MeanThick /
    DepthBottom. Only LtLimit's denominator uses it; LtAtTop/LtAtDepth
    keep the plain extinction. CLAUDE.md 5.75."""
    _Plant = _state.Plant

    thick = env.mean_thickness()
    terms: List[Tuple[float, float]] = []
    for sv in state_vars:
        if not isinstance(sv, _Plant) or sv.params is None or sv.params.ecoeff_phyto is None:
            continue
        if sv.params.plant_type == "Periphyton":
            continue
        value = sv.value
        if sv.params.plant_type == "Phytoplankton" and sv.params.surface_floating:
            db = depth_bottom(sv, env, temperature, nutrient_limits(sv, state_vars, env)[3], wind, 0.0)
            if db > 0:
                value = sv.value * thick / db
        terms.append((sv.params.ecoeff_phyto, value))
    inorg_sed = env.inorganic_sediment(t, state_vars)
    dom, part_detr = _water_column_organic_matter(state_vars)
    return _ps.total_light_extinction(
        **_extinction_coefficients(env),
        dom=dom, part_detr=part_detr,
        inorg_sed=inorg_sed or 0.0,
        phyto_extinction=_ps.phyto_self_shading(terms),
    )


def water_column_extinction(plant: "Plant", t, env: "Environment", state_vars: List["StateVariable"]) -> float:
    """Extinct (eq. 41) for the water column this plant sits in. The same
    for every plant of the column: computed once per rate evaluation
    (``Environment.eval_cache``, packet P1.2)."""
    cache = getattr(env, "eval_cache", None)
    if cache is None:
        return _water_column_extinction(plant, t, env, state_vars)
    key = ("water_column_extinction", t, tuple(map(id, state_vars)))
    out = cache.get(key)
    if out is None:
        out = cache[key] = _water_column_extinction(plant, t, env, state_vars)
    return out


def _water_column_extinction(plant: "Plant", t, env: "Environment", state_vars: List["StateVariable"]) -> float:
    own = _extinction_of(plant, t, env, state_vars)
    if getattr(env, "linked_pair", False) and env.link_partner_states is not None and env.well_mixed():
        # Linked and WellMixed: every state's extinction term averaged over the
        # pair, weighted by each segment's DynamicZMean (TStates.Extinct with
        # WeightedAvg, State.inc :2497-2518). Extinct is linear in the
        # states, so this is the weighted mean of both columns' extinction at
        # this segment's coefficients.
        other = _extinction_of(plant, t, env, env.link_partner_states)
        w_this, w_other = env.get_depth(), env.link_partner.get_depth()
        if w_this + w_other > 0:
            return (own * w_this + other * w_other) / (w_this + w_other)
    return own


def _extinction_of(plant: "Plant", t, env: "Environment", state_vars: List["StateVariable"]) -> float:
    inorg_sed = env.inorganic_sediment(t, state_vars)
    dom, part_detr = _water_column_organic_matter(state_vars)
    return _ps.total_light_extinction(
        **_extinction_coefficients(env),
        dom=dom, part_detr=part_detr,
        inorg_sed=inorg_sed or 0.0,
        phyto_extinction=_water_column_phyto_extinction(plant, state_vars),
    )


def depth_bottom(
    plant: "Plant", env: "Environment", temperature: float, nutr_limit: float,
    wind: float | None, extinct: float,
) -> float:
    """DepthBottom of eq. (39), m, as AQUATOX's ``TPlant.DepthBottom``.

    With bathymetry the site's maximum depth (``ZMax``), the mixing depth
    (``MaxEpiThick``, eq. 18) while stratified, else the mean depth.
    Phytoplankton sit in the top 2 m under ice, and healthy (NutrLimit >
    0.25) surface-floating phytoplankton in the top 0.1 m in calm water
    (3 m, a Langmuir cell, in wind). Periphyton and macrophytes are limited
    to the euphotic depth.
    CLAUDE.md 5.47: with this, the optional Finnish study's Windows Lt_LIM is reproduced.
    """
    params = plant.params
    epilimnion = getattr(env, "segment", "epi") == "epi" and getattr(env, "link_vseg", None) != "hypo"
    stratified = env.is_stratified or getattr(env, "linked_pair", False)
    db = env.depth_max if env.use_bathymetry and env.depth_max else env.get_depth()
    if env.use_bathymetry and stratified and env.max_zmix and epilimnion:
        db = env.max_zmix
    if getattr(env, "linked_pair", False):
        # Linked stratified pair (plant.inc :948-956): the hypolimnion's light
        # reaches DepthTop below its own bottom depth; while WellMixed both
        # average the light over the pair (ZMax of the epilimnion segment with
        # bathymetry, else both DynamicZMeans).
        if env.well_mixed():
            if env.use_bathymetry:
                epi = env if getattr(env, "link_vseg", None) == "epi" else env.link_partner
                db = epi.depth_max
            else:
                db = db + env.link_partner.get_depth()
        elif getattr(env, "link_vseg", None) == "hypo":
            db = db + env.depth_top()
    if params.plant_type == "Phytoplankton":
        # Under ice (Windows' "<=" here, plant.inc:961; packet W1's one
        # signal). Corrected mode may set the layer's depth or drop it.
        layer = _ice.algal_depth(env)
        thick = env.mean_thickness() if getattr(env, "linked_pair", False) else env.get_depth()
        if layer is not None and epilimnion and thick > layer \
                and _ice.is_ice(env, temperature, inclusive=True):
            db = layer
        # Only a healthy floater rises: Windows' "else" binds to the wind
        # test, so the 3 m Langmuir cell too needs NutrLimit > 0.25
        # (plant.inc :965-969; CLAUDE.md 5.81).
        if params.surface_floating and db > 1.0 and epilimnion and nutr_limit > 0.25:
            if (wind or 0.0) < 3.0:
                db = 0.1
            elif db > 3.0:
                db = 3.0
    else:
        z_euphotic = 4.605 / extinct if extinct > 0 else db
        if env.use_bathymetry and env.depth_max:
            z_euphotic = min(z_euphotic, env.depth_max)
        db = min(db, z_euphotic)
    return db


def hypolimnion_light_limitation(
    plant: "Plant", t, env: "Environment", light_par: float, photoperiod: float,
    light_sat: float, extinct: float, depth_top: float, depth_bottom: float,
    periphyt_ext: float,
) -> float:
    """LtLimit (eq. 39) for a hypolimnion plant (TPlant.LtAtTop/LtAtDepth
    with DepthTop = MaxEpiThick): the light reaching the thermocline has
    passed through the epilimnion at the epilimnion's own extinction."""
    if depth_bottom - depth_top <= 0.0 or extinct <= 0.0 or light_sat <= 0.0:
        return 1.0
    if getattr(env, "linked_pair", False):
        # Linked: the epilimnion segment's own extinction (plant.inc :857, :898).
        extinct_epi = water_column_extinction(plant, t, env.link_partner, env.link_partner_states)
    else:
        epi = env.other
        extinct_epi = water_column_extinction(plant, t, epi, epi.segment_states)
    if extinct_epi * depth_top > 20.0:
        lt_top = 1.0
    else:
        lt_top = _ps.light_at_top_hypolimnion(light_par, light_sat, extinct_epi, depth_top)
    if extinct * depth_bottom > 20.0:
        lt_depth = 1.0
    else:
        lt_depth = _ps.light_at_depth(
            light_par, light_sat, extinct_epi, depth_top, extinct, depth_bottom - depth_top
        )
    limit = 0.85 * math.e * photoperiod * (lt_depth - lt_top) * periphyt_ext / (
        extinct * (depth_bottom - depth_top)
    )
    if limit > 1.0:
        limit = 1.0
    return 0.0 if limit < _ps.SMALL else limit


def initial_optimum_depth(plant: "Plant", t, env: "Environment", state_vars: List["StateVariable"]) -> float | None:
    """ZOpt (eq. 51) at the start of a run; None without MaxDailyLight or
    an EnteredLightSat."""
    light_sat = plant.params.light_sat
    if not env.max_daily_light or not light_sat:
        return None
    return _ps.z_opt(light_sat, env.max_daily_light, water_column_extinction(plant, t, env, state_vars))


def light_saturation(plant: "Plant", t, env: "Environment", light_raw: float | None, extinct: float) -> float:
    """LightSat for eq. (44)-(45): EnteredLightSat, or with
    ``UseAdaptiveLight`` eq. (49)'s weighted PAR at the optimum depth over
    the last three days, clamped to Min/MaxLightSat (``TPlant.LightSat``).
    Missing history is filled from the more recent day, and a missing
    yesterday from today's light, as the source does. Today's extinction is
    applied to the historical light (``TPlant.PAR_OD``)."""
    params = plant.params
    entered = params.light_sat if params.light_sat else 1.0
    z_opt = getattr(plant, "z_opt", None)
    if not params.use_adaptive_light or z_opt is None:
        return entered
    today = t.toordinal() if hasattr(t, "toordinal") else int(t)
    history = getattr(env, "daily_light_history", {}) or {}
    hist = [None, None, None]
    for n in (1, 2, 3):
        if today - n in history:
            hist[n - 1] = _ps.light_hist(0.5 * history[today - n], extinct, z_opt)
    if hist[0] is None:
        hist[0] = _ps.light_hist(0.5 * (light_raw or 0.0), extinct, z_opt)
    if hist[1] is None:
        hist[1] = hist[0]
    if hist[2] is None:
        hist[2] = hist[1]
    return _ps.light_sat_calc(*hist, min_light_sat=params.min_light_sat, max_light_sat=params.max_light_sat)


_CYANOBACTERIA_TAXONOMIC_TYPES = {"bluegreens", "blue-greens", "blue greens"}


def _nutrient_value(state_vars: List["StateVariable"], kind: str) -> float | None:
    _find_by_kind = _state._find_by_kind

    sv = _find_by_kind(state_vars, kind)
    return sv.value if sv is not None else None


def _water_column_organic_matter(state_vars: List["StateVariable"]) -> Tuple[float, float]:
    """(DOM, POM), mg/L: the dissolved and the particulate water-column
    detritus, refractory plus labile, as eq. (41) weights them."""
    Detritus = _state.Detritus
    dom = pom = 0.0
    for sv in state_vars:
        if isinstance(sv, Detritus) and sv.layer == "water" and sv.value > 0.0:
            if sv.phase == "dissolved":
                dom += sv.value
            elif sv.phase == "particulate":
                pom += sv.value
    return dom, pom


def _water_column_phyto_extinction(plant: "Plant", state_vars: List["StateVariable"]) -> float:
    """PhytoExtinction (eq. 42): every non-periphyton plant with a known
    ECoeffPhyto contributes, including ``plant`` itself."""
    _Plant = _state.Plant

    terms: List[Tuple[float, float]] = []
    for sv in state_vars:
        if not isinstance(sv, _Plant) or sv.params is None:
            continue
        if sv.params.plant_type == "Periphyton":
            continue
        if sv.params.ecoeff_phyto is not None:
            terms.append((sv.params.ecoeff_phyto, sv.value))
    return _ps.phyto_self_shading(terms)


def windows_rate_percent(state: float, terms: dict) -> dict:
    """Rates as Windows writes them with SaveBRates (State.inc:4749-4760):
    each term (g/m3/d, the sign TPlant.Derivative's WriteRates saves it with,
    plant.inc:1334-1378) / State x 100, i.e. percent of biomass per day; 0
    below Tiny."""
    if state < 5e-19:
        return {name: 0.0 for name in terms}
    return {name: value / state * 100.0 for name, value in terms.items()}


def plant_net_rate(
    plant: "Plant", t, dt: float, env: "Environment", state_vars: List["StateVariable"],
    diagnostics: dict | None = None,
) -> float:
    """dBiomass/dt for phytoplankton (eq. 34) or periphyton (eq. 35).

    ``diagnostics``, if given a dict, is filled in with the individual
    growth/loss/limitation terms this function computes -- packet H1's own
    instrumentation for comparing each term against the Windows reference
    term by term (``Simulation.algal_diagnostics_target``). ``None`` (the
    default) skips this entirely; no existing caller's behaviour changes.
    For phytoplankton, ``diagnostics["rates_pct"]`` also holds the rate
    terms under Windows' SaveRate names in Windows' units, percent of
    biomass per day (packet H10): Predation from the food web's rates on
    ``env``, TurbDiff and SinkFromEpi from ``hypolimnion.plant_exchange_terms``.
    """
    _find_driver_value = _state._find_driver_value

    params = plant.params
    temperature = _find_driver_value(state_vars, "temperature")
    if temperature is None or params.q10 is None or params.t_opt is None or params.t_max is None or params.t_ref is None:
        return 0.0

    light_raw = _find_driver_value(state_vars, "light")
    light_par = _ps.par_from_solar(light_raw) if light_raw is not None else 0.0

    n_limit, p_limit, c_limit, nutr_limit = nutrient_limits(plant, state_vars, env)

    # Light (eq. 39) after the nutrients: a surface floater's DepthBottom
    # depends on its nutrient limitation.
    extinct = water_column_extinction(plant, t, env, state_vars)

    is_periphyton = params.plant_type == "Periphyton"
    periphyt_ext = 1.0
    if is_periphyton and params.ecoeff_phyto is not None:
        periphyt_ext = _ps.periphyton_extinction([(params.ecoeff_phyto, plant.value)])

    depth = env.mean_thickness()
    wind = _find_driver_value(state_vars, "wind")
    light_bottom = depth_bottom(plant, env, temperature, nutr_limit, wind, extinct)
    light_sat = light_saturation(plant, t, env, light_raw, extinct)
    photoperiod = env.photoperiod(t)
    if photoperiod is None:
        photoperiod = 1.0
    depth_top = env.depth_top()
    if depth_top > 0.0:
        lt_limit = hypolimnion_light_limitation(
            plant, t, env, light_par, photoperiod, light_sat, extinct,
            depth_top, light_bottom, periphyt_ext,
        )
    else:
        extinct_e = extinct
        if params.surface_floating and params.plant_type == "Phytoplankton":
            extinct_e = floater_extinction(plant, t, env, state_vars, temperature, wind)
        lt_limit = _ps.light_limitation_daily(
            light_par, photoperiod, light_sat, extinct,
            depth_top=0.0, depth_bottom=light_bottom, periphyt_ext=periphyt_ext,
            extinct_denominator=extinct_e,
        )
    lt_limit = max(0.0, min(1.0, lt_limit))

    t_corr = _ps.temp_correction(temperature, params.t_opt, params.t_max, params.q10, params.t_ref)

    v_limit = 1.0  # current velocity blocked -- see module docstring

    frac_littoral = 1.0
    if is_periphyton:
        z_euphotic = 4.605 / extinct
        frac_littoral = env.littoral_fraction(z_euphotic)

    # AggregateFracPhoto and Poisoned: a toxicant's effects (chapter 9,
    # CLAUDE.md 5.82).
    tox = (getattr(env, "tox_effects", None) or {}).get(plant.name)
    frac_photo = tox["frac_photo"] if tox else 1.0
    pprod_limit = _ps.production_limitation(
        lt_limit=lt_limit, nutr_limit=nutr_limit, t_corr=t_corr,
        v_limit=v_limit if is_periphyton else 1.0,
        frac_littoral=frac_littoral, frac_photo=frac_photo,
    )
    p_max = params.p_max or 0.0
    photosynthesis = p_max * pprod_limit * plant.value

    resp20 = params.resp20 if params.resp20 is not None else 0.0
    respiration = _al.dark_respiration(resp20, temperature, plant.value)

    kresp = params.kresp if params.kresp is not None else 0.0
    excretion = _al.photorespiration(kresp, lt_limit, photosynthesis)

    kmort = params.kmort if params.kmort is not None else 0.0
    emort = params.emort if params.emort is not None else 0.0
    excess_t = _al.excess_temperature_mortality(temperature, params.t_max)
    stress = _al.stress_mortality(emort, nutr_limit, lt_limit)
    mortality = _al.algal_mortality(kmort, excess_t, stress, plant.value)
    if tox:
        mortality += tox["poisoned"]

    net = photosynthesis - respiration - excretion - mortality

    if is_periphyton:
        # Loading: the inflow seed in g/m2, times Inflow/SegVol and
        # SurfArea/Volume (TOrganism.CalculateLoad, animal.inc :62-85), as
        # zoobenthos. Without it lake A's periphyton died out
        # (CLAUDE.md 5.70).
        loading = env.areal_inflow_loading(getattr(plant, "loadings", None), t)
        net += loading
        # Sloughing (TPlant.CalcSlough and Derivative, CLAUDE.md 5.78):
        # while a slough event lasts the biomass is driven to half the
        # slough level, State - SloughLevel/2 + dB leaving as detritus.
        check_slough(plant, t, dt, env, lt_limit, t_corr)
        sloughing = 0.0
        if getattr(plant, "slough_event", False):
            predation = (getattr(env, "food_web_rates", None) or {}).get(plant.name, 0.0)
            sloughing = plant.value - plant.slough_level / 2.0 + net + predation
            net -= sloughing
        _df.record_losses(env, plant, "alga", mortality=mortality + sloughing, excretion=excretion,
                          respiration=respiration, photosynthesis=photosynthesis, loading=loading)
        if diagnostics is not None:
            diagnostics.update({
                "Load": loading,
                "biomass": plant.value,
                "Photosyn": photosynthesis,
                "Respir": respiration,
                "Excret": excretion,
                "Other Mort": mortality,
                "Sloughing": sloughing,
                "Lt_LIM": lt_limit,
                "N_LIM": n_limit,
                "PO4_LIM": p_limit,
                "CO2_LIM": c_limit,
                "Temp_LIM": t_corr,
                "Nutr_LIM": nutr_limit,
                "PProd_LIM": pprod_limit,
                "net_growth": net,
            })
        return net

    discharge = env.get_true_discharge(t, dt)

    ksed = params.ksed if params.ksed is not None else 0.0
    esed = params.esed if params.esed is not None else 0.0
    sed_accel = _al.sinking_acceleration(esed, lt_limit, nutr_limit, t_corr, frac_photo)
    # Surface floaters do not sink (TPlant.Sedimentation exits for them).
    sink = 0.0 if params.surface_floating else _al.sinking(
        ksed, depth, env.mean_discharge, discharge, sed_accel, plant.value
    )
    # With the sediment model Decel comes from the layer-1 cohesives'
    # deposition and scour (TPlant.Sedimentation; CLAUDE.md 5.81).
    sed_model = getattr(env, "sed_layers", None)
    if sink and sed_model is not None and env.mean_discharge >= 5e-19 and depth > 0:
        decel = _sl.plant_decel(sed_model, state_vars, env, t)
        sink = ksed / depth * decel * sed_accel * plant.value
    # Without the sediment model, no sinking in wind >= 2.5 m/s over a
    # segment no thicker than 1 m (plant.inc:438-440).
    if sed_model is None and (wind or 0.0) >= 2.5 and depth <= 1.0:
        sink = 0.0
    # SinkToHypo: while split, part of the epilimnion's sinking lands in the
    # hypolimnion's water (aquatox.hypolimnion adds it there); the rest,
    # Sedimentation, reaches the bottom.
    to_hypo = _df.sink_to_hypo(sink, env)
    if to_hypo:
        env.sink_to_hypo[plant.name] = to_hypo
    sedimentation = sink - to_hypo

    seg_volume = env.seg_volume()
    seg_discharge = env.seg_discharge(t, dt)
    washout = _washout_rate(plant.value, seg_discharge, seg_volume) if seg_volume > 0 else 0.0
    _record_washout(env, plant.name, washout)

    # Loading (eq. 34's first term), phytoplankton only: the site's own
    # boundary loading of this alga, e.g. the optional Finnish study's 1e-5 mg/L in every
    # alga's inflow -- the "seed" that lets Windows' populations recover
    # from near-zero (CLAUDE.md 5.44). Periphyton's seed is above.
    loading = env.boundary_loading(getattr(plant, "loadings", None), t)
    _df.record_losses(env, plant, "alga", mortality=mortality, excretion=excretion, sink=sedimentation,
                      respiration=respiration, photosynthesis=photosynthesis, washout=washout,
                      sink_to_hypo=to_hypo, loading=loading)

    if diagnostics is not None:
        predation = -(getattr(env, "food_web_rates", None) or {}).get(plant.name, 0.0)
        plant_exchange_terms = _hypolimnion.plant_exchange_terms
        turb_diff, sink_from_epi = plant_exchange_terms(plant, env)
        washin = 0.0  # linked mode's Washin is not broken out here
        diagnostics["rates_pct"] = windows_rate_percent(plant.value, {
            "Load": loading,
            "Photosyn": photosynthesis,
            "Respir": respiration,
            "Excret": excretion,
            "Other Mort": mortality,
            "Predation": predation,
            "Washout": washout,
            "NetBoundary": loading + washin - washout + turb_diff,
            "Sediment": sedimentation,
            "TurbDiff": turb_diff,
            "SinkToHypo": to_hypo,
            "SinkFromEpi": sink_from_epi,
        })
        diagnostics.update({
            "biomass": plant.value,
            "Photosyn": photosynthesis,
            "Respir": respiration,
            "Excret": excretion,
            "Other Mort": mortality,
            "Sediment": sedimentation,
            "SinkToHypo": to_hypo,
            "Washout": washout,
            "Lt_LIM": lt_limit,
            "N_LIM": n_limit,
            "PO4_LIM": p_limit,
            "CO2_LIM": c_limit,
            "Temp_LIM": t_corr,
            "Nutr_LIM": nutr_limit,
            "PProd_LIM": pprod_limit,
            "Load": loading,
            "net_growth": loading + photosynthesis - respiration - excretion - mortality - sink - washout,
        })

    return loading + net - sink - washout


def macrophyte_net_rate(plant: "Plant", t, dt: float, env: "Environment", state_vars: List["StateVariable"]) -> float:
    """dBiomass/dt for macrophytes (eq. 85), branching on
    ``PlantParams.macrophyte_type`` per Table 5 -- see
    ``aquatox.macrophytes``'s module docstring. Only "benthic" is real in
    any bundled scenario (CLAUDE.md 5.23); the other three branches are
    implemented from the manual's text but unverified against real data.
    """
    from .state import _find_driver_value

    params = plant.params
    temperature = _find_driver_value(state_vars, "temperature")
    if temperature is None or params.q10 is None or params.t_opt is None or params.t_max is None or params.t_ref is None:
        return 0.0

    macrophyte_type = (params.macrophyte_type or "benthic").lower()
    is_free_floating = macrophyte_type == "free-floating"
    is_light_limited = macrophyte_type not in ("rooted-floating", "free-floating")
    is_nutrient_limited = macrophyte_type in ("free-floating", "bryophyte")

    t_corr = _ps.temp_correction(temperature, params.t_opt, params.t_max, params.q10, params.t_ref)

    lt_limit = 1.0
    if is_light_limited:
        light_raw = _find_driver_value(state_vars, "light")
        light_par = _ps.par_from_solar(light_raw) if light_raw is not None else 0.0
        extinct = water_column_extinction(plant, t, env, state_vars)
        light_bottom = depth_bottom(plant, env, temperature, 1.0, None, extinct)
        light_sat = light_saturation(plant, t, env, light_raw, extinct)
        photoperiod = env.photoperiod(t)
        if photoperiod is None:
            photoperiod = 1.0
        lt_limit = _ps.light_limitation_daily(
            light_par, photoperiod, light_sat, extinct, depth_top=0.0, depth_bottom=light_bottom,
        )
        lt_limit = max(0.0, min(1.0, lt_limit))
    else:
        extinct = None

    nutr_limit = 1.0
    if is_nutrient_limited:
        ammonia = _nutrient_value(state_vars, _classify.KIND_AMMONIA) or 0.0
        nitrate = _nutrient_value(state_vars, _classify.KIND_NITRATE) or 0.0
        phosphorus = _nutrient_value(state_vars, _classify.KIND_PHOSPHORUS)
        co2 = _nutrient_value(state_vars, _classify.KIND_CO2)
        corrected = _modes.is_corrected(env)
        n_limit = (
            _ps.nutrient_limit(ammonia + nitrate, params.kn, corrected) if params.kn is not None else 1.0
        )
        p_limit = (
            _ps.nutrient_limit(phosphorus, params.kp, corrected)
            if phosphorus is not None and params.kp is not None else 1.0
        )
        c_limit = (
            _ps.co2_limit(co2, params.kco2)
            if co2 is not None and params.kco2 is not None else 1.0
        )
        nutr_limit = _ps.overall_nutrient_limit(p_limit, n_limit, c_limit)

    frac_littoral = 1.0
    if not is_free_floating:
        if extinct is None:
            extinct = _extinction_coefficients(env)["water_extinction"]
        z_euphotic = 4.605 / extinct
        frac_littoral = env.littoral_fraction(z_euphotic)

    p_max = params.p_max or 0.0
    tox = (getattr(env, "tox_effects", None) or {}).get(plant.name)
    photosynthesis = p_max * lt_limit * t_corr * plant.value * frac_littoral * nutr_limit
    if tox:
        photosynthesis *= tox["frac_photo"]

    resp20 = params.resp20 if params.resp20 is not None else 0.0
    respiration = _al.dark_respiration(resp20, temperature, plant.value)
    kresp = params.kresp if params.kresp is not None else 0.0
    excretion = _al.photorespiration(kresp, lt_limit, photosynthesis)

    kmort = params.kmort if params.kmort is not None else 0.0
    emort = params.emort if params.emort is not None else 0.0
    mortality = _macro.macrophyte_mortality(kmort, emort, t_corr, plant.value)
    if tox:
        mortality += tox["poisoned"]

    # Current velocity is blocked (same missing channel geometry as B1/B2,
    # 5.11/5.13), so breakage (eq. 89) evaluates at velocity 0 and is
    # floored at 0 there for any positive VelMax -- effectively always 0
    # for these six scenarios, not a new gap.
    vel_max = params.macro_vel_max if params.macro_vel_max is not None else 0.0
    brk = _macro.breakage(velocity_cm_s=0.0, vel_max=vel_max, biomass=plant.value)

    net = photosynthesis - respiration - excretion - mortality - brk
    macro_type = (params.macrophyte_type or "").strip().lower()
    group = "bryophyte" if macro_type.startswith("bryo") else "macrophyte"
    _df.record_losses(env, plant, group, mortality=mortality + brk, excretion=excretion,
                      respiration=respiration, photosynthesis=photosynthesis)

    if is_free_floating:
        discharge = env.seg_discharge(t, dt)
        k_cap = params.k_cap if params.k_cap is not None else 0.0
        washout = _macro.free_float_washout(plant.value, k_cap, env.kcap_depth(), discharge, env.seg_volume())
        net -= _record_washout(env, plant.name, washout)

    return net


# Bound once, not per call (packet P1.2, item 3); at the end of the module so
# that circular imports resolve whichever module is loaded first.
from . import hydraulics as _hy  # noqa: E402
from . import ice as _ice  # noqa: E402
from . import modes as _modes  # noqa: E402
from . import hypolimnion as _hypolimnion  # noqa: E402
from . import nutrient_cycling as _nutrient_cycling  # noqa: E402
from . import sediment_layers as _sl  # noqa: E402
from . import state as _state  # noqa: E402
