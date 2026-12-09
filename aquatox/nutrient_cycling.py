# aquatox/nutrient_cycling.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: reminerl.inc, State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Ammonia, nitrate and phosphate as AQUATOX's own source computes them
(reminerl.inc: TNH4Obj/TNO3Obj/TPO4Obj.Derivative, TRemineralize.
CalculateLoad, Remineralization, Assimilation; State.inc Check_Nutrient_IC).
CLAUDE.md 5.50.

    dNH4/dt = Load + Remin - Nitrif - Assim_NH4 - Washout
    dNO3/dt = Load + Nitrif - Denitrif - Assim_NO3 - Washout
    dPO4/dt = Load + Remin - Assim - Washout

``Remin`` is detrital decomposition and colonization
(``state._detrital_nutrient_flux``) plus what organisms release: their
respiration's whole nutrient content, and the difference between their own
N/P content and that of the detritus their mortality, excretion, sinking and
defecation become. ``Assim`` is each plant's photosynthesis times its N or P
content. Both depend on every organism's rates in the same evaluation, so the
solver adds them after all ``rate()`` calls (``biota_rates``), from the
losses organisms record in ``Environment.organism_losses``.

Not done: sorption of phosphate to calcite (C6), gamete loss, periphyton
scour, internal nutrients (no bundled study uses them), estuary loadings.
"""
from __future__ import annotations

from typing import Dict, List, Optional, TYPE_CHECKING

from .hydraulics import record_washout as _record_washout
from . import classify as _classify
from . import detrital_formation as _df
from . import loadings as _ld
from . import nitrogen as _nitrogen
from . import photosynthesis as _ps
from . import remineralization as _remin

if TYPE_CHECKING:
    from .core import Environment
    from .state import StateVariable

# TRemineralize.Assimilation: NH4/NO3 weighting of the preference.
N2NO3 = 0.23
N2NH4 = 0.78
# TRemineralize.CalculateLoad: ammonia's share of dissolved inorganic N in
# a Total-N loading.
INFL_NH3_IN_DIN = 0.12
PS_NH3_IN_DIN = 0.15
NPS_NH3_IN_DIN = 0.12


def _find(state_vars, kind):
    for sv in state_vars:
        structure = getattr(sv, "structure", None)
        if structure is not None and structure.kind == kind:
            return sv
    return None


_STATE = None


def organism_ratio(sv, env: "Environment", nutrient: str) -> Optional[float]:
    """N or P per unit organic matter of a plant, animal or detritus pool."""
    global _STATE
    if _STATE is None:
        # Imported on first use (state imports this module); called
        # millions of times per run, so not re-imported each call.
        from . import state as _STATE
    if isinstance(sv, _STATE.Detritus):
        return _STATE._nutrient_to_organic(sv, env, nutrient)
    params = getattr(sv, "params", None)
    if params is None:
        return None
    return params.n2org if nutrient == "N" else params.p2org


def routed(env: "Environment", org, process: str, fractions, pools):
    """Where ``org``'s ``process`` (mortality, excretion, gamete, sink) sends
    its organic matter: AQUATOX's ``fractions`` in Aquatox mode; in Corrected
    mode routed to the poorer pools as far as the organism's own N and P fall
    short (``corrected.route``, packet H13.2). Once per evaluation, so
    detrital formation and the nutrient terms use the same split."""
    if not _modes.is_corrected(env):
        return fractions
    cache = getattr(env, "eval_cache", None)
    key = ("h13_route", id(org), process)
    if cache is not None and key in cache:
        return cache[key]
    source = {n: organism_ratio(org, env, n) for n in ("N", "P")}
    out = _corrected.route(fractions, pools, source, lambda sv, n: organism_ratio(sv, env, n))
    if cache is not None:
        cache[key] = out
    return out


# ---------------------------------------------------------------------------
# Nitrification, denitrification (TNH4Obj.Nitrification, TNO3Obj.Denitrification)
# ---------------------------------------------------------------------------

def nitrification(ammonia: float, oxygen: Optional[float], temp: float, ph: float,
                  k_nitri: Optional[float]) -> float:
    """``KNitri * O2/(0.5+O2) * TCorr(2,10,30,60) * pHCorr(7,9) * NH4``."""
    if not k_nitri or ammonia <= 0:
        return 0.0
    do_corr = oxygen / (0.5 + oxygen) if oxygen is not None else 1.0
    t_corr = _ps.temp_correction(temp, 30.0, 60.0, 2.0, 10.0)
    return _nitrogen.nitrification_rate(ammonia, k_nitri, do_corr, t_corr, _remin.ph_correction(ph, 7.0, 9.0))


def denitrification(nitrate: float, oxygen: Optional[float], temp: float, ph: float,
                    k_denitri: Optional[float]) -> float:
    """``KDenitri_Wat * (1 - O2/(0.5+O2)) * TCorr(2,10,30,60) * pHCorr(5,9) * NO3``."""
    if not k_denitri or nitrate <= 0:
        return 0.0
    do_corr = oxygen / (0.5 + oxygen) if oxygen is not None else 1.0
    t_corr = _ps.temp_correction(temp, 30.0, 60.0, 2.0, 10.0)
    return _nitrogen.denitrification_rate(nitrate, k_denitri, do_corr, t_corr, _remin.ph_correction(ph, 5.0, 9.0))


# ---------------------------------------------------------------------------
# Loading (TRemineralize.CalculateLoad)
# ---------------------------------------------------------------------------

def _water_detritus(state_vars):
    Detritus = _state.Detritus
    return [sv for sv in state_vars if isinstance(sv, Detritus) and sv.layer == "water"]


def _phytoplankton(state_vars):
    Plant = _state.Plant
    return [
        sv for sv in state_vars
        if isinstance(sv, Plant) and sv.params is not None and sv.params.plant_type == "Phytoplankton"
    ]


def _organic_inflow(nutrient: str, t, env, state_vars) -> float:
    """N or P entering with the inflow as detritus and phytoplankton, mg/L/d
    (TotNutrient_Dynamic_Inflow)."""
    total = 0.0
    for detr in _water_detritus(state_vars):
        ratio = organism_ratio(detr, env, nutrient) or 0.0
        total += env.water_detritus_slot_loading(detr, _ld.SLOT_INFLOW, t) * ratio
    inflow = env.seg_inflow(t)
    volume = env.seg_volume()
    for plant in _phytoplankton(state_vars):
        loadings = getattr(plant, "loadings", None)
        ratio = organism_ratio(plant, env, nutrient) or 0.0
        if loadings is None or volume <= 0:
            continue
        total += env._loading_slot_value(loadings.inflow, t) * inflow / volume * ratio
    return total


def _organic_alt(nutrient: str, slot: str, t, env, state_vars) -> float:
    """N or P entering as detritus through one point/nonpoint slot, mg/L/d
    (TotNutrient_Alt_Ldg)."""
    total = 0.0
    for detr in _water_detritus(state_vars):
        ratio = organism_ratio(detr, env, nutrient) or 0.0
        total += env.water_detritus_slot_loading(detr, slot, t) * ratio
    return total


def nutrient_loading(sv, t, env: "Environment", state_vars: List["StateVariable"]) -> float:
    """Loading of ammonia, nitrate or phosphate, mg/L/d.

    With the Total-N (Total-P) flags a slot's loading is total nutrient:
    nitrate's record carries it for both nitrogen forms, the organic N or P
    arriving as detritus (and, in the inflow, phytoplankton) is subtracted,
    and the rest is split 12 % ammonia (15 % for point sources) / the rest
    nitrate. Phosphate loadings are multiplied by FracAvail."""
    Ammonia = _state.Ammonia
    Phosphorus = _state.Phosphorus
    record = getattr(sv, "loadings", None)
    volume = env.seg_volume()
    if record is None or record.no_user_load or volume <= 0:
        return 0.0
    nitrate_sv = _find(state_vars, _classify.KIND_NITRATE)
    is_ammonia = isinstance(sv, Ammonia)
    is_phosphate = isinstance(sv, Phosphorus)
    nutrient = "P" if is_phosphate else "N"
    flags = getattr(sv if is_phosphate else nitrate_sv, "nutrient_flags", None)
    total_inflow = bool(flags and flags.inflow)
    inflow = env.seg_inflow(t)

    # Inflow slot.
    source = nitrate_sv if (is_ammonia and total_inflow and nitrate_sv is not None) else sv
    load = env._loading_slot_value(source.loadings.inflow, t) * inflow / volume
    if total_inflow:
        organic = _organic_inflow(nutrient, t, env, state_vars)
        if is_phosphate and getattr(env, "p_ledger", None) is not None:
            _p_ledger.note_inflow_excess(env, max(organic - load, 0.0))
        load = max(load - organic, 0.0)
        if not is_phosphate:
            load *= INFL_NH3_IN_DIN if is_ammonia else 1.0 - INFL_NH3_IN_DIN
    if is_phosphate:
        frac = flags.frac_avail if flags and flags.frac_avail is not None else 1.0
        load *= frac

    # Point source, direct precipitation, nonpoint source.
    alt_slots = (_ld.SLOT_POINT_SOURCE, _ld.SLOT_DIRECT_PRECIP, _ld.SLOT_NONPOINT_SOURCE)
    if not env.receives_direct_loads() or getattr(env, "linked_pair", False) and env.drops_direct_nutrient_loads():
        alt_slots = ()
    for i, slot in enumerate(alt_slots):
        total_slot = bool(flags) and (
            (slot == _ld.SLOT_POINT_SOURCE and flags.point_source)
            or (slot == _ld.SLOT_NONPOINT_SOURCE and flags.nonpoint_source)
        )
        source = nitrate_sv if (is_ammonia and total_slot and nitrate_sv is not None) else sv
        add = env._loading_slot_value(source.loadings.slot(slot), t) / volume
        if slot == _ld.SLOT_DIRECT_PRECIP:
            add *= env.area or 0.0
        if total_slot:
            add = max(add - _organic_alt(nutrient, slot, t, env, state_vars), 0.0)
            if not is_phosphate:
                share = PS_NH3_IN_DIN if slot == _ld.SLOT_POINT_SOURCE else NPS_NH3_IN_DIN
                add *= share if is_ammonia else 1.0 - share
        if is_phosphate and flags and len(flags.alt_frac_avail) > i:
            add *= flags.alt_frac_avail[i]
        load += add
    return load


def washout(sv, t, dt: float, env: "Environment") -> float:
    """TStateVariable.Washout: Discharge[VSeg]/SegVol x State."""
    volume = env.seg_volume()
    if volume <= 0:
        return 0.0
    discharge = env.seg_discharge(t, dt)
    return _record_washout(env, sv.name, discharge * sv.value / volume if discharge > 0 else 0.0)


# ---------------------------------------------------------------------------
# Initial conditions entered as Total N / Total P (Check_Nutrient_IC)
# ---------------------------------------------------------------------------

def apply_total_nutrient_ic(env: "Environment", state_vars: List["StateVariable"]) -> None:
    """Nitrate (phosphate) entered as total nutrient: subtract the N (P) in
    the water detritus and phytoplankton; ammonia is then 0."""
    for kind, nutrient in ((_classify.KIND_NITRATE, "N"), (_classify.KIND_PHOSPHORUS, "P")):
        sv = _find(state_vars, kind)
        flags = getattr(sv, "nutrient_flags", None) if sv is not None else None
        if not (flags and flags.initial_condition):
            continue
        dissolved = sv.value
        for detr in _water_detritus(state_vars):
            if detr.value > 0:
                dissolved -= detr.value * (organism_ratio(detr, env, nutrient) or 0.0)
        for plant in _phytoplankton(state_vars):
            dissolved -= plant.value * (organism_ratio(plant, env, nutrient) or 0.0)
        sv.value = max(dissolved, 0.0)
        if nutrient == "N":
            ammonia = _find(state_vars, _classify.KIND_AMMONIA)
            if ammonia is not None:
                ammonia.value = 0.0


# ---------------------------------------------------------------------------
# Assimilation and release by organisms (TRemineralize.Assimilation,
# Remineralization), routed after every rate() like detrital formation
# ---------------------------------------------------------------------------

def _is_fixing_n(plant, state_vars, env) -> bool:
    """TPlant.IsFixingN for external nutrients: cyanobacteria fix N when
    NO3+NH4 < KN/2, or with NFix_UseRatio when (NO3+NH4)/PO4 < NtoPRatio."""
    if not plant.name.startswith("Cyanobacteria"):
        return False
    ammonia = _find(state_vars, _classify.KIND_AMMONIA)
    nitrate = _find(state_vars, _classify.KIND_NITRATE)
    nitrogen = (ammonia.value if ammonia else 0.0) + (nitrate.value if nitrate else 0.0)
    setup = getattr(env, "setup", None)
    if setup is not None and setup.flags.get("NFix_UseRatio", False):
        phosphate = _find(state_vars, _classify.KIND_PHOSPHORUS)
        inorg_p = phosphate.value if phosphate else 0.0
        if inorg_p <= 1e-30:
            return False
        return nitrogen / inorg_p < setup.numbers.get("NtoPRatio", 7.0)
    kn = plant.params.kn if plant.params is not None and plant.params.kn is not None else 0.0
    return nitrogen < 0.5 * kn


def _assimilates(plant) -> bool:
    """Algae, bryophytes and free-floating macrophytes take nutrients from
    the water; rooted macrophytes from the sediment."""
    params = plant.params
    if params is None:
        return False
    if params.plant_type in ("Phytoplankton", "Periphyton"):
        return True
    macro = (params.macrophyte_type or "").strip().lower()
    return macro.startswith("bryo") or macro.startswith("free")


def _df_def_fraction(kind: str) -> float:
    DEF2_SED_LAB_DETR = _foodweb.DEF2_SED_LAB_DETR
    return DEF2_SED_LAB_DETR if kind == "labile" else 1.0 - DEF2_SED_LAB_DETR


def _dest_ratio(fractions: Dict[tuple, float], water: Dict[tuple, object], env, nutrient) -> float:
    return sum(
        fraction * (organism_ratio(water[key], env, nutrient) or 0.0)
        for key, fraction in fractions.items() if key in water
    )


def biota_rates(state_vars: List["StateVariable"], env: "Environment",
                p_terms: Optional[Dict[str, float]] = None,
                n_terms: Optional[Dict[str, float]] = None,
                uptake: Optional[list] = None) -> Dict[str, float]:
    """Assimilation and organism-driven remineralization of ammonia,
    nitrate and phosphate for one evaluation, mg/L/d. ``p_terms``, when a
    dict, receives phosphate's terms by organism and path (packet H12's
    audit), ``n_terms`` those of dissolved inorganic N (packet H13's
    inventory); the rates are the same. ``uptake``, when a list, receives
    (plant, photosynthesis, {"P", "NH4", "NO3": uptake}) of each assimilating
    plant, for Corrected mode's availability guard (packet H13.4)."""
    Animal = _state.Animal
    Detritus = _state.Detritus
    Plant = _state.Plant

    ammonia = _find(state_vars, _classify.KIND_AMMONIA)
    nitrate = _find(state_vars, _classify.KIND_NITRATE)
    phosphate = _find(state_vars, _classify.KIND_PHOSPHORUS)
    losses = getattr(env, "organism_losses", None) or {}
    if not losses or (ammonia is None and nitrate is None and phosphate is None):
        return {}

    water = {
        (sv.type, sv.phase): sv for sv in state_vars
        if isinstance(sv, Detritus) and sv.layer == "water" and sv.phase is not None
    }
    sediment = {sv.type: sv for sv in state_vars if isinstance(sv, Detritus) and sv.layer == "sediment"}
    food_web = getattr(env, "food_web", None)

    # The destination pools' N/P ratios do not change within one
    # evaluation: each (fractions, nutrient) sum once, in the same order.
    dest_cache: Dict[tuple, float] = {}

    def dest_ratio(fractions, nutrient) -> float:
        key = (id(fractions), nutrient)
        value = dest_cache.get(key)
        if value is None:
            value = dest_cache[key] = _dest_ratio(fractions, water, env, nutrient)
        return value

    remin = {"N": 0.0, "P": 0.0}
    assim_p = 0.0
    nh4_pref_terms = []
    corrected = _modes.is_corrected(env)
    faeces_of = food_web.last_faeces if corrected and food_web is not None else {}

    sva = (ammonia.value if ammonia else 0.0) * N2NH4
    svn = (nitrate.value if nitrate else 0.0) * N2NO3

    for rec in losses.values():
        org = rec.get("organism")
        if org is None:
            continue
        group = rec["group"]
        if corrected:
            # Packet H13.2: each destination split routed so the organism's
            # own N and P cover it (``routed``; detrital formation the same).
            excr_f = routed(env, org, "excretion", _df.EXCR_TO_DISS_DETR[group], water)
            mort_f = routed(env, org, "mortality", _df.MORT_TO_DETR[group], water)
            gam_f = routed(env, org, "gamete", _df.GAMETE_TO_DETR, water) if rec.get("gamete") else None
            sink_f = (routed(env, org, "sink", _df.PLANT_SINK_TO_DETR, sediment)
                      if rec["sink"] and sediment else None)
        for nutrient in ("N", "P"):
            ratio = organism_ratio(org, env, nutrient)
            if ratio is None:
                continue
            if corrected:
                excr_ratio = _dest_ratio(excr_f, water, env, nutrient)
                mort_ratio = _dest_ratio(mort_f, water, env, nutrient)
            else:
                excr_ratio = dest_ratio(_df.EXCR_TO_DISS_DETR[group], nutrient)
                mort_ratio = dest_ratio(_df.MORT_TO_DETR[group], nutrient)
            if group == "animal":
                # Respiration becomes dissolved detritus (5.55): only the
                # N/P difference is released, as for excretion. This fits
                # Windows' NH4 and PO4 better than releasing it all.
                release = rec.get("respiration", 0.0) * (ratio - excr_ratio)
            else:
                release = rec.get("respiration", 0.0) * ratio
            terms = p_terms if nutrient == "P" else n_terms
            audit = terms is not None
            if audit:
                terms[f"{org.name}: respiration"] = release
                mark = release
            release += rec["mortality"] * (ratio - mort_ratio)
            if audit:
                terms[f"{org.name}: mortality"] = release - mark
                mark = release
            release += rec["excretion"] * (ratio - excr_ratio)
            if audit:
                terms[f"{org.name}: excretion"] = release - mark
                mark = release
            if rec.get("gamete"):
                # NutrRelGamLoss: gametes become labile particulate detritus.
                if corrected:
                    lab = _dest_ratio(gam_f, water, env, nutrient)
                else:
                    lab = env.n2org_lab if nutrient == "N" else env.p2org_lab
                release += rec["gamete"] * (ratio - (lab or 0.0))
            if audit:
                terms[f"{org.name}: gamete"] = release - mark
                mark = release
            if rec["sink"] and sediment:
                sink_ratio = sum(
                    fraction * (organism_ratio(sediment[kind], env, nutrient) or 0.0)
                    for kind, fraction in (sink_f if corrected else _df.PLANT_SINK_TO_DETR).items()
                    if kind in sediment
                )
                release += rec["sink"] * (ratio - sink_ratio)
            if audit:
                terms[f"{org.name}: sinking"] = release - mark
                mark = release
            faeces = faeces_of.get(org.name)
            if faeces is not None:
                # Packet H13.2 (corrected.consumer_balance): the faeces carry
                # what the food web booked for them, so consumption and
                # defecation together release eaten - A' x r - F >= 0.
                consumed = food_web.last_consumption.get(org.name, 0.0)
                eaten = food_web.last_nutrient_consumption.get(org.name, {}).get(nutrient, 0.0)
                release += food_web.last_defecation.get(org.name, 0.0) * ratio - faeces[nutrient]
                if audit:
                    terms[f"{org.name}: defecation"] = release - mark
                    mark = release
                release -= consumed * ratio - eaten
                if audit:
                    terms[f"{org.name}: consumption (food vs own ratio)"] = release - mark
                    mark = release
            elif isinstance(org, Animal) and food_web is not None:
                defecation = food_web.last_defecation.get(org.name, 0.0)
                if defecation and sediment:
                    # NutrRelDefecation: Def2SedLabDetr labile, the rest refractory.
                    def_ratio = sum(
                        (_df_def_fraction(kind)) * (organism_ratio(sediment[kind], env, nutrient) or 0.0)
                        for kind in sediment
                    )
                    release += defecation * (ratio - def_ratio)
                elif defecation and getattr(env, "diagenesis", None) is not None:
                    # With the diagenesis bed, defecation carries labile
                    # detritus' nutrients (NutrRelDefecation, CLAUDE.md 5.61).
                    lab = env.n2org_lab if nutrient == "N" else env.p2org_lab
                    release += defecation * (ratio - (lab or 0.0))
                if audit:
                    terms[f"{org.name}: defecation"] = release - mark
                    mark = release
                consumed = food_web.last_consumption.get(org.name, 0.0)
                eaten = food_web.last_nutrient_consumption.get(org.name, {}).get(nutrient, 0.0)
                release -= consumed * ratio - eaten
                if audit:
                    terms[f"{org.name}: consumption (food vs own ratio)"] = release - mark
                    mark = release
            remin[nutrient] += release

        if isinstance(org, Plant) and _assimilates(org):
            photo = rec.get("photosynthesis", 0.0)
            params = org.params
            up = {} if uptake is not None else None
            if params.p2org is not None:
                assim_p += params.p2org * photo
                if up is not None:
                    up["P"] = params.p2org * photo
                if p_terms is not None:
                    p_terms[f"{org.name}: assimilation"] = -params.p2org * photo
            if params.n2org is not None and not _is_fixing_n(org, state_vars, env) and (sva > 0 or svn > 0):
                kn = params.kn or 0.0
                denom = (kn + sva) * (kn + svn)
                pref = 0.0
                if denom != 0:
                    pref = sva * svn / denom + (sva * kn / ((sva + svn) * (kn + svn)) if (sva + svn) * (kn + svn) else 0.0)
                nh4_pref_terms.append((params.n2org * photo, pref))
                if n_terms is not None:
                    n_terms[f"{org.name}: assimilation"] = -params.n2org * photo
                if up is not None:
                    up["NH4"] = params.n2org * photo * pref
                    up["NO3"] = params.n2org * photo * (1.0 - pref)
            if up is not None:
                uptake.append((org, photo, up))

    rates: Dict[str, float] = {}
    if ammonia is not None:
        rates[ammonia.name] = remin["N"] - sum(u * pref for u, pref in nh4_pref_terms)
    if nitrate is not None:
        rates[nitrate.name] = -sum(u * (1.0 - pref) for u, pref in nh4_pref_terms)
    if phosphate is not None:
        rates[phosphate.name] = remin["P"] - assim_p
    return rates


# Bound once, not per call (packet P1.2, item 3); at the end of the module so
# that circular imports resolve whichever module is loaded first.
from . import corrected as _corrected  # noqa: E402
from . import foodweb as _foodweb  # noqa: E402
from . import modes as _modes  # noqa: E402
from . import p_ledger as _p_ledger  # noqa: E402
from . import state as _state  # noqa: E402
