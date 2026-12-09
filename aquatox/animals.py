# aquatox/animals.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: animal.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Animal respiration, excretion and nonpredatory mortality, manual 4.3
(packet D5), plus the orchestration that assembles eq. (91)'s non-food-web
terms into ``Animal.rate()``.

Consumption, defecation and predation (eq. 91-100, packet D4) are **not**
computed here: they already run once per solver stage as
``Environment.food_web.compute_rates()`` (``aquatox/foodweb.py``), whose
result the solver adds on top of every state variable's own ``rate()``
(``ODESolver._make_rate_fn``). D4's real work was fixing that existing,
previously-untested module to use a real, temperature-corrected CMax
(``_effective_consumption_rate``) instead of an always-zero placeholder,
and to credit egested mass to detritus instead of letting it vanish (a
real mass-balance gap C1 flagged as blocked on chapter 4's rates not
existing yet, CLAUDE.md 5.16/5.24) -- see ``aquatox.foodweb``.

``animal_net_rate`` therefore returns Respiration + Excretion + Mortality
+ Fishing + Washout/Drift (eq. 130-132, packet D6, ``aquatox.recruitment``),
matching eq. (91) with Consumption/Defecation/Predation left to the
food-web pass and GameteLoss/Recruit/Migration left unwired -- see
``aquatox.recruitment``'s module docstring for exactly why each of those
is or is not wireable on real bundled-scenario data.

Every field ``AnimalParams`` carries is real in the six bundled scenarios,
including both branches of ``use_allom_c``/``use_allom_r``/``use_set1``
(CLAUDE.md 5.24) -- unlike D1's adaptive-light or D3's non-benthic
macrophyte branches, there is no "only one branch is real" shortcut here;
this module implements all of them.

Deliberately not implemented, each checked against real scenario data
rather than assumed (CLAUDE.md 5.24):

- Suspended-sediment effects (eq. 116-125): every bundled scenario has
  ``UseSSC: FALSE``.
- Salinity effects (eq. 101's ``SaltEffect``, eq. 127's ``SaltMort``, etc.):
  none of the six scenarios models salinity (all freshwater lakes/streams).
- Low-oxygen mortality/ingestion effects (``Mort_LowO2``, ``O2EffectFrac``,
  eq. 203/205) and ammonia toxicity mortality (``Mort_Ammonia``, eq. 179):
  need their own equations from manual 5.5/5.2, not yet read for this
  packet -- flagged as genuinely unread, not silently skipped.
- Toxicant terms (``Poisoned``, ``IncrEgest``, ``IncrResp``, ``ToxReduction``):
  chapter 8, out of scope throughout this project so far.
- Refuge from predation (eq. 95-96, macrophyte/oyster/marsh/burrow) is
  used by the food-web pass' *availability*, not by this module.
"""
from __future__ import annotations

import math
from typing import List, TYPE_CHECKING

from .hydraulics import record_washout as _record_washout
from . import photosynthesis as _ps
from . import recruitment as _recruit
from . import biometrics as _bio
from . import detrital_formation as _df
from .hydraulics import washout_rate as _washout_rate

if TYPE_CHECKING:
    from .core import Environment
    from .state import Animal, StateVariable


# ---------------------------------------------------------------------------
# Respiration, eq. (101)-(110)
# ---------------------------------------------------------------------------

def basal_resp_component(
    endog_resp: float,
    use_allom_r: bool,
    ra: float | None,
    rb: float | None,
    mean_weight: float | None,
) -> float:
    """The BasalResp (or BasalResp*MeanWeight^RB, eq. 103) factor of
    standard respiration. Allometric (eq. 103-104) replaces the plain
    ``EndogResp`` entirely with ``RA*1.5`` (eq. 104) when the scenario's
    own RA/RB/MeanWeight are all real -- these are two different, real
    file fields (``EndogResp`` vs ``RA``) for two different formulas, not
    expected to agree with each other."""
    if use_allom_r and ra is not None and rb is not None and mean_weight:
        return (ra * 1.5) * mean_weight ** rb
    return endog_resp or 0.0


def density_dependent_respiration(biomass: float, k_cap: float | None, z_mean: float, incr_resp: float = 0.5) -> float:
    """DensityDep (eq. 110): fish-only crowding correction, 1.0 with no
    real carrying capacity to compare against."""
    if not k_cap or z_mean <= 0:
        return 1.0
    capacity = k_cap / z_mean
    if capacity <= 0:
        return 1.0
    return 1.0 + incr_resp * biomass / capacity


def std_respiration(basal_component: float, tfn: float, biomass: float, density_dep: float = 1.0) -> float:
    """StdResp (eq. 102/103)."""
    return basal_component * tfn * biomass * density_dep


def tfn_set1(rq: float, temperature: float) -> float:
    """TFn, Equation Set 1 (eq. 106): a plain Q10-style exponential."""
    return math.exp(rq * temperature)


def swimming_velocity_set1(
    temperature: float,
    rtl: float,
    rk1: float,
    rk4: float,
    act: float,
    bact: float,
    mean_weight: float,
) -> float:
    """Vel (eq. 107): weight-dependent swimming speed, two branches by
    whether ``temperature`` exceeds the threshold ``RTL``."""
    if temperature > rtl:
        return rk1 * mean_weight ** rk4
    return act * mean_weight ** rk4 * math.exp(bact * temperature)


def activity_set1(rto: float, vel: float) -> float:
    """Activity, Equation Set 1 (eq. 107): exp(RTO * Vel). A multiplier on
    standard respiration in AQUATOX's source (TAnimal.Respiration), not a
    separate additive term. CLAUDE.md 5.49."""
    return math.exp(rto * vel)


def spec_dyn_action(k_resp: float, consumption: float, defecation: float) -> float:
    """SpecDynAction (eq. 111): the metabolic cost of digesting and
    assimilating food, proportional to what was actually assimilated
    (Consumption - Defecation), not to raw Consumption."""
    return k_resp * max(0.0, consumption - defecation)


def total_respiration(std_resp: float, spec_dyn: float, salt_effect: float = 1.0) -> float:
    """Respiration (eq. 101), as TAnimal.Respiration assembles it:
    SpecDynAction + StdResp, the activity already inside StdResp."""
    return (std_resp + spec_dyn) * salt_effect


def respiration_terms(animal, temperature: float, env) -> dict:
    """TAnimal.Respiration from AQUATOX's source, g/m3.d, with its parts.

    Fish with ``UseAllom_R``:
    ``StdResp = Biomass * RA*1.5 * MeanWeight^RB * TFn * DensityDep * Activity``,
    where Set 1 has ``TFn = exp(RQ*T)`` and ``Activity = exp(RTO*Vel)``
    (eq. 106-107) and Set 2 has ``TFn = TCorr`` and ``Activity = ACT``.
    Everything else: ``StdResp = EndogResp * TCorr * Biomass * DensityDep``
    (DensityDep only for fish). The port used to add ``Activity*Biomass``
    as a separate term, which gave every fish ~1/d extra respiration
    (CLAUDE.md 5.49)."""
    params = animal.params
    biomass = animal.value
    animal_type = (params.animal_type or "").strip().lower()
    is_fish = animal_type == "fish"
    if params.q10 is not None and params.t_opt is not None and params.t_ref is not None:
        t_corr = _ps.temp_correction(temperature, params.t_opt, params.t_max, params.q10, params.t_ref)
    else:
        t_corr = 0.0
    density_dep = (
        density_dependent_respiration(biomass, params.k_cap, env.kcap_depth()) if is_fish else 1.0
    )
    tfn, activity = t_corr, 1.0
    allometric = (
        is_fish and params.use_allom_r and params.ra is not None and params.rb is not None
        and params.mean_weight
    )
    if allometric:
        if params.use_set1:
            tfn = tfn_set1(params.rq or 0.0, temperature)
            vel = swimming_velocity_set1(
                temperature, params.rtl or 0.0, params.rk1 or 0.0, params.rk4 or 0.0,
                params.act or 0.0, params.bact or 0.0, params.mean_weight,
            )
            activity = activity_set1(params.rto or 0.0, vel)
        else:
            activity = params.act if params.act is not None else 1.0
    basal = basal_resp_component(
        params.endog_resp or 0.0, bool(allometric), params.ra, params.rb, params.mean_weight,
    )
    std_resp = std_respiration(basal, tfn, biomass, density_dep) * activity

    consumption = env.food_web.last_consumption.get(animal.name, 0.0) if env.food_web is not None else 0.0
    defecation = env.food_web.last_defecation.get(animal.name, 0.0) if env.food_web is not None else 0.0
    spec_dyn = spec_dyn_action(params.k_resp or 0.0, consumption, defecation)
    return {
        "Respiration": total_respiration(std_resp, spec_dyn),
        "StdResp": std_resp,
        "SpecDynAction": spec_dyn,
        "Activity": activity,
        "Temp_Fn": tfn,
        "Consumption": consumption,
        "Defecation": defecation,
    }


# ---------------------------------------------------------------------------
# Excretion, eq. (112)
# ---------------------------------------------------------------------------

def excretion(k_excr: float, respiration: float) -> float:
    """Excretion (eq. 112): proportional to respiration (Scavia and Park,
    1976) -- ~17% of it in practice, not a major biomass loss but real for
    nutrient recycling. All biomass excreted is assumed to become dissolved
    labile detritus (manual text, eq. 151) -- not credited here, same open
    item as D1-D3's other detrital-formation gaps (CLAUDE.md 5.16)."""
    return k_excr * respiration


# ---------------------------------------------------------------------------
# Nonpredatory mortality, eq. (113)-(115), (109b)
# ---------------------------------------------------------------------------

def environmental_mortality_rate(k_mort: float, temperature: float, t_max: float) -> float:
    """D_pred (eq. 114/115): KMort, plus exp(T - TMax)/2 only above TMax
    (TAnimal.Mortality, animal.inc :2008-2009). The port used to add the
    excess term at every temperature, which killed lake B's Whitefish
    (TMax 23) at 14 %/d at 21.7 deg C, where Windows' grows. CLAUDE.md
    5.89."""
    if temperature > t_max:
        return k_mort + math.exp(temperature - t_max) / 2.0
    return k_mort


def nonpredatory_mortality(d_pred: float, biomass: float, poisoned: float = 0.0) -> float:
    """Mortality (eq. 113), omitting the ammonia/low-O2/salinity/KCap
    terms this module does not implement (see the module docstring)."""
    return d_pred * biomass + poisoned


def invertebrate_gamete_loss(biomass: float, params, env, red_repro: float = 0.0) -> float:
    """TAnimal.GameteLoss, invertebrate branch (animal.inc :2140-2160):
    continuous, (GMort + IncrMort) x FracAdults x PctGamete x SaltEffect x
    State with FracAdults = State / KCap (1 above the capacity), capped at
    FracAdults x PctGamete x State. IncrMort = (1 - GMort) x AggRedRepro,
    here low oxygen's O2EffectFrac(O2Repro_Red) (``red_repro``; toxicants
    none); SaltEffect 1 without salinity. KCap is g/m3 for plankton invertebrates, else
    converted like KCAP_in_g_m3. Goes to particulate labile detritus.
    CLAUDE.md 5.74."""
    if biomass < 1e-19 or not params.k_cap:
        return 0.0
    kcap = params.k_cap
    if (params.animal_type or "").strip().lower() != "plankton invert":
        depth = env.kcap_depth()
        kcap = kcap / depth if depth > 0 else 0.0
    if kcap <= 0.0:
        return 0.0
    capacity = 0.0 if biomass > kcap else kcap - biomass
    frac_adults = 1.0 - capacity / kcap
    gametes = frac_adults * (params.pct_gamete or 0.0) * biomass
    g_mort = params.g_mort or 0.0
    return min((g_mort + (1.0 - g_mort) * red_repro) * gametes, gametes)


def benthic_carrying_capacity_mortality(biomass: float, k_cap: float | None, z_mean: float) -> float:
    """Mort_KCap (eq. 109b): a hard cap on benthic invertebrate biomass by
    available substrate -- 0 below the cap, the whole excess above it.
    ``biomass`` is g/m3 (CLAUDE.md 5.49); ``k_cap`` (g/m2) is converted by
    the static mean depth, as TAnimal.KCAP_in_g_m3 does for an unstratified
    segment."""
    if k_cap is None or z_mean <= 0:
        return 0.0
    return max(0.0, biomass - k_cap / z_mean)


# ---------------------------------------------------------------------------
# Orchestration: Animal.rate()'s non-food-web terms
# ---------------------------------------------------------------------------

def animal_net_rate(
    animal: "Animal", t, dt: float, env: "Environment", state_vars: List["StateVariable"],
    diagnostics: dict | None = None,
) -> float:
    """``diagnostics``, if given a dict, is filled in with each term this
    function computes -- the animal counterpart of packet H1's
    ``plant_net_rate`` instrumentation (``Simulation.
    animal_diagnostics_target``). ``None`` (the default) skips it; no
    existing caller's behaviour changes."""
    _find_driver_value = _state._find_driver_value

    params = animal.params
    temperature = _find_driver_value(state_vars, "temperature")
    if temperature is None or params.t_max is None:
        return 0.0

    animal_type = (params.animal_type or "").strip().lower()

    resp = respiration_terms(animal, temperature, env)
    consumption, defecation = resp["Consumption"], resp["Defecation"]
    # Windows (AQUATOX 3.2) splits the total respiration R into excretion
    # KExcr x R and respiration (1 - KExcr) x R: its Respiration and
    # Excretion columns are exactly that for every the optional Finnish study animal with no
    # consumption (ratio 0.83 for invertebrates, 0.95 for fish). The 3.1
    # plus source subtracts R and KExcr x R both. CLAUDE.md 5.51.
    excr = excretion(params.k_excr or 0.0, resp["Respiration"])
    respiration = resp["Respiration"] - excr

    d_pred = environmental_mortality_rate(params.k_mort or 0.0, temperature, params.t_max)
    mortality = nonpredatory_mortality(d_pred, animal.value)
    if animal_type in ("benthic invert.", "benthic insect"):
        mortality += benthic_carrying_capacity_mortality(animal.value, params.k_cap, env.kcap_depth())

    fishing = (params.fishing_frac or 0.0) * animal.value
    # Low oxygen (aquatox.low_oxygen, CLAUDE.md 5.79): O2Mort x State, and
    # reproduction's reduction in the gamete loss.
    mortality += _low_oxygen.animal_effect(animal, _low_oxygen.MORTALITY, env, t, state_vars) * animal.value
    # Toxicants kill (Poisoned) and reduce reproduction (AggregateRedRepro,
    # with the low-oxygen term); chapter 9, CLAUDE.md 5.82.
    tox = (getattr(env, "tox_effects", None) or {}).get(animal.name)
    if tox:
        mortality += tox["poisoned"] + tox["ammonia"]
    # Fish spawn instead (their GameteLoss is 0 in fresh water, 5.74).
    gamete = 0.0
    if animal_type != "fish":
        red_repro = min(1.0, (tox["red_repro"] if tox else 0.0)
                        + _low_oxygen.animal_effect(animal, _low_oxygen.REPRO, env, t, state_vars))
        gamete = invertebrate_gamete_loss(animal.value, params, env, red_repro)

    # Washout/drift, eq. (130)-(132): plankton invertebrates wash out at
    # the site's plain discharge/volume rate (eq. 130, same construct as
    # phytoplankton's eq. 72 -- reuses washout_rate directly); benthic
    # invertebrates and benthic insects drift at their own AvgDrift
    # fraction (eq. 131-132). Fish get neither (Table 6) -- only
    # Entrainment (eq. 133), below.
    washout = 0.0
    loading = 0.0
    if animal_type == "plankton invert":
        discharge = env.seg_discharge(t, dt)
        volume = env.seg_volume()
        washout = _washout_rate(animal.value, discharge, volume) if volume > 0 else 0.0
        # Loading (eq. 91's first term): the seed that holds Windows'
        # Rotifer near 3e-8 mg/L through the winter (CLAUDE.md 5.44).
        loading = env.boundary_loading(getattr(animal, "loadings", None), t)
    else:
        # Zoobenthos and fish: the inflow seed only, converted g/m2 -> g/m3
        # (TAnimal.CalculateLoad; CLAUDE.md 5.49). Fish stocking through the
        # point-source slot is handled separately in the source and is not
        # wired.
        loading = env.areal_inflow_loading(getattr(animal, "loadings", None), t)
    if animal_type in ("benthic invert.", "benthic insect"):
        washout = _recruit.zoobenthos_drift(params.ave_drift or 0.0, animal.value)
    _record_washout(env, animal.name, washout)

    # Scour/entrainment (eq. 133, TAnimal.Scour_Entrainment): every animal
    # but the plankton invertebrates, MaxRate 1/d x exp((Vel - VelMax)/25)
    # at the site's velocity, lost from the system (not handed downstream,
    # WashoutStep is Drift only). Negligible at the usual VelMax of 400
    # cm/s; lake B's Vendace (48), White Bream (20), Bream (62.5) and
    # Pikeperch (112.5) lose 15, 45, 8 and 1 %/d even in still water.
    # CLAUDE.md 5.87.
    entrain = 0.0
    if animal_type != "plankton invert" and params.vel_max is not None:
        _site_velocity = _algae.site_velocity
        velocity = _site_velocity(env, t, dt, params.pref_riffle or 0.0, params.pref_pool or 0.0)
        entrain = _recruit.entrainment(animal.value, 1.0, velocity, params.vel_max)

    # Insect emergence, eq. (137)-(138) (packet D7): unlike promotion
    # between fish/oyster size classes (needs a linked destination
    # compartment no bundled scenario's data names, CLAUDE.md 5.25), the
    # manual is explicit that emergence is a genuine loss "from the
    # system" -- no destination needed, so this is wired for real.
    emergence = 0.0
    if animal_type == "benthic insect" and params.t_opt is not None:
        promotion = _bio.promotion_rate(consumption, defecation, respiration, excr, gamete_loss=gamete)
        # TStates.GetTemperatures: while stratified the cue is either
        # segment's temperature, in both segments (CLAUDE.md 5.73).
        temperatures = [temperature]
        other = getattr(env, "other", None) if getattr(env, "split", False) else None
        if other is not None and other.segment_states:
            _find_driver_value = _state._find_driver_value
            other_temp = _find_driver_value(other.segment_states, "temperature")
            if other_temp is not None:
                temperatures.append(other_temp)
        emergence = max(_bio.insect_emergence(temp, params.t_opt, promotion) for temp in temperatures)

    net = loading - respiration - excr - mortality - fishing - washout - entrain - emergence - gamete
    _df.record_losses(env, animal, "animal", mortality=mortality, excretion=excr,
                      respiration=respiration, gamete=gamete, washout=washout, fishing=fishing,
                      emergence=emergence, total_respiration=resp["Respiration"], loading=loading)
    if diagnostics is not None:
        diagnostics.update({
            "biomass": animal.value,
            "Load": loading,
            **{k: v for k, v in resp.items() if k not in ("Consumption", "Defecation")},
            "Respiration": respiration,
            "Excretion": excr,
            "Mortality": mortality,
            "Fishing": fishing,
            "Washout-Drift": washout,
            "Scour_Entrain": entrain,
            "Emergence": emergence,
            "GameteLoss": gamete,
            "Temperature": temperature,
            "net_non_foodweb": net,
        })
    return net


# Bound once, not per call (packet P1.2, item 3); at the end of the module so
# that circular imports resolve whichever module is loaded first.
from . import algae as _algae  # noqa: E402
from . import low_oxygen as _low_oxygen  # noqa: E402
from . import state as _state  # noqa: E402
