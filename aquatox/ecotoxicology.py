# aquatox/ecotoxicology.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Ecotoxicology, manual chapter 9 (packet E6): lethal and sublethal
toxic effects from internal or external toxicant concentration --
eq. (410)-(432).

The equation library below is wired into the run by the section "The
effects in a run" at the end of this module (CalcRiskConc, Poisoned and
the resistance bookkeeping; CLAUDE.md 5.82): mortality, feeding,
egestion, gamete loss and photosynthesis read its per-stage results.

Real, non-placeholder data exists for this chapter too: every bundled
`TAnimalToxRecord`/`TPlantToxRecord` (already parsed for E5's
`Entered_K2`/`Lipid_frac`, `aquatox.io_utils.ScenarioIO.parse_animal_tox_
records`/`parse_plant_tox_records`) also carries real `LC50`,
`LC50_exp_time`, `EC50_growth`/`Growth_exp_time`, `EC50_repro`/
`Repro_exp_time`, `Drift_Thresh`, and `LC50_Slope` fields -- e.g.
Skensved's real Daphnia record: `LC50=18000` ug/L, `LC50_exp_time=48` h,
`EC50_growth=1800`, `Growth_exp_time=48` h, `EC50_repro=900`,
`Repro_exp_time=48` h (10% and 5% of LC50 respectively, per the file's
own comment). See CLAUDE.md 5.31 for the fields extended onto
`AnimalToxRecord`/`PlantToxRecord` to carry this data, and the real
values this module is checked against.

Not implemented: the ICE (Interspecies Correlation Estimation) database
lookup itself (eq. 410 is the regression AQUATOX applies to an ICE
result the user already has -- this project has no access to the
EPA/Web-ICE database, so only the regression formula is implemented,
not a database), and section 2.5's uncertainty-analysis integration.
"""
from __future__ import annotations

import math
from typing import Dict

SHAPE_DEFAULT = 0.33       # eq. 417's own stated default, fit to 21 narcotic chemicals
AF_GROWTH_DEFAULT = 0.10   # eq. 419's own stated default
AF_PHOTO_DEFAULT = 0.10    # eq. 420's own stated default
AF_REPRO_DEFAULT = 0.05    # eq. 421's own stated default
MAX_TOX_SLOUGH_DEFAULT = 0.1  # eq. 428's own stated default, fraction/d
DEF2SEDLABILE = 0.5        # not part of this chapter, but eq. 418's own note that
                            # CumFracKilled is capped -- see cum_frac_killed


# ---------------------------------------------------------------------------
# Interspecies correlation estimate, eq. (410)
# ---------------------------------------------------------------------------

def ice_estimated_lc50(intercept: float, slope: float, lc50_observed: float) -> float:
    """LC50_Estimated (eq. 410), ug/L: the ICE regression AQUATOX applies
    to a user-supplied surrogate-species LC50."""
    if lc50_observed <= 0:
        return 0.0
    log_lc50 = intercept + slope * math.log10(lc50_observed)
    return 10.0 ** log_lc50


# ---------------------------------------------------------------------------
# Internal lethal concentration, eq. (411)-(416)
# ---------------------------------------------------------------------------

def internal_lc50(bcf: float, lc50: float) -> float:
    """InternalLC50 (eq. 411)."""
    return bcf * lc50


def lc_infinite(internal_lc50_value: float, k2: float, obs_t_elapsed: float) -> float:
    """LCInfinite (eq. 412): the asymptotic internal LC50 after an
    infinitely long exposure, from the Mancini (1983) model."""
    denom = 1.0 - math.exp(-k2 * obs_t_elapsed)
    if denom <= 0:
        return 0.0
    return internal_lc50_value / denom


def k2_from_half_life(half_life: float) -> float:
    """k2 (eq. 413), 1/d, from an observed half-life."""
    if half_life <= 0:
        return 0.0
    return 0.693 / half_life


def capped_t_elapsed(t_elapsed: float, life_span: float) -> float:
    """TElapsed capped at the organism's lifespan (eq. 415)."""
    if life_span > 0:
        return min(t_elapsed, life_span)
    return t_elapsed


def lethal_conc(lc_infinite_value: float, k2: float, t_elapsed: float) -> float:
    """LethalConc (eq. 414, capped by eq. 416): the time-varying internal
    lethal concentration for a given exposure period. Reaches
    ``LCInfinite`` once ``TElapsed > 4.605/k2`` (eq. 416, Connell and
    Hawker 1988's equilibrium-time estimate)."""
    if k2 <= 0:
        return lc_infinite_value
    if t_elapsed > 4.605 / k2:
        return lc_infinite_value
    denom = 1.0 - math.exp(-k2 * t_elapsed)
    if denom <= 0:
        return math.inf
    return lc_infinite_value / denom


# ---------------------------------------------------------------------------
# Cumulative and daily mortality, eq. (417)-(418)
# ---------------------------------------------------------------------------

def cum_frac_killed(ppb: float, lethal_conc_value: float, shape: float = SHAPE_DEFAULT) -> float:
    """CumFracKilled (eq. 417): the Weibull cumulative fraction killed.
    Capped at 1.0 above 95% (the manual's own stated practical cutoff,
    "to avoid complex computations with small numbers")."""
    if lethal_conc_value <= 0 or shape <= 0:
        return 0.0
    value = 1.0 - math.exp(-((ppb / lethal_conc_value) ** (1.0 / shape)))
    return 1.0 if value > 0.95 else max(0.0, value)


def poisoned(resistant: float, biomass: float, frac_killed: float, nonresistant: float, cum_frac_kill: float) -> float:
    """Poisoned (eq. 418), g/m3.d: the biomass killed at a given time,
    disaggregating cumulative mortality between previously-resistant and
    newly-formed (nonresistant) biomass."""
    return resistant * biomass * frac_killed + nonresistant * cum_frac_kill


def nonresistant_biomass(resistant: float, biomass: float) -> float:
    """Nonresistant (eq. 418's own definition): biomass not previously
    exposed, (1 - Resistant) * Biomass."""
    return (1.0 - resistant) * biomass


# ---------------------------------------------------------------------------
# Sublethal toxicity, eq. (419)-(427)
# ---------------------------------------------------------------------------

def af_growth(ec50_growth: float, lc50: float) -> float:
    """AFGrowth (eq. 419)."""
    if lc50 <= 0:
        return 0.0
    return ec50_growth / lc50


def af_photo(ec50_photo: float, lc50: float) -> float:
    """AFPhoto (eq. 420)."""
    if lc50 <= 0:
        return 0.0
    return ec50_photo / lc50


def af_repro(ec50_repro: float, lc50: float) -> float:
    """AFRepro (eq. 421)."""
    if lc50 <= 0:
        return 0.0
    return ec50_repro / lc50


def frac_photo(ppb: float, lethal_conc_value: float, af_photo_value: float, shape: float = SHAPE_DEFAULT) -> float:
    """FracPhoto (eq. 422): the surviving-fraction multiplier applied to
    photosynthesis (not a "reduction" despite the name of the analogous
    animal factors -- 1.0 is unaffected, 0.0 is total suppression)."""
    denom = lethal_conc_value * af_photo_value
    if denom <= 0 or shape <= 0:
        return 1.0
    return math.exp(-((ppb / denom) ** (1.0 / shape)))


def red_growth(ppb: float, lethal_conc_value: float, af_growth_value: float, shape: float = SHAPE_DEFAULT) -> float:
    """RedGrowth (eq. 423): factor for reduced growth in animals, 0.0
    unaffected rising toward 1.0 (total reduction)."""
    denom = lethal_conc_value * af_growth_value
    if denom <= 0 or shape <= 0:
        return 0.0
    return 1.0 - math.exp(-((ppb / denom) ** (1.0 / shape)))


def red_repro(ppb: float, lethal_conc_value: float, af_repro_value: float, shape: float = SHAPE_DEFAULT) -> float:
    """RedRepro (eq. 424): factor for reduced reproduction."""
    denom = lethal_conc_value * af_repro_value
    if denom <= 0 or shape <= 0:
        return 0.0
    return 1.0 - math.exp(-((ppb / denom) ** (1.0 / shape)))


def tox_reduction(red_growth_value: float) -> float:
    """ToxReduction (eq. 425): reduces ingestion (eq. 91) by up to 20% of
    RedGrowth's own effect."""
    return 1.0 - (0.2 * red_growth_value)


def incr_egest(egest_coeff: float, red_growth_value: float) -> float:
    """IncrEgest (eq. 426): increases unassimilated food (defecation, eq.
    97) by up to 80% of RedGrowth's own effect."""
    return (1.0 - egest_coeff) * 0.8 * red_growth_value


def incr_mort(g_mort: float, red_repro_value: float) -> float:
    """IncrMort (eq. 427): increases gamete mortality (eq. 126) beyond
    the baseline GMort."""
    return (1.0 - g_mort) * red_repro_value


# ---------------------------------------------------------------------------
# Toxicant-induced sloughing and drift, eq. (428)-(429)
# ---------------------------------------------------------------------------

def dislodge_periphyton_toxicant(toxicant_water: float, ec50_dislodge: float, biomass_peri: float, max_tox_slough: float = MAX_TOX_SLOUGH_DEFAULT) -> float:
    """Dislodge_Peri,Tox (eq. 428), g/m3.d: periphyton sloughing induced
    by dissolved toxicant."""
    denom = toxicant_water + ec50_dislodge
    if denom <= 0:
        return 0.0
    return max_tox_slough * (toxicant_water / denom) * biomass_peri


def dislodge_zoobenthos_toxicant(toxicant_water: float, drift_threshold: float, ec50_growth: float) -> float:
    """Dislodge_Tox (eq. 429), one chemical's contribution: toxicant-
    induced zoobenthos drift, a saturation-kinetic function above the
    drift threshold. Zero (no drift) when the water concentration has
    not yet reached the threshold."""
    if toxicant_water <= drift_threshold:
        return 0.0
    denom = (toxicant_water - drift_threshold) + ec50_growth
    if denom <= 0:
        return 0.0
    return (toxicant_water - drift_threshold) / denom


# ---------------------------------------------------------------------------
# External toxicity, eq. (430)-(432)
# ---------------------------------------------------------------------------

def cum_frac_killed_external(z: float, k: float, eta: float) -> float:
    """CumFracKilled, external-concentration form (eq. 430)."""
    if z < 0:
        return 0.0
    return 1.0 - math.exp(-k * z ** eta)


def external_k(lc50: float, eta: float) -> float:
    """k (eq. 431): fitted so the Weibull curve passes through LC50 at
    50% mortality."""
    if lc50 <= 0:
        return 0.0
    return -math.log(0.5) / lc50 ** eta


def external_eta(lc50: float, slope: float) -> float:
    """Eta (eq. 432): fitted from the slope factor (the slope of the
    cumulative mortality curve at LC50, multiplied by LC50 -- the
    manual's own "slope factor" convention, entered instead of asking
    the user to derive the raw slope directly)."""
    return -2.0 * lc50 * slope / math.log(0.5)


# ---------------------------------------------------------------------------
# The effects in a run (TOrganism.CalcRiskConc and Poisoned; CLAUDE.md 5.82)
# ---------------------------------------------------------------------------

TINY = 5.0e-19
#: Cash-Karp fifth-order weights: Windows integrates Resistant and
#: PrevFracKill with them at a step's end (DoThisEveryStep).
CASH_KARP_C = (37.0 / 378.0, 0.0, 250.0 / 621.0, 125.0 / 594.0, 0.0, 512.0 / 1771.0)


class ToxEffect:
    """One organism's state for one chemical: its LCInfinite (ppb) and the
    resistant fraction and cumulative fraction killed so far."""
    __slots__ = ("lc_infinite", "resistant", "prev_frac_kill")

    def __init__(self, lc_infinite: float = 0.0):
        self.lc_infinite = lc_infinite
        self.resistant = 0.0
        self.prev_frac_kill = 0.0


def _organism_toxicants(state_vars) -> Dict[str, list]:
    """Each organism's toxicants, by organism name: [(chemical, toxicant)]."""
    Animal = _state.Animal
    Plant = _state.Plant
    Toxicant = _state.Toxicant

    names = {sv.name for sv in state_vars if isinstance(sv, (Animal, Plant))}
    out: Dict[str, list] = {}
    for sv in state_vars:
        if isinstance(sv, Toxicant) and not sv.is_dissolved and sv.carrier_name in names:
            out.setdefault(sv.carrier_name, []).append((sv.chemical_index, sv))
    return out


def _is_fish(animal) -> bool:
    return (getattr(animal.params, "animal_type", None) or "").strip().lower() == "fish"


def animal_bcf(animal, chem, chem_state: dict, k2: float, t_elapsed: float) -> float:
    """TOrganism.BCF for an animal (Default_Meth), L/kg dry: fish from
    their lipid, KB = Lipid x WetToDry x KOW x (NonDissoc + 0.01);
    deposit feeders from detritus, FishFracLipid / 0.526 x KOM of
    particulate refractory detritus (Gobas 1993); other invertebrates
    WetToDry x 0.3663 x KOW^0.752 x (NonDissoc + 0.01) (Southworth et al.
    1978). The lipid is FishFracLipid (InitialLipid)."""
    from .toxicant import _kom_by

    params = animal.params
    kow, nondissoc = chem_state["kow"], chem_state["nondissoc"]
    wet_to_dry = params.wet2dry or 1.0
    lipid = params.fish_frac_lipid or 0.0
    if _is_fish(animal):
        kb = lipid * wet_to_dry * kow * (nondissoc + 0.01)
        return kb * (1.0 - math.exp(-k2 * t_elapsed)) if k2 < TINY else kb
    if animal.name.startswith("DepFeeder"):
        return lipid / 0.526 * _kom_by("refractory", "particulate", chem, chem_state)
    return wet_to_dry * 0.3663 * kow ** 0.7520 * (nondissoc + 0.01)


def plant_bcf(plant, chem_state: dict) -> float:
    """TOrganism.BCF for a plant, L/kg dry."""
    kow, nondissoc = chem_state["kow"], chem_state["nondissoc"]
    if getattr(plant.params, "plant_type", None) == "Macrophytes":
        return 0.00575 * kow ** 0.98 * min(nondissoc + 0.2, 1.0)
    return nondissoc * 2.57 * kow ** 0.93 + (1.0 - nondissoc) * 0.257 * kow ** 0.93


def lc_infinite_of(organism, tox, chem, chem_state: dict) -> float:
    """TOrganism.CalcRiskConc: LCInfinite = BCF x LC50 x (1 - exp(-K2 x
    LC50_Time)), LC50_Time in days, K2 (+ Bio_Rate_Const) at most 96 and,
    for animals, at least 0.693 / LifeSpan. A zero exposure time is 96 h
    for fish, 48 h for invertebrates and 24 h for plants."""
    from .state import Animal

    record = tox.tox_record
    if record is None or not record.lc50:
        return 0.0
    hours = record.lc50_exp_time or 0.0
    if isinstance(organism, Animal):
        k2 = (record.entered_k2 or 0.0) + (record.bio_rate_const or 0.0)
        k2 = min(k2, 96.0)
        life_span = organism.params.life_span or 0.0
        if life_span > TINY:
            k2 = max(k2, 0.693 / life_span)
        if hours <= 0:
            hours = 96.0 if _is_fish(organism) else 48.0
        bcf = animal_bcf(organism, chem, chem_state, record.entered_k2 or 0.0, hours / 24.0)
    else:
        k2 = min((record.k2 or 0.0) + (record.bio_rate_const or 0.0), 96.0)
        if hours <= 0:
            hours = 24.0
        bcf = plant_bcf(organism, chem_state)
    return bcf * record.lc50 * (1.0 - math.exp(-k2 * hours / 24.0))


def calc_risk_conc(state_vars, env) -> None:
    """TOrganism.CalcRiskConc at the start of a run (and for the
    hypolimnion's organisms at stratification): each organism's
    LCInfinite, and no resistance or kill yet."""
    from .toxicant import _chemical_state
    from .state import _find_driver_value

    from .state import Animal, Plant

    chemicals = {c.index: c for c in getattr(env, "chemicals", None) or [] if c.params is not None}
    ph = _find_driver_value(state_vars, "ph")
    toxicants = _organism_toxicants(state_vars)
    for organism in state_vars:
        if not isinstance(organism, (Animal, Plant)):
            continue
        effects = {}
        for index, tox in toxicants.get(organism.name, []):
            chem = chemicals.get(index)
            if chem is None:
                continue
            effects[index] = ToxEffect(lc_infinite_of(organism, tox, chem, _chemical_state(chem, ph or 7.0)))
        # Ammonia toxicity keeps its own resistance, NH4+ and NH3 apart.
        if isinstance(organism, Animal) and (getattr(organism.params, "ammonia_lc50", None) or 0.0) > TINY:
            effects[NH4] = ToxEffect()
            effects[NH3] = ToxEffect()
        organism.tox_effects = effects
        organism.tox_stages = []


def _t_elapsed(env, index: int, day: float) -> float:
    """TStates.CalculateTElapsed: days since the first exposure (the
    first call, or the last midwinter reset), + 1; the epilimnion's."""
    home = env.other if getattr(env, "segment", "epi") == "hypo" and env.other is not None else env
    first = getattr(home, "first_exposure", None)
    if first is None:
        first = home.first_exposure = {}
    if not first.get(index):
        first[index] = day
    return day - first[index] + 1.0


def stage_effects(state_vars, env, t) -> None:
    """Poisoned, RedGrowth, RedRepro and FracPhoto of every organism for
    this derivative evaluation (TOrganism.Poisoned), kept in
    ``env.tox_effects`` by organism name; each organism also records this
    stage's changes of Resistant and PrevFracKill for ``after_step``."""
    Animal = _state.Animal
    day_number = _core.day_number

    Plant = _state.Plant
    _find_driver_value = _state._find_driver_value

    organisms = [sv for sv in state_vars if isinstance(sv, (Animal, Plant))]
    if any(getattr(sv, "tox_effects", None) is None for sv in organisms):
        calc_risk_conc(state_vars, env)
    organisms = [sv for sv in organisms if sv.tox_effects]
    if not organisms:
        env.tox_effects = {}
        return
    toxicants = _organism_toxicants(state_vars)
    ammonia = _ammonia_conditions(state_vars)
    external = bool(getattr(getattr(env, "setup", None), "flags", {}).get("UseExternalConcs", False))
    chemicals = {c.index: c for c in getattr(env, "chemicals", None) or [] if c.params is not None}
    water = {sv.chemical_index: sv.value for sv in state_vars
             if getattr(sv, "is_dissolved", False) and getattr(sv, "chemical_index", None) is not None}
    day = day_number(t)
    out = {}
    for organism in organisms:
        name = organism.name
        pairs = toxicants.get(name, [])
        is_animal = isinstance(organism, Animal)
        state = organism.value
        total_poisoned = 0.0
        red_growth_sum = red_repro_sum = photo_loss = 0.0
        per_chem = {}
        deltas = {}
        for index, tox in pairs:
            effect = organism.tox_effects.get(index)
            chem = chemicals.get(index)
            record = tox.tox_record
            if effect is None or chem is None or record is None:
                continue
            if not external and state == 0:
                continue
            if external:
                cum, rg, rr, fp = _external(record, chem, water.get(index, 0.0), is_animal)
            else:
                cum, rg, rr, fp = _internal(organism, tox, record, chem, effect, env, index, day, is_animal)
            red_growth_sum += rg
            red_repro_sum += rr
            photo_loss += 1.0 - fp
            poisoned = 0.0
            if cum > 0 and state > 0:
                nonresistant = state * (1.0 - effect.resistant)
                if effect.prev_frac_kill >= cum:
                    frac_kill = 0.0
                else:
                    frac_kill = (cum - effect.prev_frac_kill) / (1.0 - effect.prev_frac_kill)
                poisoned = effect.resistant * state * frac_kill + nonresistant * cum
                deltas[index] = ((state - poisoned) / state - effect.resistant, cum - effect.prev_frac_kill)
            per_chem[index] = poisoned
            total_poisoned += poisoned
        ammonia_mort = {}
        if is_animal and NH4 in organism.tox_effects and ammonia is not None and state > 0:
            for key in (NH4, NH3):
                cum = ammonia_frac(organism.params.ammonia_lc50, key == NH4, *ammonia)
                if cum < TINY:
                    continue
                effect = organism.tox_effects[key]
                nonresistant = state * (1.0 - effect.resistant)
                frac_kill = 0.0 if effect.prev_frac_kill >= cum else \
                    (cum - effect.prev_frac_kill) / (1.0 - effect.prev_frac_kill)
                dead = effect.resistant * state * frac_kill + nonresistant * cum
                ammonia_mort[key] = dead
                deltas[key] = ((state - dead) / state - effect.resistant, cum - effect.prev_frac_kill)
        organism.tox_stages.append(deltas)
        out[name] = {
            "ammonia": sum(ammonia_mort.values()),
            "per_ammonia": ammonia_mort,
            "poisoned": total_poisoned,
            "per_chemical": per_chem,
            "red_growth": min(red_growth_sum, 1.0),     # AggregateRedGrowth
            "red_repro": red_repro_sum,                 # AggregateRedRepro before O2 and the cap
            "frac_photo": 1.0 - min(photo_loss, 1.0),   # AggregateFracPhoto
        }
    env.tox_effects = out


#: Keys of ammonia's two effects in an organism's ``tox_effects``.
NH4, NH3 = "NH4+", "NH3"
AMMONIA_PHT = 7.204
AMMONIA_R = 0.00704


def _ammonia_conditions(state_vars):
    """(total ammonia mg/L, pH, temperature) of the segment, or None."""
    _find_by_kind = _state._find_by_kind
    _find_driver_value = _state._find_driver_value
    sv = _find_by_kind(state_vars, _c.KIND_AMMONIA)
    ph = _find_driver_value(state_vars, "ph")
    temp = _find_driver_value(state_vars, "temperature")
    if sv is None or ph is None or temp is None:
        return None
    return sv.value, ph, temp


def ammonia_frac(lc50: float, ionized: bool, total: float, ph: float, temp: float) -> float:
    """TAnimal.AmmoniaMortality's CumFracNow: the animal's Ammonia_LC50
    (total ammonia at pH 8) turned into an LC50 of NH4+ or of NH3 at this
    pH (pHt 7.204, R 0.00704), and the external Weibull with slope factor
    0.7 at this concentration of the form, NH3 = total / (1 + 10^(pKh -
    pH)), pKh = 0.09018 + 2729.92 / T(K)."""
    pht, r = AMMONIA_PHT, AMMONIA_R
    base = lc50 / (r / (1.0 + 10.0 ** (pht - 8.0)) + 1.0 / (1.0 + 10.0 ** (8.0 - pht)))
    if ionized:
        form_lc50 = base * (1.0 / (1.0 + 10.0 ** (ph - pht)))
    else:
        form_lc50 = base * (r / (1.0 + 10.0 ** (pht - ph)))
    pkh = 0.09018 + 2729.92 / (273.16 + temp)
    unionized = total / (1.0 + 10.0 ** (pkh - ph))
    conc = max(total - unionized if ionized else unionized, 0.0)
    slope = 0.7 / form_lc50
    eta = (-2.0 * form_lc50 * slope) / math.log(0.5)
    k = -math.log(0.5) / form_lc50 ** eta
    return 1.0 - math.exp(-k * conc ** eta)


def _internal(organism, tox, record, chem, effect: ToxEffect, env, index: int, day: float,
              is_animal: bool) -> tuple:
    """Calculate_Internal_Toxicity: (CumFracNow, RedGrowth, RedRepro,
    FracPhoto) from the organism's own ppb (dry) and its time-varying
    LethalConc, by the Weibull cumulative curve. 1 - exp(-x) is taken as
    -expm1(-x): far below LethalConc x is ~1e-17 and a double would round
    it to 0 where Windows' extended precision does not."""
    lc50 = record.lc50 or 0.0
    if lc50 < TINY:
        return 0.0, 0.0, 0.0, 1.0
    shape = chem.params.weibull_shape
    if not shape or shape <= 0:
        return 0.0, 0.0, 0.0, 1.0
    if (tox.value or 0.0) <= 0.0 or organism.value <= 0.0:
        return 0.0, 0.0, 0.0, 1.0
    ppb = tox.value / organism.value * 1e6
    t_elapsed = _t_elapsed(env, index, day)
    if is_animal:
        life_span = organism.params.life_span or 0.0
        if life_span > 0 and t_elapsed > life_span:
            t_elapsed = life_span
        k2 = (record.entered_k2 or 0.0) + (record.bio_rate_const or 0.0)
    else:
        k2 = (record.k2 or 0.0) + (record.bio_rate_const or 0.0)
    if ppb <= 0.0 or t_elapsed == 0.0:
        return 0.0, 0.0, 0.0, 1.0
    lc_inf = effect.lc_infinite
    if k2 < TINY or t_elapsed > 4.605 / k2:
        lethal = lc_inf
    elif (1.0 - math.exp(-k2 * t_elapsed)) < 0.0001:
        lethal = lc_inf / 0.0001
    else:
        lethal = lc_inf / (1.0 - math.exp(-k2 * t_elapsed))
    rg = rr = 0.0
    fp = 1.0
    if lethal == 0:
        return (1.0 if ppb > 0 else 0.0), rg, rr, fp
    if ppb / lethal > 70:
        return 1.0, rg, rr, fp
    cum = -math.expm1(-((ppb / lethal) ** (1.0 / shape)))
    if cum > 0.95:
        cum = 1.0
    if is_animal:
        af_g = (record.ec50_growth or 0.0) / lc50
        af_r = (record.ec50_repro or 0.0) / lc50
        rg = 0.0 if af_g < TINY else -math.expm1(-((ppb / (lethal * af_g)) ** (1.0 / shape)))
        rr = 0.0 if af_r < TINY else -math.expm1(-((ppb / (lethal * af_r)) ** (1.0 / shape)))
    else:
        af_p = (getattr(record, "ec50_photo", 0.0) or 0.0) / lc50
        fp = 1.0 if af_p < TINY else math.exp(-((ppb / (lethal * af_p)) ** (1.0 / shape)))
    return cum, rg, rr, fp


def _weibull_external(ec50: float, slope_factor: float, water: float) -> float:
    slope = slope_factor / ec50
    eta = (-2.0 * ec50 * slope) / math.log(0.5)
    k = -math.log(0.5) / ec50 ** eta
    return -math.expm1(-k * water ** eta)


def _external(record, chem, water: float, is_animal: bool) -> tuple:
    """Calculate_External_Toxicity: the same effects from the water's
    toxicant, with the chemical's (or the record's) slope factor."""
    slope = chem.params.weibull_slope_factor or 0.0
    if (record.lc50_slope or 0.0) > TINY:
        slope = record.lc50_slope
    if slope <= 0 or water < 0:
        return 0.0, 0.0, 0.0, 1.0
    lc50 = record.lc50 or 0.0
    cum = _weibull_external(lc50, slope, water) if lc50 > TINY else 0.0
    rg = rr = 0.0
    fp = 1.0
    if is_animal:
        if (record.ec50_growth or 0.0) >= TINY:
            rg = _weibull_external(record.ec50_growth, slope, water)
        if (record.ec50_repro or 0.0) >= TINY:
            rr = _weibull_external(record.ec50_repro, slope, water)
    elif (getattr(record, "ec50_photo", 0.0) or 0.0) >= TINY:
        fp = 1.0 - _weibull_external(record.ec50_photo, slope, water)
    return cum, rg, rr, fp


def after_step(state_vars, h: float, day: float, latitude: float | None) -> None:
    """DoThisEveryStep: Resistant and PrevFracKill advance by the step's
    Cash-Karp-weighted changes x h (only when positive; Resistant at most
    1), from the accepted step's six derivative evaluations (the last six
    recorded); at midwinter (1 January, 2 July south of the equator) both
    and the first exposure are reset."""
    for sv in state_vars:
        stages = getattr(sv, "tox_stages", None)
        effects = getattr(sv, "tox_effects", None)
        if effects is None or stages is None:
            continue
        last = stages[-6:] if len(stages) >= 6 else stages[-1:]
        weights = CASH_KARP_C if len(last) == 6 else (1.0,)
        for index, effect in effects.items():
            w_cum = sum(w * s.get(index, (0.0, 0.0))[1] for w, s in zip(weights, last)) * h
            w_res = sum(w * s.get(index, (0.0, 0.0))[0] for w, s in zip(weights, last)) * h
            if w_cum > 0:
                effect.prev_frac_kill += w_cum
            if w_res > 0:
                effect.resistant = min(1.0, effect.resistant + w_res)
        sv.tox_stages = []


def midwinter_reset(state_vars, env, t) -> None:
    """At midwinter (Julian day 1, or 182 south of the equator) Windows
    forgets the resistance, the kill and the first exposure."""
    from datetime import timedelta
    midwinter = 182 if (getattr(env, "latitude", None) or 0.0) < 0.0 else 1
    # A step ending on midnight still belongs to the day it ran through:
    # Windows' steps do not stop at days, and one that ends just past
    # midnight is followed by the reset only from its successor on.
    if (t - timedelta(seconds=1)).timetuple().tm_yday != midwinter:
        return
    for sv in state_vars:
        for effect in (getattr(sv, "tox_effects", None) or {}).values():
            effect.prev_frac_kill = 0.0
            effect.resistant = 0.0
    home = env.other if getattr(env, "segment", "epi") == "hypo" and env.other is not None else env
    home.first_exposure = {}


# Bound once, not per call (packet P1.2, item 3); at the end of the module so
# that circular imports resolve whichever module is loaded first.
from . import classify as _c  # noqa: E402
from . import core as _core  # noqa: E402
from . import state as _state  # noqa: E402
