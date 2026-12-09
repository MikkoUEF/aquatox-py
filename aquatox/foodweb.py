# aquatox/foodweb.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: animal.inc, global.pas.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import re

from .typing_ext import Date
from .state import Biota, Detritus, _find_driver_value, is_areal
from . import nutrient_cycling as _nutrient_cycling


@dataclass(frozen=True)
class FoodWebInteraction:
    predator: str
    prey: str
    observations: int
    params: Sequence[Optional[float]]
    diet_percent: Optional[float]
    habitat_code: Optional[int]
    egestion_coeff: Optional[float] = None


@dataclass
class FoodWeb:
    interactions: List[FoodWebInteraction]
    default_assimilation: float = 0.7
    preference_source: str = "diet_percent"
    _predator_index: Dict[str, List[FoodWebInteraction]] = field(default_factory=dict, init=False)
    _predator_index_norm: Dict[str, List[FoodWebInteraction]] = field(default_factory=dict, init=False)
    # Populated fresh on every compute_rates() call (packet D5), read back by
    # Animal.rate() for eq. (111)'s SpecDynAction -- valid because the
    # solver always calls compute_rates() once per stage immediately before
    # calling every state variable's own rate() for that same stage
    # (ODESolver._make_rate_fn), so this is never stale when read.
    last_consumption: Dict[str, float] = field(default_factory=dict, init=False)
    last_defecation: Dict[str, float] = field(default_factory=dict, init=False)
    last_ingestion: Dict[Tuple[str, str], float] = field(default_factory=dict, init=False)
    # N and P in what each predator ate (TAnimal NitrCons/PhosCons), for
    # the predation term of nutrient remineralization (CLAUDE.md 5.50).
    last_nutrient_consumption: Dict[str, Dict[str, float]] = field(default_factory=dict, init=False)
    # Organic matter eaten from the diagenesis bed, by sedimented-detritus
    # prey name (aquatox.diagenesis.PREY_NAMES), g/m3 water/d.
    last_diagenesis_predation: Dict[str, float] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        for interaction in self.interactions:
            self._predator_index.setdefault(interaction.predator, []).append(interaction)
            norm = _normalize_name(interaction.predator)
            self._predator_index_norm.setdefault(norm, []).append(interaction)

    @classmethod
    def from_interspecies_csv(cls, path: str) -> "FoodWeb":
        import csv

        interactions: List[FoodWebInteraction] = []
        with open(path, "r", encoding="utf-8", errors="ignore", newline="") as handle:
            reader = csv.reader(handle)
            for row in reader:
                if not row or len(row) < 3:
                    continue
                predator = row[0].strip()
                prey = row[1].strip()
                observations = _parse_int(row[2])
                params = [_parse_float(token) for token in row[3:18]]
                diet_percent = _parse_float(row[18]) if len(row) > 18 else None
                habitat_code = _parse_int(row[19]) if len(row) > 19 else None
                interactions.append(
                    FoodWebInteraction(
                        predator=predator,
                        prey=prey,
                        observations=observations,
                        params=params,
                        diet_percent=diet_percent,
                        habitat_code=habitat_code,
                        egestion_coeff=None,
                    )
                )
        return cls(interactions=interactions)

    def compute_rates(
        self,
        t: Date,
        dt_days: float,
        env,
        state_vars: Iterable,
    ) -> Dict[str, float]:
        del dt_days
        state_vars = list(state_vars)
        rates: Dict[str, float] = {}
        self.last_consumption = {}
        self.last_defecation = {}
        self.last_nutrient_consumption = {}
        # Corrected mode (packet H13.2): each predator's faeces' N and P and
        # labile share; empty in Aquatox mode.
        self.last_faeces = {}
        self.last_diagenesis_predation = {}
        # IngestSpecies per (predator, prey), mg/L/d: the toxicant chain's
        # dietary uptake and predation carry each prey's toxicant with it
        # (TAlgae_ZooTox.SumDietUptake, TAnimal.DefecationTox).
        self.last_ingestion = {}
        sed_cache: dict = {}
        by_name = {sv.name: sv for sv in state_vars}
        by_norm = {_normalize_name(sv.name): sv for sv in state_vars}
        diagenesis = getattr(env, "diagenesis", None) if env is not None else None
        proxy_ids = set()
        if diagenesis is not None:
            # Deposit feeders eat Diagenesis_Detr in place of sedimented
            # detritus (animal.inc; CLAUDE.md 5.61).

            for name, proxy in _diagenesis.prey_proxies(diagenesis, state_vars, env).items():
                by_name.setdefault(name, proxy)
                by_norm.setdefault(_normalize_name(name), proxy)
                proxy_ids.add(id(proxy))
        temperature = _find_driver_value(state_vars, "temperature")
        defecation_sinks = _defecation_sinks(state_vars)
        corrected = _modes.is_corrected(env)
        if corrected:
            faeces_to = "sediment" if defecation_sinks else ("diagenesis" if diagenesis is not None else "none")
            faeces_lab = {"N": env.n2org_lab or 0.0, "P": env.p2org_lab or 0.0}
            faeces_refr = {"N": env.n2org_refr or 0.0, "P": env.p2org_refr or 0.0}
        # Each prey's N and P per organic matter, once per evaluation
        # rather than once per predator that eats it (packet P1.2).
        prey_ratios: Dict[Tuple[int, str], Optional[float]] = {}

        for predator_name, interactions in self._predator_index.items():
            predator = by_name.get(predator_name)
            if predator is None:
                predator = by_norm.get(_normalize_name(predator_name))
            if predator is None:
                continue
            consumption_rate = _effective_consumption_rate(predator, temperature)
            if consumption_rate <= 0.0:
                continue

            preferences = getattr(predator, "feeding_prefs", {}) or {}
            weights = _build_weights(
                interactions=interactions,
                preferences=preferences,
                preference_source=self.preference_source,
            )
            egestion_map = _build_egestion_map(interactions)
            if not weights:
                continue

            # eq. (95): Food = Biomass - BMin (refuge terms -- macrophyte/
            # oyster/marsh/burrow hiding -- are not implemented anywhere in
            # this project yet, CLAUDE.md 5.41/H3, so they are omitted here
            # too, not silently assumed to be 1.0 versus some other value;
            # BMin alone is the real, checked fix this packet applies).
            # BMin is the minimum prey biomass a predator will forage at
            # all -- floored at 0, a predator cannot un-eat.
            predator_params = getattr(predator, "params", None)
            b_min = getattr(predator_params, "b_min", None) if predator_params is not None else None
            b_min = b_min if b_min is not None else 0.0
            # TAnimal.BMin_in_mg_L: BMin is g/m2 for fish and zoobenthos,
            # converted to g/m3 like their biomass (CLAUDE.md 5.49).
            if env is not None and is_areal(predator):
                b_min *= env.areal_to_volumetric()

            weighted_prey = []
            total_weight = 0.0
            sum_pref = 0.0
            for prey_name, weight in weights.items():
                prey = by_name.get(prey_name)
                if prey is None:
                    prey = by_norm.get(_normalize_name(prey_name))
                if prey is None or weight <= 0.0:
                    continue
                food = max(prey.value - b_min, 0.0)
                if food <= 0.0:
                    continue
                scaled = weight * food
                weighted_prey.append((prey, scaled, food))
                total_weight += scaled
                sum_pref += weight
            if total_weight <= 0.0:
                continue
            # eq. (97), adaptive preferences: the preferences are normalized
            # over the prey present above BMin this time step. Windows'
            # consumption of Rotifer, Daphnia and Cladoceran reproduces only
            # with it (CLAUDE.md 5.52).
            total_weight /= sum_pref
            weighted_prey = [(prey, scaled / sum_pref, food) for prey, scaled, food in weighted_prey]

            # eq. (94): SatFeeding saturation-kinetics. Distributing a
            # ceiling ingestion (CMax*TCorr*Biomass_pred) by weighted
            # fraction, after first scaling that ceiling by
            # total_weight/(total_weight+FHalfSat), is algebraically
            # identical to computing eq. (94)'s SatFeeding per prey item
            # directly (both reduce to weight*food/(total_weight+FHalfSat)
            # per prey) -- done this way so the existing fraction-based
            # distribution loop below needs no other change. Without this
            # denominator term, a predator kept eating a near-fixed
            # absolute amount from a shrinking prey pool regardless of how
            # scarce that prey had become -- CLAUDE.md 5.41/H1's own
            # measured finding (predation on Cyclotella nana saturating at
            # -1.0/d, 100% of standing biomass consumed per day, where the
            # real Windows reference shows exactly 0.0 throughout).
            f_half_sat = getattr(predator_params, "f_half_sat", None) if predator_params is not None else None
            half_sat = f_half_sat if f_half_sat is not None else 0.0
            sat_feeding = total_weight / (total_weight + half_sat) if (total_weight + half_sat) > 0.0 else 0.0

            ingestion = consumption_rate * sat_feeding * max(predator.value, 0.0)
            # RedGrow: low oxygen reduces feeding (TAnimal.IngestSpecies,
            # O2EffectFrac(O2Growth_Red); CLAUDE.md 5.79).
            if env is not None:
                red_grow = min(1.0, 0.2 * toxic_red_growth(predator, env)
                               + _low_oxygen.animal_effect(predator, _low_oxygen.GROWTH, env, t, state_vars))
                ingestion *= 1.0 - red_grow
            if ingestion <= 0.0:
                continue

            predator_gain = 0.0
            total_consumed = 0.0
            total_egested = 0.0
            nutrient_eaten = {"N": 0.0, "P": 0.0}
            nutrient_assimilated = {"N": 0.0, "P": 0.0}
            # The same for every prey of this predator (packet P1.2).
            agg_rg = toxic_red_growth(predator, env)
            diluted = env is not None and getattr(predator_params, "guild_taxa", None) in DILUTED_GUILDS
            default_assimilation = getattr(predator, "assimilation_eff", self.default_assimilation)
            for prey, scaled, food in weighted_prey:
                # FoodDilution scales Food in IngestS's numerator and in its
                # cap, not SumPrey in the denominator (animal.inc :1494-1504).
                dilution = (food_dilution(predator_params, food, env, t, state_vars, sed_cache)
                            if diluted and food > TINY else 1.0)
                fraction = scaled * dilution / total_weight
                consumed = ingestion * fraction
                # "If IngestS > Food then IngestS := Food" (TAnimal.IngestSpecies).
                consumed = min(consumed, food * dilution)
                if consumed <= 0.0:
                    continue
                rates[prey.name] = rates.get(prey.name, 0.0) - consumed
                key = (predator.name, prey.name)
                self.last_ingestion[key] = self.last_ingestion.get(key, 0.0) + consumed
                if id(prey) in proxy_ids:
                    self.last_diagenesis_predation[prey.name] = (
                        self.last_diagenesis_predation.get(prey.name, 0.0) + consumed
                    )
                egestion_coeff = egestion_map.get(prey.name)
                if egestion_coeff is None:
                    assimilation_eff = default_assimilation
                else:
                    assimilation_eff = 1.0 - max(0.0, min(egestion_coeff, 1.0))
                # IncrEgest (TAnimal.EatEgest): a toxicant's growth
                # reduction adds (1 - EgestCoeff) x 0.8 x AggRG of the
                # ingestion it would have had without the reduction.
                extra_egest = 0.0
                if agg_rg > 0.0:
                    extra_egest = consumed / (1.0 - 0.2 * agg_rg) * assimilation_eff * 0.8 * agg_rg
                predator_gain += consumed * assimilation_eff - extra_egest
                total_consumed += consumed
                if env is not None:
                    for nutrient in nutrient_eaten:
                        rkey = (id(prey), nutrient)
                        if rkey in prey_ratios:
                            ratio = prey_ratios[rkey]
                        else:
                            ratio = prey_ratios[rkey] = _nutrient_cycling.organism_ratio(prey, env, nutrient)
                        if ratio is not None:
                            nutrient_eaten[nutrient] += consumed * ratio
                            nutrient_assimilated[nutrient] += (consumed * assimilation_eff - extra_egest) * ratio
                total_egested += consumed * (1.0 - assimilation_eff) + extra_egest

            labile_share = DEF2_SED_LAB_DETR
            if corrected and total_consumed > 0.0:
                body = {n: _nutrient_cycling.organism_ratio(predator, env, n) for n in ("N", "P")}
                predator_gain, total_egested, labile_share, faeces = _corrected.consumer_balance(
                    total_consumed, predator_gain, nutrient_eaten, nutrient_assimilated, body,
                    faeces_to, faeces_lab, faeces_refr, DEF2_SED_LAB_DETR)
                self.last_faeces[predator.name] = {**faeces, "labile": labile_share}

            if predator_gain > 0.0:
                rates[predator.name] = rates.get(predator.name, 0.0) + predator_gain
            if total_consumed > 0.0:
                self.last_consumption[predator.name] = total_consumed
                self.last_defecation[predator.name] = total_egested
                self.last_nutrient_consumption[predator.name] = nutrient_eaten
                # Eq. (98)'s Defecation is "treated as a source of detritus
                # by the model" (eq. 151/153-154) -- crediting it closes a
                # real mass-balance gap C1 (CLAUDE.md 5.16) flagged as
                # blocked on chapter 4's rates not existing yet: "detrital
                # formation... needs chapter 4's biota rates, which are
                # still placeholders." They no longer are (D1-D5).
                for sink, fraction in defecation_sinks:
                    if corrected:
                        fraction = labile_share if sink.type == "labile" else 1.0 - labile_share
                    rates[sink.name] = rates.get(sink.name, 0.0) + total_egested * fraction

        return rates

    def build_foodweb_matrices(
        self,
        state_vars: Iterable,
    ) -> Tuple[List[str], List[List[Optional[float]]], List[List[Optional[float]]]]:
        organisms = [sv for sv in state_vars if isinstance(sv, Biota)]
        names = [sv.name for sv in organisms]
        name_set = set(names)
        name_by_obj = {sv.name: sv for sv in organisms}
        index_by_name = {name: idx for idx, name in enumerate(names)}
        name_by_norm = {_normalize_name(name): name for name in names}

        preferences: List[List[Optional[float]]] = [
            [None for _ in names] for _ in names
        ]
        egestion: List[List[Optional[float]]] = [
            [None for _ in names] for _ in names
        ]

        for predator_name in names:
            interactions = self._predator_index.get(predator_name, [])
            if not interactions:
                interactions = self._predator_index_norm.get(_normalize_name(predator_name), [])
            predator = name_by_obj[predator_name]
            preferences_map = getattr(predator, "feeding_prefs", {}) or {}
            weights = _build_weights(
                interactions=interactions,
                preferences=preferences_map,
                preference_source=self.preference_source,
            )
            if not weights:
                continue
            row_idx = index_by_name[predator_name]
            for prey_name, weight in weights.items():
                target_prey = prey_name if prey_name in name_set else name_by_norm.get(_normalize_name(prey_name))
                if not target_prey:
                    continue
                egestion_coeff = None
                for interaction in interactions:
                    if _normalize_name(interaction.prey) == _normalize_name(target_prey):
                        egestion_coeff = interaction.egestion_coeff
                        break
                if egestion_coeff is None:
                    assimilation_eff = getattr(predator, "assimilation_eff", self.default_assimilation)
                    egestion_coeff = 1.0 - max(0.0, min(assimilation_eff, 1.0))
                col_idx = index_by_name[target_prey]
                preferences[row_idx][col_idx] = weight
                egestion[row_idx][col_idx] = egestion_coeff

        return names, preferences, egestion


#: Windows' Tiny (global.pas).
TINY = 5.0e-19

#: Guild_Taxa whose food FoodDilution dilutes, as Windows spells them.
SUSPENSION_GUILDS = frozenset({"Susp Feeder", "Clam"})
BENTHIC_GUILDS = frozenset({"Sed Feeder", "Snail", "Grazer"})
DILUTED_GUILDS = SUSPENSION_GUILDS | BENTHIC_GUILDS


def food_dilution(params, food: float, env, t, state_vars, sed_cache: Optional[dict] = None) -> float:
    """TAnimal.IngestSpecies' FoodDilution (animal.inc :1426-1465, AQUATOX
    3.2): ``FdSub / (FdSub + Sed * (1 - Sorting))``, 1 when Sed <= 0.

    Suspension feeders and clams: Sed is InorgSedConc (mg/L) less sand and
    NonCohesives2, FdSub the food (mg/L). Sediment feeders (PConstant 0.001),
    snails and grazers (0.01): Sed = InorgSedDep * 1000 * PConstant (g/m2),
    FdSub = Food * Volume / SurfArea (g/m2). Every other guild: 1.
       ``sed_cache`` (a dict kept for one evaluation) holds the sediment
    terms, which do not depend on the predator or its prey.
    """
    guild = getattr(params, "guild_taxa", None)
    if env is None or guild not in DILUTED_GUILDS:
        return 1.0
    sorting = getattr(params, "sorting", None) or 0.0
    fd_sub = food
    if sed_cache is None:
        sed_cache = {}
    if guild in SUSPENSION_GUILDS:
        sed = sed_cache.get("susp")
        if sed is None:
            sed = env.inorganic_sediment(t, state_vars)
            sand = sum(
                sv.value for sv in state_vars
                if getattr(getattr(sv, "structure", None), "n_state", None) == 49
                and getattr(sv, "layer", "water") == "water"
            )
            if sand > 0.0:
                sed -= sand
            sed_cache["susp"] = sed
    else:
        p_constant = 0.001 if guild == "Sed Feeder" else 0.01
        dep = sed_cache.get("dep")
        if dep is None:
            dep = sed_cache["dep"] = env.inorg_sed_dep(t, state_vars)
        sed = dep * 1000.0 * p_constant
        area = env.area or 0.0
        if area <= 0.0:
            return 1.0
        fd_sub = food * env.volume / area
    if sed <= 0.0:
        return 1.0
    return fd_sub / (fd_sub + sed * (1.0 - sorting))


def _effective_consumption_rate(predator, temperature: Optional[float]) -> float:
    """CMax (direct, eq. 92, or allometric, eq. 93) times TCorr (Stroganov
    temperature response, eq. 58-63/59, shared with algae) -- the real
    ingestion-rate ceiling for a predator with a classified
    ``AnimalParams`` (packets D4/D5). Falls back to the plain
    ``consumption_rate`` attribute (0.0 unless a caller sets it directly,
    e.g. a synthetic test) when there is no ``params`` or no temperature
    reading yet."""
    params = getattr(predator, "params", None)
    fallback = getattr(predator, "consumption_rate", 0.0)
    if params is None or temperature is None:
        return fallback
    if None in (params.q10, params.t_opt, params.t_max, params.t_ref):
        return fallback

    t_corr = _ps.temp_correction(temperature, params.t_opt, params.t_max, params.q10, params.t_ref)
    if params.use_allom_c and params.ca is not None and params.cb is not None and params.mean_weight:
        c_max = params.ca * params.mean_weight ** params.cb
    else:
        c_max = params.c_max if params.c_max is not None else 0.0
    return c_max * t_corr


# AQUATOX's source, global.pas: "Defecation that is labile".
DEF2_SED_LAB_DETR = 0.5


def _defecation_sinks(state_vars) -> List[Tuple[Detritus, float]]:
    """Where eq. (98)'s Defecation goes: in AQUATOX's source all of it is
    sedimented detritus (TDetritus.SedDetritalFormation), half labile and
    half refractory (Def2SedLabDetr). CLAUDE.md 5.48."""
    sinks = []
    for sv in state_vars:
        if isinstance(sv, Detritus) and sv.layer == "sediment":
            fraction = DEF2_SED_LAB_DETR if sv.type == "labile" else 1.0 - DEF2_SED_LAB_DETR
            sinks.append((sv, fraction))
    return sinks


def toxic_red_growth(animal, env) -> float:
    """AggregateRedGrowth: the sum over toxicants of RedGrowth, at most 1
    (chapter 9, aquatox.ecotoxicology.stage_effects; CLAUDE.md 5.82)."""
    effects = (getattr(env, "tox_effects", None) or {}).get(animal.name) if env is not None else None
    return effects["red_growth"] if effects else 0.0


def _build_weights(
    interactions: Iterable[FoodWebInteraction],
    preferences: Dict[str, float],
    preference_source: str,
) -> Dict[str, float]:
    if preferences:
        return {prey: weight for prey, weight in preferences.items() if weight is not None}

    weights: Dict[str, float] = {}
    for interaction in interactions:
        weight = None
        if preference_source == "diet_percent":
            weight = interaction.diet_percent
        elif preference_source == "observations":
            weight = float(interaction.observations)
        else:
            weight = interaction.diet_percent if interaction.diet_percent is not None else float(interaction.observations)
        if weight is None:
            continue
        weights[interaction.prey] = weight
    return weights


def _build_egestion_map(
    interactions: Iterable[FoodWebInteraction],
) -> Dict[str, Optional[float]]:
    mapping: Dict[str, Optional[float]] = {}
    for interaction in interactions:
        if interaction.egestion_coeff is None:
            continue
        mapping[interaction.prey] = interaction.egestion_coeff
    return mapping


def _parse_float(raw: str) -> Optional[float]:
    token = raw.strip()
    if not token or token.lower() in ("na", "nan"):
        return None
    try:
        return float(token)
    except ValueError:
        return None


def _parse_int(raw: str) -> int:
    token = raw.strip()
    if not token or token.lower() in ("na", "nan"):
        return 0
    try:
        return int(float(token))
    except ValueError:
        return 0


#: ``_normalize_name``'s answers: a study has a few dozen names, and the
#: food web asks about them ~70 times per evaluation (packet P1.2).
_NORMALIZED: Dict[str, str] = {}


def _normalize_name(text: str) -> str:
    out = _NORMALIZED.get(text)
    if out is None:
        lowered = text.strip().lower()
        lowered = re.sub(r"[()]", "", lowered)
        lowered = re.sub(r"[^a-z0-9]+", " ", lowered)
        lowered = re.sub(r"\s+", " ", lowered)
        out = _NORMALIZED[text] = lowered.strip()
    return out


# Bound once, not per call (packet P1.2, item 3); at the end of the module so
# that circular imports resolve whichever module is loaded first.
from . import diagenesis as _diagenesis  # noqa: E402
from . import low_oxygen as _low_oxygen  # noqa: E402
from . import photosynthesis as _ps  # noqa: E402
from . import corrected as _corrected  # noqa: E402
from . import modes as _modes  # noqa: E402
