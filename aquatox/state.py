# aquatox/state.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: AQSTUDY.inc, reminerl.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
from datetime import datetime as Date

from .hydraulics import record_washout as _record_washout
from .core import Environment, StateVariable as _StateVariableBase
from . import classify as _classify
from . import remineralization as _remin

# ---------------------------
# Base StateVariable (per UML)
# ---------------------------
@dataclass
class StateVariable(_StateVariableBase):
    name: str
    value: float        # current mass/conc
    units: str

    # Structural identity from the scenario file (wrapper class, ObjID,
    # SVType), assigned by ScenarioIO after construction. Deliberately a plain
    # class attribute rather than a dataclass field: a defaulted field on the
    # base class would forbid the required fields that subclasses declare.
    structure = None

    # The variable's LoadingsRecord -- inflow, point source, direct
    # precipitation and non-point source, each a constant or a time series
    # (aquatox.loadings.LoadingRecord). Assigned by ScenarioIO, for the same
    # reason as `structure`.
    loadings = None

    # Total N / Total P loading flags where the file writes them (nitrate and
    # phosphorus only); aquatox.loadings.TotalNutrientFlags, manual 5.4.
    nutrient_flags = None

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        # Abstract in UML; default no change for base
        return 0.0

# ---------------------------
# Nutrient (per UML)
# ---------------------------
@dataclass
class Nutrient(StateVariable):
    form: str  # e.g. "NH4","NO3","PO4","O2","CO2"

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        # Stage-1 placeholder: no internal reactions; external processes will come later
        # Keep zero so tests can assert stability.
        return 0.0

#: Where in a state-variable list a kind or driver was last found, by
#: (id of the list, attribute, value): every derivative evaluation looks
#: the same few up tens of thousands of times a year (CLAUDE.md 5.86, I6).
#: A hit is the very object found before, at the same place in the list
#: (packet P1.2), so a reused id cannot mislead; otherwise the list is
#: searched again.
_LOOKUP: Dict[tuple, tuple] = {}


def _find_by(state_vars, attribute: str, value: str):
    key = (id(state_vars), attribute, value)
    hit = _LOOKUP.get(key)
    if hit is not None:
        index, sv = hit
        if index < len(state_vars) and state_vars[index] is sv:
            return sv
    for index, sv in enumerate(state_vars):
        structure = getattr(sv, "structure", None)
        if structure is not None and getattr(structure, attribute) == value:
            if len(_LOOKUP) > 100000:
                _LOOKUP.clear()
            _LOOKUP[key] = (index, sv)
            return sv
    return None


def _find_by_kind(state_vars: List["StateVariable"], kind: str):
    return _find_by(state_vars, "kind", kind)


def _find_driver_value(state_vars: List["StateVariable"], driver: str) -> float | None:
    sv = _find_by(state_vars, "driver", driver)
    return sv.value if sv is not None else None


def is_areal(sv: "StateVariable") -> bool:
    """Whether AQUATOX's source keeps this variable in g/m3 internally while
    the file and the output use g/m2 (TStates.Convert_g_m2_to_mg_L): fish,
    benthic invertebrates and insects, periphyton and macrophytes, and
    sedimented detritus. CLAUDE.md 5.49."""
    if isinstance(sv, Detritus):
        return sv.layer == "sediment"
    params = getattr(sv, "params", None)
    if isinstance(sv, Plant):
        return params is not None and params.plant_type not in (None, "Phytoplankton")
    if isinstance(sv, Animal):
        animal_type = (getattr(params, "animal_type", None) or "").strip().lower()
        return animal_type in ("fish", "benthic invert.", "benthic insect")
    return False


# Windows' AllVariables ordinals bounding Perform_Dilute_or_Concentrate
# (AQSTUDY.inc :3940-3960): H2OTox1..H2OTox20, Ammonia..SuspLabDetr and
# Diatoms1..Fish15.
_DILUTE_RANGES = ((0, 19), (20, 56), (59, 143))


def dilutes_with_volume(sv: "StateVariable") -> bool:
    """Whether Windows divides this state by NewVolume / Vol_Prev_Step
    after every step: water-column (layer 0) states of type StV from the
    toxicants, nutrients through suspended detritus (sedimented detritus
    included; buried, pore water and bed layers not) and all biota. A
    toxicant in a carrier (ug/L, 5.81) is not a StV state, and Windows does
    not dilute it. CLAUDE.md 5.73."""
    structure = getattr(sv, "structure", None)
    if structure is None or structure.n_state is None:
        return False
    if (structure.layer or 0) != 0 or (structure.sv_type or 0) != 0:
        return False
    if structure.kind == _classify.KIND_SOLIDS:
        return False   # set from its TSS series every day
    return any(lo <= structure.n_state <= hi for lo, hi in _DILUTE_RANGES)


def is_fish(sv: "StateVariable") -> bool:
    params = getattr(sv, "params", None)
    return isinstance(sv, Animal) and (getattr(params, "animal_type", None) or "").strip().lower() == "fish"


# ---------------------------
# Detritus (per UML)
# ---------------------------
@dataclass
class Detritus(StateVariable):
    type: str   # "labile" | "refractory"
    layer: str  # "water" | "sediment" | "buried"
    # "dissolved" | "particulate" for the four water-column compartments
    # (CLAUDE.md 5.48); None for sedimented and buried detritus.
    phase: str | None = None

    def colonization_target(self, state_vars: List["StateVariable"]) -> "Detritus | None":
        """The labile compartment this refractory one colonizes into. In
        AQUATOX's source both dissolved and particulate refractory detritus
        colonize into *particulate* labile detritus (TSuspendedDetr.Derivative
        adds both to SuspLabDetr); sedimented refractory into sedimented
        labile."""
        want_phase = "particulate" if self.layer == "water" else None
        for sv in state_vars:
            if (
                isinstance(sv, Detritus)
                and sv.type == "labile"
                and sv.layer == self.layer
                and sv.phase == want_phase
            ):
                return sv
        return None

    def colonization(self, state_vars: List["StateVariable"], env: Environment) -> float:
        """TDetritus.Colonization in AQUATOX's source (manual eq. 156), g/m3.d,
        for a refractory compartment. The source differs from the printed
        eq. (156)-(162) in two ways, and Windows follows the source: the
        nitrogen limitation is commented out (NLimit = 1), and the oxygen
        term is O2/(0.75 + O2) with no anaerobic floor (0.001 for sedimented
        refractory detritus above 50 g/m3). CLAUDE.md 5.48. In Corrected
        mode the nutrient limitation is back, for N and P
        (``corrected.colonization_limit``, packet H13.3)."""
        if self.type != "refractory" or self.layer == "buried" or self.value <= 0.0:
            return 0.0
        if env.colonize_max is None or env.remin_t_opt is None or env.remin_t_max is None:
            return 0.0
        temp = _find_driver_value(state_vars, "temperature")
        ph = _find_driver_value(state_vars, "ph")
        if temp is None or ph is None:
            return 0.0
        oxygen_sv = _find_by_kind(state_vars, _classify.KIND_OXYGEN)
        if self.layer == "sediment" and self.value > 50.0:
            do_corr = 0.001
        elif oxygen_sv is None:
            do_corr = 1.0
        else:
            do_corr = oxygen_sv.value / (0.75 + oxygen_sv.value)
        temp_corr = _remin.temperature_correction(temp, env.remin_t_opt, env.remin_t_max)
        ph_corr = _remin.ph_correction(ph, env.remin_ph_min, env.remin_ph_max)
        n_limit = 1.0
        if _modes.is_corrected(env):
            # Packet H13.3: limited by the N and P it takes from the water.
            ammonia = _find_by_kind(state_vars, _classify.KIND_AMMONIA)
            nitrate = _find_by_kind(state_vars, _classify.KIND_NITRATE)
            phosphate = _find_by_kind(state_vars, _classify.KIND_PHOSPHORUS)
            n_limit = _corrected.colonization_limit(
                ammonia.value if ammonia is not None else 0.0,
                nitrate.value if nitrate is not None else 0.0,
                phosphate.value if phosphate is not None else None,
            )
        return _remin.colonization_rate(self.value, env.colonize_max, temp_corr, n_limit, ph_corr, do_corr)

    def decomposition(self, state_vars: List["StateVariable"], env: Environment) -> float:
        """TStateVariable.Decomposition (manual eq. 160-164), g/m3.d, for a
        labile compartment; 0 for refractory and buried detritus."""
        if self.type != "labile" or self.layer == "buried":
            return 0.0
        if env.decay_max_lab is None or env.remin_t_opt is None or env.remin_t_max is None:
            return 0.0
        temp = _find_driver_value(state_vars, "temperature")
        ph = _find_driver_value(state_vars, "ph")
        if temp is None or ph is None:
            return 0.0
        oxygen_sv = _find_by_kind(state_vars, _classify.KIND_OXYGEN)
        half_sat_o = (
            _remin.HALF_SAT_O_SEDIMENT if self.layer == "sediment" else _remin.HALF_SAT_O_WATER
        )
        do_corr = (
            _remin.do_correction(oxygen_sv.value, env.decay_max_lab, half_sat_o=half_sat_o)
            if oxygen_sv is not None else 1.0
        )
        temp_corr = _remin.temperature_correction(temp, env.remin_t_opt, env.remin_t_max)
        ph_corr = _remin.ph_correction(ph, env.remin_ph_min, env.remin_ph_max)
        return _remin.decomposition_rate(self.value, env.decay_max_lab, do_corr, temp_corr, ph_corr)

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        """Colonization and decomposition, manual 5.1 eq. 156-164, as
        AQUATOX's source wires them between the six detritus compartments
        (TSuspendedDetr/TDissDetr/TSedimentedDetr.Derivative):

        - refractory (dissolved, particulate, sedimented) loses colonization;
        - particulate labile gains the colonization of both water refractory
          compartments, sedimented labile that of sedimented refractory;
        - labile (dissolved, particulate, sedimented) loses decomposition.

        Water-column compartments also take their share of the detrital
        input record's loading and lose washout (Discharge/Volume x State,
        TStateVariable.Washout); particulate ones settle into the sedimented
        compartment of the same type (TSuspendedDetr.Sedimentation). Buried
        detritus does not colonize or decompose (eq. 148-149). Detrital
        formation is routed by the solver (aquatox.detrital_formation).
        CLAUDE.md 5.48.
        """

        if self.layer == "buried":
            # TBuriedDetr1.Derivative without sand-silt-clay (no deposition
            # or scour): the refractory bed gains DailyBurial, g/m2/d.
            if self.type != "refractory":
                return 0.0
            bed = _bed_detritus(state_vars, "refractory")
            if bed is None or not env.area:
                return 0.0
            return daily_burial(bed, env) * env.seg_volume() / env.area
        boundary = 0.0
        if self.layer == "water":
            boundary = env.water_detritus_loading(self, t)
            volume = env.seg_volume()
            if volume > 0:
                discharge = env.seg_discharge(t, dt)
                if discharge > 0:
                    boundary -= _record_washout(env, self.name, discharge * self.value / volume)
            sedimented = _df.sedimentation(self, t, dt, env, state_vars)
            boundary -= sedimented
            boundary += _df.resuspension(self, t, env, state_vars)
            # DetrSinkToHypo: the part landing in the hypolimnion's water
            # (aquatox.hypolimnion adds it there).
            to_hypo = _df.sink_to_hypo(sedimented, env)
            if to_hypo:
                env.sink_to_hypo[self.name] = to_hypo
        elif self.layer == "sediment":
            # Burial into the buried refractory layer, where it exists
            # (TSedimentedDetr.Derivative with PBD <> nil; CLAUDE.md 5.80).
            if self.type == "refractory" and any(
                isinstance(sv, Detritus) and sv.layer == "buried" and sv.type == "refractory"
                for sv in state_vars
            ):
                boundary -= daily_burial(self, env)
            for sv in state_vars:
                if isinstance(sv, Detritus) and sv.layer == "water" and sv.type == self.type:
                    sedimented = _df.sedimentation(sv, t, dt, env, state_vars)
                    boundary += sedimented - _df.sink_to_hypo(sedimented, env)
                    boundary -= _df.resuspension(sv, t, env, state_vars)
        if self.type == "refractory":
            return boundary - self.colonization(state_vars, env)
        colonization_in = 0.0
        for sv in state_vars:
            if (
                isinstance(sv, Detritus)
                and sv.type == "refractory"
                and sv.colonization_target(state_vars) is self
            ):
                colonization_in += sv.colonization(state_vars, env)
        return boundary + colonization_in - self.decomposition(state_vars, env)


def _bed_detritus(state_vars: List["StateVariable"], detritus_type: str) -> "Detritus | None":
    for sv in state_vars:
        if isinstance(sv, Detritus) and sv.layer == "sediment" and sv.type == detritus_type:
            return sv
    return None


def daily_burial(bed: Detritus, env: Environment) -> float:
    """TDetritus.DailyBurial (reminerl.inc :1385-1413), g/m3/d: sedimented
    refractory detritus above its initial level is buried, State -
    InitialCond x Area / Volume (the segment's bottom and volume while
    stratified), never negative; labile detritus is not buried."""
    if bed.type != "refractory" or bed.value <= 5e-19:
        return 0.0
    initial = getattr(bed, "initial_condition", None) or 0.0
    if env.split:
        area = env.seg_surface_area()
        volume = env.seg_volume()
    else:
        area = env.area
        volume = env.volume
    if not volume:
        return 0.0
    return max(0.0, bed.value - initial * area / volume)


def _nutrient_to_organic(detritus: Detritus, env: Environment, nutrient: str) -> float | None:
    """The N or P to organic-matter ratio of one detritus compartment
    (Remin record, Table 13): dissolved detritus has its own ratios,
    particulate and sedimented detritus share the lab/refr pair."""
    dissolved = detritus.phase == "dissolved"
    labile = detritus.type == "labile"
    key = {
        (True, True): "2org_diss_lab", (True, False): "2org_diss_refr",
        (False, True): "2org_lab", (False, False): "2org_refr",
    }[(dissolved, labile)]
    return getattr(env, ("n" if nutrient == "N" else "p") + key, None)


def _detrital_nutrient_flux(
    state_vars: List["StateVariable"],
    env: Environment,
    nutrient: str,
) -> float:
    """Net flux to Ammonia (``nutrient="N"``) or Phosphorus (``"P"``) from
    detritus decomposition and colonization: AQUATOX's SumDetrDecomp and
    NutrRelColonization (manual eq. 170/184).

    Decomposition of each labile compartment releases its own N2Org/P2Org
    times the rate. Colonization moves organic matter from a refractory
    compartment into labile particulate (or sedimented) detritus, which is
    richer in the nutrient, so it takes ``ratio(refractory) -
    ratio(labile)`` times the rate from the pool (a negative flux).

    Sedimented compartments credit the same water-column pool ("classic
    AQUATOX" without the optional diagenesis model).
    """
    net = 0.0
    for sv in state_vars:
        if not isinstance(sv, Detritus) or sv.layer == "buried":
            continue
        ratio = _nutrient_to_organic(sv, env, nutrient)
        if ratio is None:
            continue
        if sv.type == "labile":
            net += sv.decomposition(state_vars, env) * ratio
        else:
            target = sv.colonization_target(state_vars)
            if target is None:
                continue
            target_ratio = _nutrient_to_organic(target, env, nutrient)
            if target_ratio is None:
                continue
            net += sv.colonization(state_vars, env) * (ratio - target_ratio)
    return net


# ---------------------------
# Biota + Plant + Animal (per UML)
# ---------------------------
@dataclass
class Biota(StateVariable):
    biomass: float           # alias to value (kept separately for clarity)
    max_growth: float        # per day (Stage-1 placeholder)
    mortality_rate: float    # per day

    def __post_init__(self):
        # Keep value and biomass in sync
        self.value = self.biomass

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        # Stage-1: simple net = growth - mortality (no interactions yet)
        growth = self.max_growth * self.value
        loss = self.mortality_rate * self.value
        return growth - loss

@dataclass
class Plant(Biota):
    nutrient_uptake_rate: float  # placeholder, used in later stages

    # The classified organism's own PlantRecord (packet D1, ScenarioIO.
    # parse_plant_params), attached after construction like ``structure``/
    # ``loadings`` for the same dataclass-field-ordering reason (the base
    # class docstring explains why this cannot be a defaulted dataclass
    # field here). None for a synthetic Plant with no scenario file behind
    # it, in which case ``rate()`` falls back to the Stage-1 placeholder.
    params: "PlantParams | None" = None
    # ZOpt (eq. 51), m: set by Simulation.run at the start of a run for
    # adaptive light; None until then (CLAUDE.md 5.47).
    z_opt: float | None = None

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        if self.params is None:
            return super().rate(t, dt, env, state_vars)

        if self.params.plant_type == "Macrophytes":
            return _algae.macrophyte_net_rate(self, t, dt, env, state_vars)
        return _algae.plant_net_rate(self, t, dt, env, state_vars)

@dataclass
class Animal(Biota):
    feeding_prefs: Dict[str, float]  # diet composition by state name
    consumption_rate: float
    assimilation_eff: float = 0.7

    # The classified organism's own AnimalRecord (packets D4/D5,
    # ScenarioIO.parse_animal_params), attached after construction --
    # same reasoning as Plant.params.
    params: "AnimalParams | None" = None

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        if self.params is None:
            return super().rate(t, dt, env, state_vars)

        return _animals.animal_net_rate(self, t, dt, env, state_vars)

# ---------------------------
# Nutrient specialisations
# ---------------------------
# Created by structural classification (aquatox.classify), so a variable the
# GUI left as "Undisplayed" still gets the right type. Extra parameters carry
# defaults so the dataclass field order stays valid.
@dataclass
class Ammonia(Nutrient):
    """Total ammonia as N. ObjID 1020."""
    form: str = "NH4"

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        """TNH4Obj.Derivative without the organism terms: loading,
        detrital decomposition/colonization, nitrification, washout.
        Assimilation and release by organisms are added by the solver
        (aquatox.nutrient_cycling.biota_rates). CLAUDE.md 5.50."""

        load = _nc.nutrient_loading(self, t, env, state_vars)
        wash = _nc.washout(self, t, dt, env)
        temp = _find_driver_value(state_vars, "temperature")
        ph = _find_driver_value(state_vars, "ph")
        if temp is None or ph is None:
            return load - wash
        oxygen_sv = _find_by_kind(state_vars, _classify.KIND_OXYGEN)
        oxygen = oxygen_sv.value if oxygen_sv is not None else None
        nitrify = _nc.nitrification(self.value, oxygen, temp, ph, env.k_nitri)
        detrital = (
            _detrital_nutrient_flux(state_vars, env, "N")
            if env.remin_t_opt is not None and env.remin_t_max is not None else 0.0
        )
        return load + detrital - nitrify - wash

    def un_ionized_fraction(self, temp: float, ph: float) -> float:
        """FracNH3 (eq. 177, 179), for reporting -- no caller yet; nothing
        in main.py/regression.py's CSV schema exposes it."""
        from . import nitrogen as _nitrogen

        return _nitrogen.ammonia_ionization_fraction(temp, ph)

    def un_ionized_concentration(self, temp: float, ph: float) -> float:
        """NH3 (eq. 178), for reporting."""
        return self.un_ionized_fraction(temp, ph) * self.value

@dataclass
class Nitrate(Nutrient):
    """Nitrate as N. ObjID 1021."""
    form: str = "NO3"

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        """TNO3Obj.Derivative without assimilation: loading, nitrification
        (gain), denitrification, washout. CLAUDE.md 5.50."""

        load = _nc.nutrient_loading(self, t, env, state_vars)
        wash = _nc.washout(self, t, dt, env)
        temp = _find_driver_value(state_vars, "temperature")
        ph = _find_driver_value(state_vars, "ph")
        if temp is None or ph is None:
            return load - wash
        oxygen_sv = _find_by_kind(state_vars, _classify.KIND_OXYGEN)
        oxygen = oxygen_sv.value if oxygen_sv is not None else None
        ammonia_sv = _find_by_kind(state_vars, _classify.KIND_AMMONIA)
        nitrify = (
            _nc.nitrification(ammonia_sv.value, oxygen, temp, ph, env.k_nitri)
            if ammonia_sv is not None else 0.0
        )
        denitrify = _nc.denitrification(self.value, oxygen, temp, ph, env.k_denitri)
        return load + nitrify - denitrify - wash

@dataclass
class Phosphorus(Nutrient):
    """Total soluble phosphorus. ObjID 1019."""
    form: str = "PO4"
    frac_avail: float = 1.0      # bioavailable fraction
    use_total_p: bool = False    # input given as total P

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        """TPO4Obj.Derivative without the organism terms: loading, detrital
        decomposition/colonization, washout. Sorption to calcite (C6) is not
        done. CLAUDE.md 5.50."""

        load = _nc.nutrient_loading(self, t, env, state_vars)
        wash = _nc.washout(self, t, dt, env)
        temp = _find_driver_value(state_vars, "temperature")
        ph = _find_driver_value(state_vars, "ph")
        if temp is None or ph is None or env.remin_t_opt is None or env.remin_t_max is None:
            return load - wash
        return load + _detrital_nutrient_flux(state_vars, env, "P") - wash

@dataclass
class Oxygen(Nutrient):
    """Dissolved oxygen. ObjID 1027."""
    form: str = "O2"
    threshold: float = 3.0       # mg/L, low-oxygen effects threshold
    # TO2Obj.NoLoadOrWash: no loading, washout or washin (CLAUDE.md 5.86).
    no_load_or_wash: bool = False

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        """TO2Obj.Derivative without the organism terms: loading,
        reaeration, decomposition of labile detritus (BOD), nitrification
        and washout. Photosynthesis and respiration are added by the solver
        (aquatox.oxygen.biota_rate). CLAUDE.md 5.53."""

        load = env.boundary_loading(getattr(self, "loadings", None), t, remineralize=True)
        wash = _nc.washout(self, t, dt, env)
        if self.no_load_or_wash:
            # "If NoLoadorWash then Lo := 0; WaO := 0; WaI := 0" (TO2Obj.
            # Derivative; Washout is still called, so a linked segment's
            # WashoutStep keeps it).
            load = wash = 0.0
        temp = _find_driver_value(state_vars, "temperature")
        if temp is None:
            return load - wash
        wind = _find_driver_value(state_vars, "wind")
        reaer = _oxygen.reaeration(self.value, env, temp, wind, state_vars)
        bod = sum(
            sv.decomposition(state_vars, env) for sv in state_vars
            if isinstance(sv, Detritus) and sv.type == "labile" and sv.layer != "buried"
        ) * (env.o2_biomass or 0.0)
        nitrify = 0.0
        ph = _find_driver_value(state_vars, "ph")
        ammonia_sv = _find_by_kind(state_vars, _classify.KIND_AMMONIA)
        if ph is not None and ammonia_sv is not None:
            nitrify = (env.o2n or 0.0) * _nc.nitrification(ammonia_sv.value, self.value, temp, ph, env.k_nitri)
        return load + reaer - bod - nitrify - wash

@dataclass
class CarbonDioxide(Nutrient):
    """Inorganic carbon as CO2. ObjID 1026."""
    form: str = "CO2"
    import_equilibrium: bool = False

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        """TCO2Obj.Derivative without the organism terms: loading, labile
        detritus decomposition x 0.526, atmospheric exchange and washout.
        Respiration and assimilation are added by the solver
        (aquatox.oxygen.co2_biota_rate). CLAUDE.md 5.66."""

        load = env.boundary_loading(getattr(self, "loadings", None), t, remineralize=True)
        wash = _nc.washout(self, t, dt, env)
        decomp = sum(
            sv.decomposition(state_vars, env) for sv in state_vars
            if isinstance(sv, Detritus) and sv.type == "labile" and sv.layer != "buried"
        ) * _oxygen.CO2_BIOMASS
        temp = _find_driver_value(state_vars, "temperature")
        if temp is None:
            return load + decomp - wash
        wind = _find_driver_value(state_vars, "wind")
        return load + decomp + _oxygen.co2_atmospheric_exchange(self.value, env, temp, wind) - wash

# ---------------------------
# Toxicant
# ---------------------------
@dataclass
class Toxicant(StateVariable):
    """An organic toxicant, dissolved or held in a carrier compartment.

    A TToxics collection holds one state variable per carrier compartment per
    chemical slot. The file indexes them with two numbers, both confirmed
    against Lake Ontario PCBs (16 chemicals) and Skensved Denmark TCE (1):

    ``SVType``  the chemical slot. 0 marks the freely dissolved toxicant, and
                the carrier variables of chemical *i* (1-based) all carry
                ``SVType = i + 1``, so Lake Ontario runs 2..17 and Skensved
                has only 2. ``chemical_slot`` keeps this raw value and
                ``chemical_index`` the 1-based chemical it denotes.
    ``nState``  which compartment carries it. For the dissolved variable
                ``nState`` is instead the 0-based chemical index, matching the
                "Dissolved org. tox N: [name]" display name.

    The GUI writes a ``PName`` only for the first chemical's carriers, and an
    abbreviated one at that ("Diatoms" where the carrier state variable is
    "Diatoms1: [Cyclotella nana]"); every other slot is written "Undisplayed".
    ``carrier_name`` is therefore resolved from the carrier state variable that
    shares the ``nState``, which names all slots consistently, and is left None
    where the file carries no such variable.

    ``ppb`` is filled only where the file's own unit says parts per billion,
    i.e. the ug/kg carrier compartments (the manual writes "ppb or ug/kg",
    equation 414). The dissolved variable is ug/L and is left at 0.0 rather
    than converted.
    """
    ppb: float = 0.0
    carrier_name: str | None = None
    carrier_index: int | None = None      # the file's nState for the carrier
    chemical_slot: int | None = None      # the file's SVType
    chemical_index: int | None = None     # 1-based chemical this belongs to
    chemical_name: str | None = None
    is_dissolved: bool = False
    tox_record: "AnimalToxRecord | PlantToxRecord | None" = None  # packet E4/E5 wiring

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        from . import toxicant as _toxicant
        return _toxicant.toxicant_net_rate(self, t, dt, env, state_vars)


# ---------------------------
# Chemical (not a state variable)
# ---------------------------
@dataclass
class Chemical:
    """One ``ChemicalRecord`` from the scenario file.

    Only the identifying and physico-chemical fields the file always writes are
    kept; the chapter 8 rate constants stay in ``extra`` untouched until that
    chapter is implemented. ``active`` is the file's ``LoadChem<index>`` flag.
    """
    index: int                       # 1-based position in the file
    name: str
    cas_number: str | None = None
    mol_weight: float | None = None
    solubility: float | None = None  # mg/L
    henry: float | None = None       # atm m3/mol
    vapor_pressure: float | None = None
    log_kow: float | None = None
    active: bool | None = None
    extra: Dict[str, float] = None
    params: "ChemicalParams | None" = None

    def __post_init__(self):
        if self.extra is None:
            self.extra = {}


# ---------------------------
# ChemicalParams (not a state variable)
# ---------------------------
@dataclass
class ChemicalParams:
    """The chapter-8 rate constants from one ``ChemicalRecord`` (packet
    E4/E5 wiring) -- ionization, hydrolysis, photolysis, microbial
    degradation and detrital sorption. Confirmed real (non-placeholder)
    for both bundled chemical scenarios, e.g. Skensved's TCE: ``pka=0``,
    ``KUnCat=KAcid=KBase=0``, ``PhotolysisRate=0``, ``KMDegrdn=0``,
    ``KMDegrAnaerobic=5e-4``, ``K1Detritus=1.39`` (CLAUDE.md 5.28/5.29/5.30).

    Not parsed here (out of scope for this wiring pass, not needed by any
    equation this project currently calls): the PFA fields (``IsPFA`` is
    ``FALSE`` for every bundled chemical, manual 8.13, out of scope per
    5.29), the inorganic-sediment sorption fields (``Cohesives*``/
    ``NonCoh*``, need the multi-layer sediment model, 5.29's E2 gap), and
    ``Weibull_Shape``/``OxRateConst`` (chapter 9 ecotoxicology, packet E6).
    """
    chem_is_base: bool = False
    pka: float | None = None
    k_uncat: float | None = None       # KUnCat, 1/d
    k_acid: float | None = None        # KAcid, L/mol.d
    k_base: float | None = None        # KBase, L/mol.d
    en: float | None = None            # En, cal/mol (Arrhenius activation energy)
    photolysis_rate: float | None = None  # PhotRate, 1/d
    km_degrdn: float | None = None     # Max. Rate of Aerobic Microbial Degradation, 1/d
    km_degr_anaerobic: float | None = None  # KMDegrAnaerobic, 1/d
    calc_kp_sed: bool = False
    k_p_sed: float | None = None       # KPSed (KOC for bottom sediment), L/kg
    k1_detritus: float | None = None   # K1Detritus, L/kg.d
    weibull_shape: float | None = None     # Weibull_Shape, internal toxicity (chapter 9)
    weibull_slope_factor: float | None = None  # WeibullSlopeFactor, external toxicity


# ---------------------------
# AnimalToxRecord / PlantToxRecord (not state variables)
# ---------------------------
@dataclass
class AnimalToxRecord:
    """One ``TAnimalToxRecord`` -- one animal species' per-chemical
    bioaccumulation/toxicity parameters (packet E4/E5 wiring, extended
    for E6's ecotoxicology, CLAUDE.md 5.31). Confirmed real across both
    bundled chemical scenarios: ``Entered_K1`` and ``Entered_BCF`` are
    always 0 (the default kinetic uptake path is what every bundled
    study used, not the alternative BCF-entry model, manual 8.8), while
    ``Entered_K2``/``Lipid_frac``/``Mean_wet_wt``/``LC50``/``EC50_growth``/
    ``EC50_repro`` are always real and nonzero (CLAUDE.md 5.29/5.31) --
    e.g. Skensved's real Daphnia record: ``LC50=18000`` ug/L,
    ``EC50_growth=1800``, ``EC50_repro=900`` (10%/5% of LC50 respectively,
    per the file's own comment).
    """
    animal_name: str
    chemical_index: int             # 1-based, which ChemicalRecord this belongs to
    entered_k2: float | None = None    # elimination rate constant (1/d), 0 if not entered
    entered_k1: float | None = None    # uptake rate constant (L/kg dry.d), 0 if not entered
    entered_bcf: float | None = None   # bioconcentration factor (L/kg dry), 0 if not entered
    bio_rate_const: float | None = None  # biotransformation rate constant (1/d)
    mean_wet_wt: float | None = None   # g
    lipid_frac: float | None = None    # g lipid/g organism wet
    lc50: float | None = None          # ug/L, external concentration causing 50% mortality
    lc50_exp_time: float | None = None  # h
    ec50_growth: float | None = None   # ug/L
    growth_exp_time: float | None = None  # h
    ec50_repro: float | None = None    # ug/L
    repro_exp_time: float | None = None  # h
    drift_thresh: float | None = None  # ug/L, eq. 429
    lc50_slope: float | None = None    # eq. 431-432's "slope factor"


@dataclass
class PlantToxRecord:
    """One ``TPlantToxRecord`` -- one plant species' per-chemical
    bioaccumulation/toxicity parameters, the plant counterpart of
    ``AnimalToxRecord``."""
    plant_name: str
    chemical_index: int
    k2: float | None = None
    k1: float | None = None
    entered_bcf: float | None = None
    bio_rate_const: float | None = None
    lipid_frac: float | None = None
    lc50: float | None = None          # ug/L
    lc50_exp_time: float | None = None  # h
    ec50_photo: float | None = None    # ug/L, eq. 420
    ec50_dislodge: float | None = None  # ug/L, eq. 428
    lc50_slope: float | None = None

# ---------------------------
# PlantParams (not a state variable)
# ---------------------------
@dataclass
class PlantParams:
    """One ``PlantRecord`` from the scenario file -- the per-organism
    parameters manual 4.1's growth-limitation equations need (packet D1).

    Unlike ``ReminRecord``'s ``Q10_NotUsed``/``TRef_NotUsed`` (which blocked
    eq. 58-63 for nitrification, ``aquatox/nitrogen.py``), every field here
    is a real, used value in all six bundled scenarios -- see CLAUDE.md 5.20.
    The internal-nutrients fields are parsed too, since they cost nothing to
    keep, but nothing computes with them: every bundled scenario has
    ``Internal_Nutrients: FALSE``.

    ``name`` is the join key back to the classified ``Plant`` state
    variable, but that state variable's own ``name`` wraps it as
    ``"<Guild>: [<name>]"`` (e.g. ``"Diatoms1: [Cyclotella nana]"``), not a
    bare match -- a caller pairs them by checking ``f"[{params.name}]" in
    sv.name``, not equality.
    """
    name: str
    plant_type: str                       # "Phytoplankton" | "Periphyton" | "Macrophytes"
    taxonomic_type: str | None = None
    macrophyte_type: str | None = None
    surface_floating: bool = False
    light_sat: float | None = None        # EnteredLightSat, Ly/d
    use_adaptive_light: bool = False
    min_light_sat: float | None = None
    max_light_sat: float | None = None
    kp: float | None = None               # KPO4, gP/m3
    kn: float | None = None               # KN, gN/m3
    kco2: float | None = None             # KCarbon, gC/m3
    q10: float | None = None
    t_opt: float | None = None
    t_max: float | None = None
    t_ref: float | None = None
    p_max: float | None = None            # 1/d
    ecoeff_phyto: float | None = None     # 1/(m.g/m3) or 1/(m.g/m2) for periphyton
    red_still_water: float | None = None
    n_half_sat_internal: float | None = None
    p_half_sat_internal: float | None = None
    max_n_uptake: float | None = None
    max_p_uptake: float | None = None
    min_n_ratio: float | None = None
    min_p_ratio: float | None = None
    # Losses, packet D2 (manual 4.1 continued, aquatox/algae_losses.py).
    resp20: float | None = None           # Resp20, dark respiration at 20C (g/g.d)
    kresp: float | None = None            # KResp, photorespiration coefficient (unitless)
    kmort: float | None = None            # intrinsic mortality rate (g/g.d)
    emort: float | None = None            # max fraction killed/d under total stress
    ksed: float | None = None             # intrinsic settling rate (m/d)
    esed: float | None = None             # exponential settling-stress coefficient
    frac_sloughed: float | None = None    # fraction of periphyton lost per sloughing event (0-1, from PctSloughed/100)
    f_crit: float | None = None           # critical dislodging force for periphyton (kg.m/s2)
    # Habitat preference (%) for the velocity a periphyton feels.
    pref_riffle: float | None = None
    pref_pool: float | None = None
    # The toxicant chain (CLAUDE.md 5.81): WetToDry, and the name of the
    # TPlantToxRecord this plant uses (TPlant.ChangeData matches it).
    wet2dry: float | None = None
    toxicity_record: str | None = None
    # Macrophytes, packet D3 (manual 4.2, aquatox/macrophytes.py).
    k_cap: float | None = None            # KCap, carrying capacity (g/m2), free-floating washout eq. (87)
    macro_vel_max: float | None = None    # Macro_VelMax, velocity at which breakage is total (cm/s), eq. (89)
    # Calibration-target emission, packet G5 (manual 5.4, Table 13; 4.2 eq.
    # 79). n2org/p2org are this organism's own N:organic-matter /
    # P:organic-matter fraction (N2OrgInit/P2OrgInit) -- real, per-species
    # values, not Table 13's generic defaults (which the file does not
    # always match, CLAUDE.md 5.37). plant_to_chla is eq. (79)'s CToChla,
    # also real and per-species (Plant_to_Chla) rather than the function's
    # own 28/45 fallback defaults.
    n2org: float | None = None
    p2org: float | None = None
    plant_to_chla: float | None = None


# ---------------------------
# AnimalParams (not a state variable)
# ---------------------------
@dataclass
class AnimalParams:
    """One ``AnimalRecord`` from the scenario file -- manual 4.3's
    consumption/respiration/mortality equations (packets D4/D5).

    Every field here is a real, populated value in the six bundled
    scenarios, including the branches (``use_allom_c``/``use_allom_r``/
    ``use_set1``) that pick which sub-formula applies -- both sides of each
    are genuinely exercised across the six files (checked, not assumed;
    CLAUDE.md 5.24). ``name`` pairs with its ``Animal`` state variable's
    name the same bracketed way ``PlantParams.name`` does.

    Suspended-sediment and salinity effects are parsed nowhere here:
    checked directly, every bundled scenario has ``UseSSC: FALSE`` and
    models no salinity, so eq. (116)-(125)'s and the ``Sal*`` fields'
    formulas would have nothing to verify against (CLAUDE.md 5.24).
    """
    name: str
    animal_type: str | None = None        # "Plankton Invert" | "Benthic Invert." | "Benthic Insect" | "Fish" | ...
    guild_taxa: str | None = None
    sorting: float | None = None          # Sorting, fraction of inorganic sediment sorted out before ingestion (FoodDilution)
    f_half_sat: float | None = None       # FHalfSat, g/m3, eq. (94)
    c_max: float | None = None            # CMax, g/g.d (direct) or eq. (93)'s CA*MeanWeight^CB pre-computed by the file
    b_min: float | None = None            # BMin, g/m3, eq. (95)
    q10: float | None = None
    t_opt: float | None = None
    t_max: float | None = None
    t_ref: float | None = None
    endog_resp: float | None = None       # BasalResp, g/g.d, eq. (102)
    k_resp: float | None = None           # SpecDynAction proportionality, eq. (111)
    k_excr: float | None = None           # KExcr, eq. (112)
    pct_gamete: float | None = None
    g_mort: float | None = None
    k_mort: float | None = None
    k_cap: float | None = None            # carrying capacity (g/m2), eq. (109b)/(110)/(128)
    mean_weight: float | None = None      # g
    life_span: float | None = None        # d
    ave_drift: float | None = None        # AvgDrift, eq. (132)
    auto_spawn: bool = False
    unlimited_spawning: bool = False
    spawn_limit: int = 0
    use_allom_c: bool = False
    ca: float | None = None               # eq. (93)
    cb: float | None = None
    use_allom_r: bool = False
    ra: float | None = None               # eq. (104)
    rb: float | None = None
    use_set1: bool = False                # eq. (106)-(107) if True, else eq. (108)-(109)
    rq: float | None = None
    rto: float | None = None
    rtm: float | None = None
    rtl: float | None = None
    rk1: float | None = None
    rk4: float | None = None
    act: float | None = None
    bact: float | None = None
    frac_in_water_col: float | None = None
    pref_riffle: float | None = None
    pref_pool: float | None = None
    vel_max: float | None = None
    fishing_frac: float | None = None
    p2org: float | None = None
    n2org: float | None = None
    wet2dry: float | None = None
    toxicity_record: str | None = None    # the TAnimalToxRecord it uses (CLAUDE.md 5.81)
    fish_frac_lipid: float | None = None  # FishFracLipid, g lipid/g wet (BCF, chapter 9)
    ammonia_lc50: float | None = None     # Ammonia_LC50, mg/L total ammonia at pH 8 (5.84)
    can_seek_refuge: bool = False
    visual_feeder: bool = False
    burrow_index: float | None = None
    # O2_EC50growth, mg/L: fish and nekton leave a hypolimnion at or below
    # it (TStateVariable.StratMigration; CLAUDE.md 5.72).
    o2_ec50_growth: float | None = None
    # O2_EC50repro and O2_LethalConc / O2_LethalPct (aquatox.low_oxygen).
    o2_ec50_repro: float | None = None
    o2_lethal_conc: float | None = None
    o2_lethal_pct: float | None = None


# ---------------------------
# Non-integrated compartments
# ---------------------------
@dataclass
class EnvironmentalDriver(StateVariable):
    """A forcing imposed from its series rather than integrated.

    Temperature, wind, light and pH appear in the scenario as state variables
    but are driven, not solved; keeping them a distinct class means the run
    loop no longer has to match them by name.
    """
    driver: str | None = None

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        return 0.0

@dataclass
class InorganicSolids(StateVariable):
    """Suspended inorganic solids (TSS / sand-silt-clay). Chapter 6."""

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        return 0.0

@dataclass
class SedimentBed(StateVariable):
    """A sediment bed compartment. Chapters 6.2 and 7."""

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        return 0.0


@dataclass
class WaterVolume(StateVariable):
    """The site's water volume. Manual eq. (3) and section 3.1, Table 3.

    "Dynamic" is Inflow(t) - Discharge(t) - Evap, a plain function of time
    with no feedback from the state itself, since both flows come from the
    file rather than from the volume.

    "Known values" is a relaxation toward a target series K(t): Table 3
    writes it as a discrete backward-difference snap to K at each reporting
    step, but that is not what real Windows AQUATOX output does. Reference
    data (Lake Jesup) shows volume closing the gap to K(t) gradually within
    a single reporting interval -- the day-1 gap-closing fraction is
    ~0.3674, matching exp(-1) = 0.36788 to three significant figures -- so
    the real behaviour is the continuous relaxation ODE
    dV/dt = -(V - K(t)) / tau with tau equal to the reporting step (the same
    "dt" passed into every ``rate()`` call, not an arbitrary integrator
    sub-step). See CLAUDE.md 5.11 and 5.19.

    "Constant" has Discharge := Inflow - Evap by construction (Table 3), so
    its rate is identically zero and folding it into the solver changes
    nothing.

    All three methods are therefore genuine continuous rate laws and are
    safe to hand to the adaptive solver; ``Simulation.run`` just reads
    ``volume_sv.value`` back afterwards.
    """

    def rate(self, t: Date, dt: float, env: Environment, state_vars: List["StateVariable"]) -> float:
        """TVolume.Derivative: Inflow - Discharge - Evap with the flows of
        ``Environment.water_flows`` for the file's ``Calc_Method``
        (CLAUDE.md 5.59); a change below Small (1e-6) is zero."""
        inflow, discharge = env.water_flows(t, dt)
        change = inflow - discharge - env.evaporation(t)
        return 0.0 if abs(change) < 1e-6 else change


# Bound once, not per call (packet P1.2, item 3); at the end of the module so
# that circular imports resolve whichever module is loaded first.
from . import algae as _algae  # noqa: E402
from . import animals as _animals  # noqa: E402
from . import detrital_formation as _df  # noqa: E402
from . import nutrient_cycling as _nc  # noqa: E402
from . import oxygen as _oxygen  # noqa: E402
from . import corrected as _corrected  # noqa: E402
from . import modes as _modes  # noqa: E402
