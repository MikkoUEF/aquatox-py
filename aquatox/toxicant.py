# aquatox/toxicant.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: Chemical.inc, toxprocs.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""The organic toxicant chain in Windows' own units and structure
(AQUATOX 3.2 toxprocs.inc; CLAUDE.md 5.81).

A toxicant held in a carrier is **ug/L of water** (TToxics.State), as in
Windows; its concentration in the carrier is derived,

    ppb = State / Carrier x 1e6          (TStates.GetPPB, dry weight)

and written out as wet weight for organisms (/ WetToDry, KineticPPB). The
earlier port held carriers in ppb and needed a quotient rule and a "freeze"
below a crash rate (5.30); in ug/L the toxicant simply moves with its
carrier's own fluxes, each one times the carrier's ppb.

Every toxicant derivative of a segment is computed here in one pass, after
all other state variables' ``rate()`` of the same stage (the solver's
``segment_rates``): organisms record their loss terms in
``env.organism_losses`` and the food web its per-pair ingestion in
``FoodWeb.last_ingestion``, and this module reads them back.

What is here, term by term with the Windows function it follows:

- **Animals** (TToxics.AnimalDeriv): GillUptake, dietary uptake
  (TAlgae_ZooTox.SumDietUptake), Depuration, and the carrier's Drift/
  washout, Predation, Mortality, GameteLoss, Fishing and EmergeInsect each
  times its ppb.
- **Plants** (TAlgae_ZooTox.Derivative): PlantUptake, Depuration, Washout,
  Predation, Mortality, Excretion (PhotoResp), Sedimentation and SinkToHypo.
- **Detritus** (TParticleTox.Derivative): sorption and desorption
  (CalculateKOM by compartment), what organisms hand over (MortToDetr,
  GameteToDetr, SumExcrete, SumDef, SumPlantSed), colonization,
  decomposition, sedimentation, resuspension, washout and ingestion; with
  the sediment model the sedimented detritus exchanges with the pore water
  and the dissolved detritus with DOM in pore water.
- **Pore water and its DOM** (TPoreWaterTox, TDOMPoreWaterTox) of the
  active layer, and animals' gill uptake and depuration there.
- **Dissolved toxicant** (TToxics.Derivative): 0 under the setup's
  KeepDissToxConst; otherwise hydrolysis, photolysis, microbial degradation,
  volatilization, washout and every exchange above.
- Across the thermocline (``aquatox.hypolimnion``): ToxDiff, SinkFromEp.

Loadings: the dissolved toxicant's and organisms' (CalculateLoad). Not
yet here: the detrital input's ToxLoad, the classic model's
buried-detritus toxicant terms, inorganic sediments' sorption. Chapter 9's
effects are in ``aquatox.ecotoxicology`` (CLAUDE.md 5.82).
"""
from __future__ import annotations

from typing import Dict, List, TYPE_CHECKING

from . import classify as _classify
from . import ice as _ice
from . import toxicant_fate as _fate
from . import reaeration as _reaer

if TYPE_CHECKING:
    from .core import Environment
    from .state import StateVariable, Toxicant, Chemical

TINY = 5.0e-19
TOBS_KELVIN = 298.15   # hydrolysis reference temperature (see _dissolved_terms)
WEFF_O2 = 0.62         # TAnimal.GillUptake, McKim et al. 1985
K2_CAP = 96.0          # "If K2>96 then ... * (96/K2)", scaling factor 10-02-03


def _find_carrier_sv(carrier_index: int | None, state_vars: List["StateVariable"]):
    if carrier_index is None:
        return None
    for sv in state_vars:
        structure = getattr(sv, "structure", None)
        if structure is not None and getattr(structure, "n_state", None) == carrier_index:
            return sv
    return None


def _chemical(toxicant: "Toxicant", env: "Environment") -> "Chemical | None":
    for chem in getattr(env, "chemicals", None) or []:
        if chem.index == toxicant.chemical_index:
            return chem
    return None


def _layer(sv) -> int:
    structure = getattr(sv, "structure", None)
    return (getattr(structure, "layer", None) or 0) if structure is not None else 0


def ppb(toxicant_value: float, carrier_value: float) -> float:
    """TStates.GetPPB for a toxicant in a water-column carrier, ug/kg dry."""
    if carrier_value < TINY or toxicant_value < TINY:
        return 0.0
    return toxicant_value / carrier_value * 1e6


def wet_to_dry(carrier) -> float:
    """TToxics.WetToDry: the organism's Wet2Dry, 1 for everything else."""
    from .state import Animal, Plant

    if isinstance(carrier, (Animal, Plant)):
        value = getattr(getattr(carrier, "params", None), "wet2dry", None)
        return value if value else 1.0
    return 1.0


def output_ppb(toxicant: "Toxicant", carrier) -> float:
    """The ``(ppb)`` output column (KineticPPB): dry weight for detritus,
    wet weight (dry / WetToDry) for organisms."""
    return ppb(toxicant.value or 0.0, carrier.value or 0.0) / wet_to_dry(carrier)


def output_columns(state_vars: List["StateVariable"]) -> Dict[str, float]:
    """``<toxicant>(ppb)`` for every toxicant in a water-column carrier
    (Windows' output of TToxics.PPB)."""
    from .state import Toxicant

    out = {}
    by_name = None
    for sv in state_vars:
        if not isinstance(sv, Toxicant) or sv.is_dissolved or _layer(sv) != 0:
            continue
        if by_name is None:
            by_name = {other.name: other for other in state_vars}
        carrier = by_name.get(sv.carrier_name or "")
        if carrier is not None and _layer(carrier) == 0:
            out[sv.name + "(ppb)"] = output_ppb(sv, carrier)
    return out


def convert_initial_conditions(state_vars: List["StateVariable"]) -> None:
    """Convert_Initial_Condition_Units for a toxicant in a water-column
    carrier: the file's ppb (wet weight for organisms) becomes ug/L,

        State = InitialCond x Wet2Dry / 1e6 x Carrier,

    with Wet2Dry 1 for detritus. Run after the carriers' own g/m2 -> g/m3
    conversion. Sediment-layer toxicants keep their file value (the bed's
    toxicant is not modelled yet)."""
    from .state import Toxicant

    by_name = {sv.name: sv for sv in state_vars}
    for sv in state_vars:
        if not isinstance(sv, Toxicant) or sv.is_dissolved or _layer(sv) != 0:
            continue
        carrier = by_name.get(sv.carrier_name or "")
        if carrier is None or _layer(carrier) != 0:
            continue
        sv.value = (sv.value or 0.0) * wet_to_dry(carrier) / 1e6 * (carrier.value or 0.0)


def _chemical_state(chem: "Chemical", ph: float) -> dict:
    params = chem.params
    kow = 10.0 ** chem.log_kow if chem.log_kow is not None else 0.0
    pka = params.pka or 0.0
    is_base = bool(params.chem_is_base)
    nondissoc = _fate.nondissociated_fraction(ph, pka, is_base)
    # TToxics.NonDissoc: pH 0.5 lower at an animal's gill surface.
    if pka == 0:
        nondissoc_gill = 1.0
    elif is_base:
        nondissoc_gill = nondissoc
    else:
        nondissoc_gill = 1.0 / (1.0 + 10.0 ** (ph - 0.5 - pka))
    return {"kow": kow, "log_kow": chem.log_kow or 0.0, "nondissoc": nondissoc,
            "nondissoc_gill": nondissoc_gill}


def weff_tox(log_kow: float, nondissoc: float) -> float:
    """TChemical.WEffTox (Chemical.inc :141-156)."""
    if log_kow < 1.5:
        return 0.1
    if log_kow < 3.0:
        return 0.1 + nondissoc * (0.3 * log_kow - 0.45)
    if log_kow <= 6.0:
        return 0.1 + nondissoc * 0.45
    if log_kow < 8.0:
        return 0.1 + nondissoc * (0.45 - 0.23 * (log_kow - 6.0))
    return 0.1


def gut_eff_org_tox(animal) -> float:
    """TOrganism.GutEffOrgTox for a non-PFA chemical: 0.35 for invertebrates
    (Landrum et al. 1990), 0.92 for large game fish, 0.62 for other fish."""
    params = getattr(animal, "params", None)
    animal_type = (getattr(params, "animal_type", None) or "").strip().lower()
    if animal_type != "fish":
        return 0.35
    if animal.name.startswith("LgGameFish"):
        return 0.92
    return 0.62


def water_loading(toxicant: "Toxicant", env: "Environment", t) -> float:
    """TToxics.CalculateLoad for the dissolved toxicant, ug/L/d: the
    inflow's concentration (ug/L) x Inflow / SegVol, plus point-source,
    nonpoint-source (g/d) and direct-precipitation (g/m2/d x SurfArea)
    loads x 1e3 / SegVol, the latter three into the epilimnion only while
    stratified."""
    record = getattr(toxicant, "loadings", None)
    volume = env.seg_volume()
    if record is None or volume <= 0:
        return 0.0
    total = 0.0
    if not record.no_user_load:
        total += env._loading_slot_value(record.inflow, t) * env.seg_inflow(t)
    if env.receives_direct_loads():
        total += 1e3 * (env._loading_slot_value(record.point_source, t)
                        + env._loading_slot_value(record.nonpoint_source, t)
                        + env._loading_slot_value(record.direct_precip, t) * (env.area or 0.0))
    return total / volume


def carrier_loading(toxicant: "Toxicant", carrier, env: "Environment", t, carrier_ppb: float) -> float:
    """TToxics.CalculateLoad for a toxicant in an organism, ug/L/d: its
    own inflow loading (ug/kg wet) x the carrier's inflow loading (mg/L x
    Inflow / SegVol) / 1e6 x WetToDry; an animal's negative point-source
    or precipitation load (fishing, withdrawal) takes its toxicant with it
    at the carrier's ppb. (The detrital input's ToxLoad is not parsed; no
    bundled study sets one.)"""
    record = getattr(toxicant, "loadings", None)
    carrier_record = getattr(carrier, "loadings", None)
    volume = env.seg_volume()
    if record is None or carrier_record is None or volume <= 0:
        return 0.0
    load = 0.0
    if not record.no_user_load and not carrier_record.no_user_load:
        carrier_load = env._loading_slot_value(carrier_record.inflow, t) * env.seg_inflow(t) / volume
        load = env._loading_slot_value(record.inflow, t) * carrier_load / 1e6 * wet_to_dry(carrier)
    from .state import Animal
    if isinstance(carrier, Animal):
        for slot, per_area in ((carrier_record.point_source, False), (carrier_record.direct_precip, True)):
            removed = env._loading_slot_value(slot, t) / volume
            if per_area:
                removed *= env.area or 0.0
            if removed < 0:
                load += removed * carrier_ppb * 1e-6
    return load


def _gut_eff_red(animal, env) -> float:
    """GutEffRed = 1 - AggregateRedGrowth (TAnimal.IngestSpecies)."""
    from .foodweb import toxic_red_growth
    return 1.0 - toxic_red_growth(animal, env)


def _capped_k2(k2: float) -> float:
    return min(k2, K2_CAP)


def animal_k_uptake(animal, losses: dict, chem_state: dict, oxygen: float, k2: float,
                    o2_biomass: float) -> float:
    """TAnimal.GillUptake's KUptake (Default_Meth), 1/d:

        KUptake = WEffTox x Respiration x O2Biomass / (O2 x WEffO2),

    scaled by 96/K2 above K2 = 96. GillUptake is KUptake times the
    toxicant in the water column (x FracInWaterCol while the sediment model
    runs) plus, from the active layer's pore water, times its toxicant x
    (1 - FracInWaterCol) x pore-water volume / water volume."""
    if oxygen <= 0.0:
        return 0.0
    respiration = losses.get("total_respiration", 0.0) if animal.value >= TINY else 0.0
    k_uptake = weff_tox(chem_state["log_kow"], chem_state["nondissoc_gill"]) * respiration \
        * o2_biomass / (oxygen * WEFF_O2)
    if k2 > K2_CAP:
        k_uptake *= K2_CAP / k2
    return k_uptake


def plant_uptake(plant, chem_state: dict, water: float, k2: float, plant_ppb: float) -> float:
    """TAlgae_ZooTox.PlantUptake (Default_Meth), ug/L/d. Algae:
    K1 = 1 / (1.8e-6 + 1 / (KOW x max(NonDissoc, 0.2))) with the uptake
    limited by the plant's BCF; macrophytes: K1 = 1 / (0.002 + 500 /
    (KOW x DissocFactor)), unlimited. K1 is scaled by 96/K2 above 96."""
    if water <= TINY:
        return 0.0
    kow, nondissoc = chem_state["kow"], chem_state["nondissoc"]
    dissoc_factor = max(nondissoc, 0.2)
    params = getattr(plant, "params", None)
    is_macrophyte = getattr(params, "plant_type", None) == "Macrophytes"
    if is_macrophyte:
        k1 = 1.0 / (0.0020 + 500.0 / (kow * dissoc_factor))
        limit = 1.0
    else:
        k1 = 1.0 / (1.8e-6 + 1.0 / (kow * dissoc_factor))
        # TOrganism.BCF, plant code (modified from Swackhamer & Skoglund 1993).
        bcf = nondissoc * 2.57 * kow ** 0.93 + (1.0 - nondissoc) * 0.257 * kow ** 0.93
        limit = max(0.0, (bcf * water - plant_ppb) / (bcf * water)) if bcf > 0 else 0.0
    if k2 > K2_CAP:
        k1 *= K2_CAP / k2
    return k1 * limit * water * plant.value * 1e-6


def _k2(toxicant: "Toxicant") -> float:
    record = toxicant.tox_record
    if record is None:
        return 0.0
    value = getattr(record, "entered_k2", None)
    if value is None:
        value = getattr(record, "k2", None)
    return value or 0.0


def _water_conc(chem_index: int, state_vars) -> "Toxicant | None":
    from .state import Toxicant

    for sv in state_vars:
        if isinstance(sv, Toxicant) and sv.is_dissolved and sv.chemical_index == chem_index:
            return sv
    return None


def _kom_by(detr_type: str, phase: str, chem: "Chemical", chem_state: dict) -> float:
    """TToxics.CalculateKOM, L/kg OM, for a toxicant in detritus (``phase``
    "dissolved", "particulate" or "sediment") or in DOM of pore water (as
    dissolved detritus of its type). CalcKOMRefrDOM is taken as TRUE (every
    bundled chemical)."""
    params = chem.params
    kow, nondiss = chem_state["kow"], chem_state["nondissoc"]
    ion = 0.01 if params.chem_is_base else 0.1
    if phase == "sediment" and detr_type == "refractory" and not params.calc_kp_sed:
        return (params.k_p_sed or 0.0) * 0.526
    if phase == "dissolved" and detr_type == "refractory":
        base = 2.88 * kow ** 0.67
        return (nondiss * base + (1 - nondiss) * ion * base) * 0.526
    if phase == "dissolved":
        base = 0.88 * kow
        return (nondiss * base + (1 - nondiss) * ion * base) * 0.526
    if detr_type == "labile":
        base = 23.44 * kow ** 0.61
        return (nondiss * base + (1 - nondiss) * ion * base) * 0.526
    base = 1.38 * kow ** 0.82
    return nondiss * base + (1 - nondiss) * ion * base


def sorption(k1: float, kp: float, tox_state: float, own_ppb: float, carrier_conc: float) -> float:
    """TToxics.Sorption: K1 x ToxState x UptakeLimit x Carrier x 1e-6, the
    uptake limited by (Kp x ToxState - ppb) / (Kp x ToxState)."""
    if k1 == 0 or kp == 0 or tox_state <= TINY:
        return 0.0
    limit = max(0.0, (kp * tox_state - own_ppb) / (kp * tox_state))
    return k1 * tox_state * limit * carrier_conc * 1e-6


def desorption(k1: float, kp: float, state: float) -> float:
    """TToxics.Desorption: K1Detritus / KOM x State."""
    if kp == 0 or state <= 0:
        return 0.0
    return k1 / kp * state


class _Sed:
    """The active layer's pore water for this stage (TPoreWater), with the
    volumes the toxicant terms convert between (m3 and L)."""

    def __init__(self, model, state_vars, env, t, dt):
        from . import sediment_layers as _sl

        self.model = model
        self.st = _sl._States(state_vars)
        self.area = _sl.sed_layer_area(env)
        self.pw = self.st.pore_water
        self.pw_m2 = self.pw.value if self.pw is not None else 0.0      # m3/m2
        self.pw_m3 = max(self.pw_m2 * self.area, 0.0)
        self.wc_m3 = env.current_volume()
        self.from_above, self.to_above = _sl.pore_water_flows(model, self.st, env, t, dt, state_vars)
        layer = model.layers[0]
        self.porosity = layer.frac_water
        self.depth = layer.dyn_bed_depth
        self.disp = model.disp_coeff(1, t)

    @property
    def has_water(self) -> bool:
        return self.pw is not None and self.pw_m3 >= TINY

    def pw_to_wc(self) -> float:
        """L of pore water per L of the water column."""
        return self.pw_m3 / self.wc_m3 if self.wc_m3 else 0.0

    def upper_diffusion(self, upper_conc: float, this_conc: float, upper_units: bool) -> float:
        """TPoreWaterTox.UpperDiffusion for the active layer (upper porosity
        1), ug/L/d of pore water, or of the water column with ``upper_units``."""
        if self.disp < TINY or self.porosity < TINY or not self.has_water or self.depth <= 0:
            return 0.0
        diff = self.disp * self.area * self.porosity ** 2 / self.depth * (upper_conc - this_conc / self.porosity)
        norm = self.wc_m3 if upper_units else self.pw_m3
        return diff / norm if norm >= TINY else 0.0


def _detritus_fluxes(state_vars, env, t, dt) -> dict:
    """This stage's detritus biomass fluxes, mg/L/d, by compartment name:
    sedimentation (TSuspendedDetr.Sedimentation, net of DetrSinkToHypo while
    positive), sink_to_hypo, resuspension, washout, colonization and
    decomposition."""
    from . import detrital_formation as _df
    from .state import Detritus

    out = {}
    volume = env.seg_volume()
    discharge = env.seg_discharge(t, dt) if volume > 0 else 0.0
    for sv in state_vars:
        if not isinstance(sv, Detritus) or sv.layer == "buried":
            continue
        f = {"colonization": sv.colonization(state_vars, env) if sv.type == "refractory" else 0.0,
             "decomposition": sv.decomposition(state_vars, env) if sv.type == "labile" else 0.0}
        if sv.layer == "water":
            f["washout"] = discharge * sv.value / volume if volume > 0 else 0.0
            sedimented = _df.sedimentation(sv, t, dt, env, state_vars)
            to_hypo = _df.sink_to_hypo(sedimented, env)
            f["sedimentation"] = sedimented - to_hypo
            f["sink_to_hypo"] = to_hypo
            f["resuspension"] = _df.resuspension(sv, t, env, state_vars)
        out[sv.name] = f
    return out


def coupled_rates(state_vars: List["StateVariable"], env: "Environment", t, dt: float,
                  diagnostics: dict | None = None) -> Dict[str, float]:
    """Every toxicant derivative of this segment, ug/L/d (ug/L of pore
    water for the pore water's toxicants), keyed by state name.
    ``env.organism_losses`` and ``env.food_web.last_ingestion`` must hold
    this stage's values (the solver calls this after all rates).
    ``diagnostics``, if a dict, gets each toxicant's terms under Windows'
    rate-column names."""
    Animal = _state.Animal
    Detritus = _state.Detritus
    Plant = _state.Plant
    Toxicant = _state.Toxicant
    _find_driver_value = _state._find_driver_value

    toxicants = [sv for sv in state_vars if isinstance(sv, Toxicant)]
    if not toxicants:
        return {}
    chemicals = {chem.index: chem for chem in getattr(env, "chemicals", None) or [] if chem.params is not None}
    if not chemicals:
        return {}
    temperature = _find_driver_value(state_vars, "temperature")
    ph = _find_driver_value(state_vars, "ph")
    if temperature is None or ph is None:
        return {}

    by_name = {sv.name: sv for sv in state_vars}
    losses = getattr(env, "organism_losses", None) or {}
    food_web = getattr(env, "food_web", None)
    ingestion = getattr(food_web, "last_ingestion", None) or {}
    predation: Dict[str, float] = {}
    for (_, prey), amount in ingestion.items():
        predation[prey] = predation.get(prey, 0.0) + amount
    oxygen_sv = next((sv for sv in state_vars
                      if getattr(getattr(sv, "structure", None), "kind", None) == _classify.KIND_OXYGEN), None)
    oxygen = oxygen_sv.value if oxygen_sv is not None else 0.0
    o2_biomass = env.o2_biomass or 0.0
    model = getattr(env, "sed_layers", None)
    sed = _Sed(model, state_vars, env, t, dt) if model is not None else None
    keep_constant = bool(getattr(getattr(env, "setup", None), "flags", {}).get("KeepDissToxConst", False))
    detr = _detritus_fluxes(state_vars, env, t, dt)
    detritus = {(sv.type, sv.phase if sv.layer == "water" else sv.layer): sv
                for sv in state_vars if isinstance(sv, Detritus) and sv.layer != "buried"}

    # Every toxicant by (chemical, carrier name), and this stage's ppb of
    # each one held in a carrier.
    tox_of: Dict[tuple, "Toxicant"] = {}
    carrier_ppb: Dict[tuple, float] = {}
    water_sv: Dict[int, "Toxicant"] = {}
    for tox in toxicants:
        if tox.chemical_index not in chemicals:
            continue
        if tox.is_dissolved:
            water_sv[tox.chemical_index] = tox
            continue
        carrier = by_name.get(tox.carrier_name or "")
        if carrier is None:
            continue
        tox_of[(tox.chemical_index, carrier.name)] = tox
        carrier_ppb[(tox.chemical_index, carrier.name)] = ppb(tox.value or 0.0, carrier.value or 0.0)

    rates: Dict[str, float] = {}
    chem_states = {index: _chemical_state(chem, ph) for index, chem in chemicals.items()}

    for index, chem in chemicals.items():
        cs = chem_states[index]
        k1_detr = chem.params.k1_detritus or 0.0
        water_tox = water_sv.get(index)
        water = (water_tox.value or 0.0) if water_tox is not None else 0.0
        ppb_of = lambda name: carrier_ppb.get((index, name), 0.0)
        to_water = 0.0      # ug/L/d gained by the dissolved toxicant
        to_pore = 0.0       # ug/L pore water/d gained by the pore water's
        pore_tox = tox_of.get((index, sed.pw.name)) if sed is not None and sed.pw is not None else None
        pw_tox = (pore_tox.value or 0.0) if pore_tox is not None else 0.0
        diag = diagnostics if diagnostics is not None else None

        def put(tox, value, terms=None):
            rates[tox.name] = rates.get(tox.name, 0.0) + value
            if diag is not None and terms is not None:
                diag[tox.name] = terms

        # Organisms (TToxics.AnimalDeriv, TAlgae_ZooTox.Derivative).
        for (chem_index, carrier_name), tox in tox_of.items():
            if chem_index != index:
                continue
            carrier = by_name[carrier_name]
            if _layer(carrier) != 0 or not isinstance(carrier, (Animal, Plant)):
                continue
            pp = ppb_of(carrier_name) * 1e-6
            own = losses.get(carrier_name, {})
            pred = predation.get(carrier_name, 0.0)
            if isinstance(carrier, Animal):
                k2 = _k2(tox)
                frac = 1.0
                if sed is not None:
                    value = getattr(carrier.params, "frac_in_water_col", None)
                    frac = value if value is not None else 1.0
                k_up = animal_k_uptake(carrier, own, cs, oxygen, k2, o2_biomass)
                gill_water = k_up * water * frac if water > TINY else 0.0
                gill_pore = 0.0
                if sed is not None and sed.has_water:
                    gill_pore = k_up * pw_tox * (1.0 - frac) * sed.pw_to_wc()
                diet = 0.0
                gut = gut_eff_org_tox(carrier) * _gut_eff_red(carrier, env)
                for (predator, prey), amount in ingestion.items():
                    if predator == carrier_name and amount > 0.0:
                        diet += ppb_of(prey) * amount * 1e-6 * gut
                params = carrier.params
                t_corr = 1.0
                if params is not None and None not in (params.q10, params.t_ref, params.t_opt, params.t_max):
                    temp_correction = _photosynthesis.temp_correction
                    t_corr = temp_correction(temperature, params.t_opt, params.t_max, params.q10, params.t_ref)
                depuration = max(0.0, _capped_k2(k2) * t_corr * (tox.value or 0.0))
                out = (own.get("washout", 0.0) + pred + own.get("mortality", 0.0) + own.get("gamete", 0.0)
                       + own.get("fishing", 0.0) + own.get("emergence", 0.0))
                load = carrier_loading(tox, carrier, env, t, ppb_of(carrier_name))
                put(tox, load + gill_water + gill_pore + diet - depuration - out * pp, {
                    "Loading": load, "GillUptake": gill_water + gill_pore, "DietUptk": diet, "Depuration": depuration,
                    "Predation": pred * pp, "Mortality": own.get("mortality", 0.0) * pp,
                    "GameteLoss": own.get("gamete", 0.0) * pp, "FishingLoss": own.get("fishing", 0.0) * pp,
                    "Drift": own.get("washout", 0.0) * pp, "EmergInsct": own.get("emergence", 0.0) * pp,
                })
                # TToxics.Derivative / TPoreWaterTox.Derivative: the water the
                # gills took it from gets back the depuration of the part of
                # the animal living in it.
                in_water = frac if sed is not None and sed.has_water else 1.0
                to_water += depuration * in_water - gill_water
                if sed is not None and sed.has_water:
                    to_pore += (depuration * (1.0 - frac) - gill_pore) / sed.pw_to_wc()
            else:
                k2 = _k2(tox)
                uptake = plant_uptake(carrier, cs, water, k2, ppb_of(carrier_name))
                depuration = max(0.0, _capped_k2(k2) * (tox.value or 0.0))
                out = (own.get("washout", 0.0) + pred + own.get("mortality", 0.0) + own.get("excretion", 0.0)
                       + own.get("sink", 0.0) + own.get("sink_to_hypo", 0.0))
                load = carrier_loading(tox, carrier, env, t, ppb_of(carrier_name))
                put(tox, load + uptake - depuration - out * pp, {
                    "Loading": load, "Uptake": uptake, "Depuration": depuration, "Predation": pred * pp,
                    "Mortality": own.get("mortality", 0.0) * pp, "Excretion": own.get("excretion", 0.0) * pp,
                    "Washout": own.get("washout", 0.0) * pp, "Sediment": own.get("sink", 0.0) * pp,
                    "SinkToHyp": own.get("sink_to_hypo", 0.0) * pp,
                })
                to_water += depuration - uptake

        # What organisms hand to detritus (TParticleTox.Derivative's MTD,
        # GTD, SETTD, SumDef, SumPlantSed), ug/L/d.
        mort_to = {}
        excr_to = {}
        gamete_tox = 0.0
        defecation_tox = 0.0
        plant_sed = 0.0
        for name, own in losses.items():
            org_ppb = ppb_of(name) * 1e-6
            if not org_ppb:
                continue
            group = own["group"]
            for key, fraction in _df.MORT_TO_DETR[group].items():
                mort_to[key] = mort_to.get(key, 0.0) + own["mortality"] * fraction * org_ppb
            if group != "animal":
                for key, fraction in _df.EXCR_TO_DISS_DETR[group].items():
                    excr_to[key] = excr_to.get(key, 0.0) + own["excretion"] * fraction * org_ppb
                if group == "alga":
                    plant_sed += own.get("sink", 0.0) * org_ppb
            else:
                gamete_tox += own.get("gamete", 0.0) * org_ppb
        for (predator, prey), amount in ingestion.items():
            pred_sv = by_name.get(predator)
            if pred_sv is not None and amount > 0.0:
                gut = gut_eff_org_tox(pred_sv) * _gut_eff_red(pred_sv, env)
                defecation_tox += (1.0 - gut) * amount * ppb_of(prey) * 1e-6

        # Detritus (TParticleTox.Derivative).
        for (detr_type, where), carrier in detritus.items():
            tox = tox_of.get((index, carrier.name))
            if tox is None:
                continue
            state = tox.value or 0.0
            own_ppb = ppb_of(carrier.name)
            pp = own_ppb * 1e-6
            f = detr[carrier.name]
            kp = _kom_by(detr_type, where, chem, cs)
            ingest = predation.get(carrier.name, 0.0) * pp
            terms = {}
            if where == "sediment":
                if sed is not None:
                    so_pw = 0.0
                    if sed.has_water:
                        carrier_pw = carrier.value * sed.wc_m3 / sed.pw_m3
                        so_pw = sorption(k1_detr, kp, pw_tox, own_ppb, carrier_pw)
                    so = so_pw * sed.pw_to_wc()
                    des = desorption(k1_detr, kp, state) if sed.has_water else 0.0
                    to_pore += -so_pw + des / sed.pw_to_wc() if sed.has_water else 0.0
                else:
                    so = sorption(k1_detr, kp, water, own_ppb, carrier.value)
                    des = desorption(k1_detr, kp, state)
                    to_water += des - so
                susp = detritus.get((detr_type, "particulate"))
                sedm = 0.0
                resusp = 0.0
                if susp is not None:
                    fs = detr[susp.name]
                    settle = fs["sedimentation"]
                    sedm = settle * (ppb_of(susp.name) if settle > 0 else own_ppb) * 1e-6
                    resusp = fs["resuspension"] * pp
                if detr_type == "labile":
                    refr = detritus.get(("refractory", "sediment"))
                    colon = (detr[refr.name]["colonization"] * ppb_of(refr.name) * 1e-6) if refr is not None else 0.0
                    decomp = f["decomposition"] * pp
                    if sed is not None and not sed.has_water:
                        decomp = 0.0
                    if sed is not None and sed.has_water:
                        to_pore += decomp / sed.pw_to_wc()
                    elif sed is None:
                        to_water += decomp
                    sum_def = defecation_tox * _fw.DEF2_SED_LAB_DETR
                    sum_sed = plant_sed * _df.PLANT_SINK_TO_DETR["labile"]
                    value = so - des + colon + sum_def - (decomp + ingest) + sedm - resusp + sum_sed
                    terms = {"Decomp": decomp}
                else:
                    colon = f["colonization"] * pp
                    sum_def = defecation_tox * (1.0 - _fw.DEF2_SED_LAB_DETR)
                    sum_sed = plant_sed * _df.PLANT_SINK_TO_DETR["refractory"]
                    value = so - des + sum_def + sum_sed - (colon + ingest) + sedm - resusp
                terms.update({"Sorption": so, "Desorption": des, "ColRefr": colon, "SumDef": sum_def,
                              "SumPlantSed": sum_sed, "Ingest": ingest, "Sediment": sedm, "ReSusp": resusp})
                put(tox, value, terms)
                continue

            so = sorption(k1_detr, kp, water, own_ppb, carrier.value)
            des = desorption(k1_detr, kp, state)
            to_water += des - so
            washout = f["washout"] * pp
            mtd = mort_to.get((detr_type, where), 0.0)
            decomp = f["decomposition"] * pp
            to_water += decomp
            if where == "particulate":
                bed = detritus.get((detr_type, "sediment"))
                bed_ppb = ppb_of(bed.name) if bed is not None else 0.0
                settle = f["sedimentation"]
                sedm = settle * (own_ppb if settle >= 0 else bed_ppb) * 1e-6
                resusp = f["resuspension"] * bed_ppb * 1e-6
                sth = f["sink_to_hypo"] * pp
                if detr_type == "labile":
                    colon_in = 0.0
                    for source in (("refractory", "particulate"), ("refractory", "dissolved")):
                        src = detritus.get(source)
                        if src is not None:
                            colon_in += detr[src.name]["colonization"] * ppb_of(src.name) * 1e-6
                    value = (so - des + mtd + gamete_tox + resusp - (sedm + washout + decomp + ingest)
                             + colon_in - sth)
                    terms = {"GameteToDetr": gamete_tox, "ColRefr": colon_in, "Decomp": decomp}
                else:
                    colon = f["colonization"] * pp
                    value = so - des + mtd + resusp - (sedm + washout + colon + ingest) - sth
                    terms = {"ColRefr": colon}
                terms.update({"Sorption": so, "Desorption": des, "MortToDetr": mtd, "Washout": washout,
                              "Ingest": ingest, "Sediment": sedm, "ReSusp": resusp, "SinkToHyp": sth})
                put(tox, value, terms)
                continue

            # Dissolved detritus, with its pore-water exchange.
            settd = excr_to.get((detr_type, "dissolved"), 0.0)
            diff_sed = pw_exp = to_pw = 0.0
            if sed is not None and sed.has_water:
                n_dom = _sl.LA_DOM_PORE if detr_type == "labile" else _sl.RE_DOM_PORE
                dom = sed.st.dom.get(n_dom)
                dom_tox = tox_of.get((index, dom.name)) if dom is not None else None
                if dom is not None and dom_tox is not None:
                    carrier_diff = _sl.upper_diffusion(model, sed.st, dom, carrier.value, env, t, upper_units=True)
                    upper = carrier_diff * (own_ppb if carrier_diff > 0 else ppb_of(dom.name)) * 1e-6
                    diff_sed = -upper
                    pw_exp = ((dom_tox.value or 0.0) * sed.to_above / sed.pw_m2 * sed.pw_m3 / sed.wc_m3
                              if sed.pw_m2 and sed.wc_m3 else 0.0)
                to_pw = state * sed.from_above * sed.area / sed.wc_m3 if sed.wc_m3 else 0.0
            if detr_type == "labile":
                value = so - des + mtd + settd - (washout + decomp) + diff_sed + pw_exp - to_pw
                terms = {"Decomp": decomp}
            else:
                colon = f["colonization"] * pp
                value = so - des + mtd + settd - (washout + colon) + diff_sed + pw_exp - to_pw
                terms = {"ColRefr": colon}
            terms.update({"Sorption": so, "Desorption": des, "MortToDetr": mtd, "Washout": washout,
                          "SumExcrete": settd, "ToPore": to_pw, "PWExpulsion": pw_exp, "DiffusSed": diff_sed})
            put(tox, value, terms)

        # The active layer's pore water and its DOM (TPoreWaterTox and
        # TDOMPoreWaterTox.Derivative), ug/L of pore water/d.
        if sed is not None and pore_tox is not None:
            if not sed.has_water:
                put(pore_tox, 0.0)
            else:
                wc_per_pw = 1.0 / sed.pw_to_wc()
                gain_up = water * sed.from_above * sed.area * 1e3 / (sed.pw_m3 * 1e3)
                loss_up = pw_tox * sed.to_above / sed.pw_m2
                diff_up = sed.upper_diffusion(water, pw_tox, upper_units=False)
                dom_terms = 0.0
                for n_dom, detr_type in ((_sl.RE_DOM_PORE, "refractory"), (_sl.LA_DOM_PORE, "labile")):
                    dom = sed.st.dom.get(n_dom)
                    dom_tox = tox_of.get((index, dom.name)) if dom is not None else None
                    if dom is None or dom_tox is None:
                        continue
                    dom_ppb = ppb_of(dom.name)
                    kp = _kom_by(detr_type, "dissolved", chem, cs)
                    dom_so = sorption(k1_detr, kp, pw_tox, dom_ppb, dom.value)
                    dom_des = desorption(k1_detr, kp, dom_tox.value or 0.0)
                    dom_decomp = 0.0
                    if detr_type == "labile":
                        dom_decomp = _sl._dom_decomposition(dom, state_vars, env) * dom_ppb * 1e-6
                    water_detr = detritus.get((detr_type, "dissolved"))
                    upper_tox = tox_of.get((index, water_detr.name)) if water_detr is not None else None
                    upper_level = (upper_tox.value or 0.0) if upper_tox is not None else 0.0
                    dom_gain = upper_level * sed.from_above * sed.area / sed.pw_m3
                    dom_loss = (dom_tox.value or 0.0) * sed.to_above / sed.pw_m2
                    upper_carrier = water_detr.value if water_detr is not None else 0.0
                    carrier_diff = _sl.upper_diffusion(model, sed.st, dom, upper_carrier, env, t, upper_units=False)
                    dom_diff = carrier_diff * ((ppb_of(water_detr.name) if water_detr is not None else 0.0)
                                               if carrier_diff > 0 else dom_ppb) * 1e-6
                    put(dom_tox, dom_gain - dom_loss - dom_decomp + dom_diff + dom_so - dom_des, {
                        "GainUp": dom_gain, "LossUp": dom_loss, "Decomp": dom_decomp, "DiffUp": dom_diff,
                        "DOMSorpt": dom_so, "DOMDesorpt": dom_des,
                    })
                    dom_terms += dom_decomp - dom_so + dom_des
                put(pore_tox, gain_up - loss_up + diff_up + to_pore + dom_terms, {
                    "GainUp": gain_up, "LossUp": loss_up, "DiffUp": diff_up,
                })
                # The water column's side (TToxics.Derivative): PoreWUp,
                # PoreWDown and DiffSed.
                to_water += (loss_up - gain_up) / wc_per_pw - sed.upper_diffusion(water, pw_tox, upper_units=True)

        if water_tox is not None:
            if keep_constant:
                rates[water_tox.name] = 0.0
            else:
                rates[water_tox.name] = (water_loading(water_tox, env, t)
                                         + _dissolved_terms(water_tox, chem, cs, temperature, ph, t, dt,
                                                            env, state_vars, oxygen) + to_water)
    return rates


def volatilization_off_under_ice(env, temp) -> bool:
    """Packet W1: True when an ice dates/series source covers today and
    says ice (Windows' gate is ``Temp > Ice_Cover_Temp``, toxprocs.inc:204,
    i.e. off at ``<=``). Never True on the temperature rule, which this
    port does not apply to volatilisation (CLAUDE.md 5.117)."""
    return getattr(env, "ice_today", None) is not None and _ice.is_ice(env, temp, inclusive=True)


def _dissolved_terms(toxicant: "Toxicant", chem: "Chemical", chem_state: dict, temp: float, ph: float,
                     t, dt: float, env: "Environment", state_vars, oxygen: float) -> float:
    """The dissolved toxicant's own fate terms (TToxics.Derivative without
    the carrier exchange): - Hydrolysis - Photolysis - MicrobialMetabolism
    - Volatilization - WashOut. ``TOBS_KELVIN`` stands in for hydrolysis'
    reference temperature, which no ChemicalRecord field carries (5.30)."""
    from .state import _find_driver_value

    params = chem.params
    water = toxicant.value or 0.0
    kelvin = temp + 273.15
    nondissoc = chem_state["nondissoc"]

    arrhen = _fate.arrhenius_adjustment(params.en or 0.0, kelvin, TOBS_KELVIN)
    khyd = _fate.k_hyd(params.k_acid or 0.0, params.k_base or 0.0, params.k_uncat or 0.0, ph, arrhen)
    hydrolysis = _fate.hydrolysis_rate(khyd, water)

    light = _find_driver_value(state_vars, "light")
    kphot = _fate.k_phot(params.photolysis_rate or 0.0, screening_factor_value=1.0,
                         light_factor_value=_fate.light_factor(light or 0.0))
    photolysis = _fate.photolysis_rate(kphot, water)

    microbial = 0.0
    if (params.km_degrdn or 0.0) > 0.0 and None not in (env.remin_t_opt, env.remin_t_max,
                                                          env.remin_ph_min, env.remin_ph_max):
        microbial = _fate.microbial_degradation(
            km_degrdn=params.km_degrdn or 0.0, km_degr_anaerobic=params.km_degr_anaerobic or 0.0,
            oxygen=oxygen, temperature=temp, t_opt=env.remin_t_opt, t_max=env.remin_t_max,
            ph=ph, ph_min=env.remin_ph_min, ph_max=env.remin_ph_max, toxicant_phase=water,
        )

    wind = _find_driver_value(state_vars, "wind") or 0.0
    thick = env.get_depth()
    k_reaer_value = _reaer.k_reaer(wind, thick, temp, vel=None, depth=None)
    kliq = _fate.k_liq(k_reaer_value, thick, chem.mol_weight or 0.0, nondissoc)
    kgas = _fate.k_gas(wind, chem.mol_weight or 0.0)
    henry_law = _fate.henry_law_dimensionless(chem.henry or 0.0, hlc_salt_factor=1.0, temperature_kelvin=kelvin)
    kovol = _fate.k_o_vol(kliq, kgas, henry_law, nondissoc)
    tox_sat = _fate.toxicant_saturation(toxicant_air=0.0, henry_law_value=henry_law, nondissoc=nondissoc)
    volatilization = _fate.volatilization_rate(kovol, thick, tox_sat, water)
    # Windows volatilises only above Ice_Cover_Temp (toxprocs.inc:204); this
    # port never had that gate (CLAUDE.md 5.117). Packet W1 applies it only
    # when an ice dates/series source covers the day, so neither mode's
    # default moves.
    if volatilization_off_under_ice(env, temp):
        volatilization = 0.0

    volume = env.seg_volume()
    washout = env.seg_discharge(t, dt) / volume * water if volume > 0 else 0.0
    return -hydrolysis - photolysis - microbial - volatilization - washout


def toxicant_net_rate(toxicant: "Toxicant", t, dt: float, env: "Environment",
                      state_vars: List["StateVariable"]) -> float:
    """A toxicant's own ``rate()`` is 0: ``coupled_rates`` supplies the
    whole derivative in the solver's coupled pass."""
    return 0.0


# Bound once, not per call (packet P1.2, item 3); at the end of the module so
# that circular imports resolve whichever module is loaded first.
from . import detrital_formation as _df  # noqa: E402
from . import foodweb as _fw  # noqa: E402
from . import photosynthesis as _photosynthesis  # noqa: E402
from . import sediment_layers as _sl  # noqa: E402
from . import state as _state  # noqa: E402
