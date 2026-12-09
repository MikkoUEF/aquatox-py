# aquatox/sediment_layers.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: global.pas, reminerl.inc, Sediment.inc, State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""The multi-layer sediment model wired into the run (manual 6.2, packet
H6, CLAUDE.md 5.62), ported from AQUATOX's Sediment.inc (TSuspSediment,
TBottomSediment, TPoreWater, TDOMPoreWater), State.inc (UpdateSedData,
SedLayerArea) and reminerl.inc (TDissDetr's pore-water terms).

A study carries it when its file holds TBottomSediment state variables
(``SedModelIncluded``; Lake Ontario). Units follow the source: suspended
sediment mg/L, bed sediment g/m2, pore water m3/m2, DOM in pore water
mg/L of pore water.

What runs:

- suspended cohesives and non-cohesives (ObjID 1061): loading - washout
  + scour - deposition, where deposition and scour are the user's own
  daily loads on the layer-1 bed (``LDeposition``/``LScour``, g/d; the
  ``UseSSC`` sand-silt-clay equations are the stream-only alternative,
  not ported -- no study sets it);
- bed sediment: (deposition - scour) / SedLayerArea in the active layer;
- pore water: gain and loss with deposition and erosion at constant bed
  density (``From_Above``/``To_Above``);
- DOM in pore water: exchange with the water's dissolved detritus by
  burial/erosion, labile decomposition, and diffusion with
  ``UpperDispCoeff``; the water column takes the mirror terms
  (``DiffSed``, ``PWExp``, ``ToPW``);
- the bed's volume, depth, density and porosity (``UpdateSedData``) once
  per integration step.

Only the active layer (layer 1) is handled; Lake Ontario has one. Deeper
layers, burial into them and the out-of-system stack (``PushLayerOnStack``)
are not ported, nor are the toxicant terms (packet H5).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .core import Environment
    from .state import StateVariable

PORE_WATER, RE_DOM_PORE, LA_DOM_PORE = 25, 26, 27
COHESIVES, NON_COHESIVES, NON_COHESIVES2 = 47, 48, 49
SEDM_REFR_DETR, SEDM_LAB_DETR = 51, 52
TINY = 5e-19

#: ObjIDs (Sediment.inc ObjectID methods).
SUSP_SEDIMENT_OBJID = 1061
PORE_WATER_OBJID = 1048
DOM_PORE_OBJID = 1049

STATE_TEXT = {
    PORE_WATER: "Pore Water", RE_DOM_PORE: "R DOM PoreW", LA_DOM_PORE: "L DOM PoreW",
    COHESIVES: "Cohesives <63", NON_COHESIVES: "Non-Cohesives 63-250",
    NON_COHESIVES2: "Non-Cohesives >250",
}


def state_name(n_state: int, layer: int) -> str:
    """Windows' output name: ``Cohesives <63`` in the water, ``L1 Pore
    Water`` in a layer."""
    text = STATE_TEXT.get(n_state, str(n_state))
    return f"L{layer} {text}" if layer else text


@dataclass
class BedLayer:
    """TStates.SedData[i] (global.pas BedRecord)."""
    bed_depth_ic: float
    bed_density: float = 0.0      # g/m3
    frac_water: float = 0.0
    bed_volume: float = 0.0       # m3
    dyn_bed_depth: float = 0.0    # m
    upper_disp_coeff: Dict[datetime, float] = field(default_factory=dict)  # m2/d


@dataclass
class SedimentLayerModel:
    layers: List[BedLayer]
    densities: Dict[int, float]   # g/cm3, by nState (Densities47..52)
    l1_aim_density: float         # g/m3, TStates.L1AimDens
    deposition_loads: Dict[int, object] = field(default_factory=dict)  # nState -> LoadingSlot
    scour_loads: Dict[int, object] = field(default_factory=dict)
    # The layer-1 cohesives' LDepVel/LErodVel, m/d (TBottomCohesives): the
    # detritus' deposition and erosion velocities (CLAUDE.md 5.81).
    dep_vel: object = None
    erod_vel: object = None

    def disp_coeff(self, layer: int, t: datetime) -> float:
        """UpperDispCoeff.GetLoad(t, Interp=True); one point is constant."""
        series = self.layers[layer - 1].upper_disp_coeff
        if not series:
            return 0.0
        dates = sorted(series)
        if len(dates) == 1 or t <= dates[0]:
            return series[dates[0]]
        if t >= dates[-1]:
            return series[dates[-1]]
        for a, b in zip(dates, dates[1:]):
            if a <= t <= b:
                frac = (t - a).total_seconds() / (b - a).total_seconds()
                return series[a] + (series[b] - series[a]) * frac
        return series[dates[-1]]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse(text: str) -> Optional[SedimentLayerModel]:
    """The BedRecords, the ten UpperDispCoeff collections that follow them,
    Densities47..52 and each layer-1 bed sediment's LDeposition/LScour."""
    if '"TBottomSediment"' not in text:
        return None
    from . import loadings as _ld

    layers: List[BedLayer] = []
    for block in re.findall(r'"BedRecord":\s*\{(.*?)\}', text, re.DOTALL):
        def num(key: str) -> float:
            m = re.search(rf'"{key}":\s*([-\d.E+]+)', block)
            return float(m.group(1)) if m else 0.0
        layers.append(BedLayer(
            bed_depth_ic=num("BedDepthIC"), bed_density=num("BedDensity"),
            frac_water=num("FracWater"), bed_volume=num("BedVolume"),
            dyn_bed_depth=num("DynBedDepth"),
        ))
    # The dispersion collections: right after the last BedRecord, one
    # "Hourly"/"TCollection" pair per layer slot.
    last = [m.end() for m in re.finditer(r'"BedRecord":\s*\{.*?\}', text, re.DOTALL)]
    if last:
        tail = text[last[-1]:text.find('"SedNonReactive"', last[-1])]
        for i, coll in enumerate(re.findall(r'"TCollection":\s*\{(.*?)\n\s*\}', tail, re.DOTALL)):
            if i >= len(layers):
                break
            for d, v in re.findall(r'"Date":\s*([-\d.E+]+)\s*"Loading":\s*([-\d.E+]+)', coll):
                day = datetime(1899, 12, 30) + timedelta(days=float(d))
                layers[i].upper_disp_coeff[day] = float(v)
    densities = {
        int(n): float(v) for n, v in re.findall(r'"Densities(\d+)":\s*([-\d.E+]+)', text)
    }
    model = SedimentLayerModel(
        layers=layers, densities=densities,
        l1_aim_density=layers[0].bed_density if layers else 0.0,
    )
    for m in re.finditer(r'"TBottomSediment":\s*\{', text):
        block = text[m.end():m.end() + 6000]
        n_state = re.search(r'"nState":\s*(\d+)', block)
        layer = re.search(r'"Layer":\s*(\d+)', block)
        if not n_state or not layer or int(layer.group(1)) != 1:
            continue
        for key, target in (("LDeposition", model.deposition_loads), ("LScour", model.scour_loads)):
            sub = re.search(rf'"{key} LoadingsRecord":\s*\{{(.*?)\n\s*\}}', block, re.DOTALL)
            if sub:
                target[int(n_state.group(1))] = _ld.parse_loading_record(sub.group(1)).inflow
        if int(n_state.group(1)) == COHESIVES:
            for key, attr in (("LDepVel", "dep_vel"), ("LErodVel", "erod_vel")):
                sub = re.search(rf'"{key} LoadingsRecord":\s*\{{(.*?)\n\s*\}}', block, re.DOTALL)
                if sub:
                    setattr(model, attr, _ld.parse_loading_record(sub.group(1)).inflow)
    return model


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------

class _States:
    def __init__(self, state_vars):
        from . import classify as _c
        from .state import Detritus

        self.susp: Dict[int, "StateVariable"] = {}
        self.bed: Dict[int, "StateVariable"] = {}
        self.pore_water = None
        self.dom: Dict[int, "StateVariable"] = {}
        self.water_detr: Dict[tuple, "StateVariable"] = {}
        self.sed_detr: Dict[str, "StateVariable"] = {}
        for sv in state_vars:
            st = getattr(sv, "structure", None)
            if st is None:
                continue
            if st.kind == _c.KIND_SUSP_SEDIMENT:
                self.susp[st.n_state] = sv
            elif st.kind == _c.KIND_SEDIMENT and st.layer == 1:
                self.bed[st.n_state] = sv
            elif st.kind == _c.KIND_PORE_WATER and st.layer == 1:
                self.pore_water = sv
            elif st.kind == _c.KIND_DOM_PORE and st.layer == 1:
                self.dom[st.n_state] = sv
            if isinstance(sv, Detritus):
                if sv.layer == "water" and sv.phase is not None:
                    self.water_detr[(sv.type, sv.phase)] = sv
                elif sv.layer == "sediment":
                    self.sed_detr[sv.type] = sv


def sed_layer_area(env: "Environment") -> float:
    """TStates.SedLayerArea: the site's SurfArea."""
    return env.area


def static_zmean(env: "Environment") -> float:
    """TStates.StaticZMean: the site's ICZMean with bathymetry, else the
    initial volume over SurfArea."""
    if env.use_bathymetry and env.depth_mean:
        return env.depth_mean
    initial = env.volume_sv.initial if getattr(env.volume_sv, "initial", None) else env.volume
    return initial / env.area if env.area else 0.0


# ---------------------------------------------------------------------------
# UpdateSedData
# ---------------------------------------------------------------------------

def update_sed_data(model: SedimentLayerModel, state_vars, env: "Environment") -> None:
    """TStates.UpdateSedData for the active layer: volume, depth, density
    and porosity from its sediments, sedimented detritus and pore water."""
    st = _States(state_vars)
    area = sed_layer_area(env)
    sum_norm_vol = 0.0   # cm3/m2
    sum_mass = 0.0       # g
    zmean = static_zmean(env)
    for n_state in (COHESIVES, NON_COHESIVES, NON_COHESIVES2, SEDM_REFR_DETR, SEDM_LAB_DETR):
        if n_state in (SEDM_REFR_DETR, SEDM_LAB_DETR):
            sv = st.sed_detr.get("refractory" if n_state == SEDM_REFR_DETR else "labile")
            value = sv.value * zmean if sv is not None else 0.0
        else:
            sv = st.bed.get(n_state)
            value = sv.value if sv is not None else 0.0
        if value > 0:
            density = model.densities.get(n_state, 0.0)
            if density > 0:
                sum_norm_vol += value / density
            sum_mass += value * area
    pw = st.pore_water.value if st.pore_water is not None else 0.0
    sum_norm_vol = sum_norm_vol / 1.0e6 + pw
    pw_vol = max(pw * area, 0.0)
    sum_mass += pw_vol * 1.0e6
    layer = model.layers[0]
    layer.bed_volume = sum_norm_vol * area
    layer.dyn_bed_depth = sum_norm_vol
    layer.bed_density = sum_mass / layer.bed_volume if layer.bed_volume else 0.0
    layer.frac_water = pw_vol / layer.bed_volume if layer.bed_volume else 0.0


# ---------------------------------------------------------------------------
# Pore water
# ---------------------------------------------------------------------------

def _water_added(model: SedimentLayerModel, mass_per_day: Dict[int, float]) -> float:
    """cm3/d of water to add (or remove) to keep the bed at L1AimDens as
    these masses (g/d) are deposited (or eroded)."""
    bed = model.l1_aim_density
    total = 0.0
    for n_state, mass in mass_per_day.items():
        dens = model.densities.get(n_state, 0.0) * 1.0e6
        if dens <= 0 or bed <= 0:
            continue
        total += ((mass / dens) - (mass / bed)) / ((1.0 / bed) - 1.0e-6)
    return total


def _detritus_sedimentation(st: _States, env, t, dt, state_vars) -> Dict[str, float]:
    """TSuspendedDetr.Sedimentation (positive) and Resuspension, mg/L/d,
    per sedimented detritus type."""
    from . import detrital_formation as _df
    sed, resusp = {}, {}
    for detr_type in ("refractory", "labile"):
        sv = st.water_detr.get((detr_type, "particulate"))
        value = _df.sedimentation(sv, t, dt, env, state_vars) if sv is not None else 0.0
        sed[detr_type] = max(value, 0.0)
        resusp[detr_type] = max(-value, 0.0) + (
            _df.resuspension(sv, t, env, state_vars) if sv is not None else 0.0)
    return {"sed": sed, "resusp": resusp}


def pore_water_flows(model, st: _States, env, t, dt, state_vars):
    """(From_Above, To_Above) of the active layer's pore water, m3/m2/d."""
    area = sed_layer_area(env)
    zmean = env.get_depth()   # DynamicZMean
    detr = _detritus_sedimentation(st, env, t, dt, state_vars)
    dep = {n: _load(model.deposition_loads.get(n), env, t) for n in st.bed}
    ero = {n: min(_load(model.scour_loads.get(n), env, t), st.bed[n].value * area) for n in st.bed}
    for detr_type, n_state in (("refractory", SEDM_REFR_DETR), ("labile", SEDM_LAB_DETR)):
        if detr_type in st.sed_detr:
            dep[n_state] = detr["sed"][detr_type] * area * zmean
            ero[n_state] = detr["resusp"][detr_type] * area * zmean
    from_above = _water_added(model, dep) * 1.0e-6 / area if area else 0.0
    if from_above < TINY:
        from_above = 0.0
    to_above = _water_added(model, ero) * 1.0e-6 / area if area else 0.0
    pw = st.pore_water.value if st.pore_water is not None else 0.0
    to_above = min(to_above, pw)
    return from_above, to_above


def _load(slot, env, t) -> float:
    return env._loading_slot_value(slot, t) if slot is not None else 0.0


def detritus_velocities(model: SedimentLayerModel, env, t) -> tuple:
    """(DVel, EVel), m/d: TBottomCohesives.CalculateLoad's deposition and
    erosion velocities, which settle and resuspend particulate detritus
    while the sediment model runs (TSuspendedDetr.Sedimentation and
    Resuspension without UseSSC)."""
    return _load(model.dep_vel, env, t), _load(model.erod_vel, env, t)


def plant_decel(model: SedimentLayerModel, state_vars, env, t) -> float:
    """TPlant.Sedimentation's Decel while the sediment model runs: from the
    layer-1 cohesives' Deposition and Scour, 0 when both are 0, 1 when
    deposition exceeds scour, else Deposition / Scour."""
    st = _States(state_vars)
    susp, bed = st.susp.get(COHESIVES), st.bed.get(COHESIVES)
    if bed is None:
        return 0.0
    volume = env.current_volume()
    dep = min(_load(model.deposition_loads.get(COHESIVES), env, t),
              max(susp.value, 0.0) * volume if susp is not None else 0.0)
    sco = min(_load(model.scour_loads.get(COHESIVES), env, t), max(bed.value, 0.0) * sed_layer_area(env))
    if sco == 0 and dep == 0:
        return 0.0
    return 1.0 if dep > sco else dep / sco


def upper_diffusion(model, st: _States, dom, water_conc: float, env, t,
                    upper_units: bool) -> float:
    """TDOMPoreWater.UpperDiffusion for the active layer, mg/L/d of pore
    water (or of the water column with ``upper_units``)."""
    pw = st.pore_water
    area = sed_layer_area(env)
    if pw is None or pw.value * area < TINY:
        return 0.0
    layer = model.layers[0]
    porosity = layer.frac_water
    disp = model.disp_coeff(1, t)
    if disp < TINY or layer.dyn_bed_depth <= 0 or porosity <= 0:
        return 0.0
    diff = (disp * area * porosity ** 2 / layer.dyn_bed_depth) * (water_conc - dom.value / porosity)
    norm = env.current_volume() if upper_units else pw.value * area
    return diff / norm if norm >= TINY else 0.0


# ---------------------------------------------------------------------------
# Derivatives
# ---------------------------------------------------------------------------

def coupled_rates(model: SedimentLayerModel, state_vars, env: "Environment", t, dt) -> Dict[str, float]:
    from . import nutrient_cycling as _nc

    st = _States(state_vars)
    rates: Dict[str, float] = {}
    area = sed_layer_area(env)
    volume = env.current_volume()

    def add(sv, value):
        if sv is not None and value:
            rates[sv.name] = rates.get(sv.name, 0.0) + value

    # Suspended and bed sediments.
    for n_state, susp in st.susp.items():
        bed = st.bed.get(n_state)
        dep = sco = 0.0
        if bed is not None:
            dep = min(_load(model.deposition_loads.get(n_state), env, t), max(susp.value, 0.0) * volume)
            sco = min(_load(model.scour_loads.get(n_state), env, t), max(bed.value, 0.0) * area)
        add(susp, _susp_loading(susp, env, t) - _nc.washout(susp, t, dt, env)
            + ((sco - dep) / volume if volume else 0.0))
        add(bed, (dep - sco) / area if area else 0.0)

    # Pore water and its DOM.
    from_above, to_above = pore_water_flows(model, st, env, t, dt, state_vars)
    pw = st.pore_water
    if pw is not None:
        add(pw, from_above - to_above)
    for n_state, dom in st.dom.items():
        water = st.water_detr.get(("labile" if n_state == LA_DOM_PORE else "refractory", "dissolved"))
        water_conc = water.value if water is not None else 0.0
        if pw is None or pw.value * area < TINY:
            continue
        pw_liters = pw.value * area * 1e3
        gain = water_conc * from_above * area * 1e3 / pw_liters
        loss = dom.value * to_above / pw.value if pw.value else 0.0
        decomp = _dom_decomposition(dom, state_vars, env) if n_state == LA_DOM_PORE else 0.0
        diff_up = upper_diffusion(model, st, dom, water_conc, env, t, upper_units=False)
        add(dom, gain - loss - decomp + diff_up)
        if water is not None and volume:
            # TDissDetr: DiffSed, PWExp, ToPW.
            diff_sed = -upper_diffusion(model, st, dom, water_conc, env, t, upper_units=True)
            pw_exp = dom.value * to_above / pw.value * pw.value * area / volume if pw.value else 0.0
            to_pw = water_conc * from_above * area / volume
            add(water, diff_sed + pw_exp - to_pw)
    return rates


def _susp_loading(sv, env, t) -> float:
    """TSuspSediment.CalculateLoad: inflow concentration x Inflow/SegVol,
    point and nonpoint sources g/d / SegVol, direct precipitation kg/d x
    1000 / SegVol."""
    from . import loadings as _ld
    record = getattr(sv, "loadings", None)
    volume = env.current_volume()
    if record is None or record.no_user_load or volume <= 0:
        return 0.0
    load = env._loading_slot_value(record.inflow, t) * env.effective_inflow(t) / volume
    for slot in (_ld.SLOT_POINT_SOURCE, _ld.SLOT_DIRECT_PRECIP, _ld.SLOT_NONPOINT_SOURCE):
        mult = 1000.0 if slot == _ld.SLOT_DIRECT_PRECIP else 1.0
        load += env._loading_slot_value(record.slot(slot), t) * mult / volume
    return load


def _dom_decomposition(dom, state_vars, env) -> float:
    """TStateVariable.Decomposition of labile DOM in the active layer:
    HalfSatO 8 (sediment), water-column O2, DecayMax_Lab."""
    from . import remineralization as _remin
    from . import classify as _c
    from .state import _find_by_kind, _find_driver_value

    if env.decay_max_lab is None or env.remin_t_opt is None or env.remin_t_max is None:
        return 0.0
    temp = _find_driver_value(state_vars, "temperature")
    ph = _find_driver_value(state_vars, "ph")
    if temp is None or ph is None:
        return 0.0
    oxygen = _find_by_kind(state_vars, _c.KIND_OXYGEN)
    do_corr = (
        _remin.do_correction(oxygen.value, env.decay_max_lab, half_sat_o=_remin.HALF_SAT_O_SEDIMENT)
        if oxygen is not None else 1.0
    )
    t_corr = _remin.temperature_correction(temp, env.remin_t_opt, env.remin_t_max)
    ph_corr = _remin.ph_correction(ph, env.remin_ph_min, env.remin_ph_max)
    return _remin.decomposition_rate(dom.value, env.decay_max_lab, do_corr, t_corr, ph_corr)


def output_values(model: SedimentLayerModel) -> Dict[str, float]:
    """Windows' bed columns: ``L1Bed Depth`` (m), ``L1Density`` (g/cm3),
    ``L1Poros``, ``L1Volume`` (m3)."""
    layer = model.layers[0]
    return {
        "L1Bed Depth": layer.dyn_bed_depth,
        "L1Density": layer.bed_density / 1.0e6,
        "L1Poros": layer.frac_water,
        "L1Volume": layer.bed_volume,
    }
