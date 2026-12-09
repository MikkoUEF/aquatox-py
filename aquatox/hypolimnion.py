# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: AQSTUDY.inc, Numerical.inc, State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""The hypolimnion segment: two segments while a lake is stratified.

AQUATOX 3.2 runs a stratified, unlinked site as two segments
(TStates.Check_Stratification, State.inc :8143-8468):

- at onset, ``Initiate_Stratification`` duplicates every state variable into
  a hypolimnion segment (``DuplicateTState``) and ``SetVars`` divides what
  lives on the bottom: organisms and sedimented detritus held in g/m2
  (``Convert_g_m2_to_mg_L``), fish excepted, go to each segment by its share
  of the bottom, ``EpiBenthicArea = AreaFrac(MeanThick[Epi], ZMax)``, and
  surface-floating phytoplankton all to the epilimnion; everything else
  keeps its concentration in both;
- the two segments are integrated together (Numerical.inc ``Derivs``), each
  with its own volume, flows, temperature and light, coupled by thermocline
  diffusion (``TurbDiff``), sinking from the epilimnion's water into the
  hypolimnion's (``SinkToHypo``/``SinkFromEp``), surface floaters rising
  (``Floating``) and fish leaving an oxygen-poor hypolimnion
  (``StratMigration``); estuarine entrainment does not apply to a lake;
- at overturn (``TStates.Overturn`` :8007-8140) the segments merge by
  volume, sediment-bed variables by the bed volume of each segment.

Output is the epilimnion's (the hypolimnion writes its own results table).
CLAUDE.md 5.72.
"""
from __future__ import annotations

import copy
from datetime import timedelta
from typing import TYPE_CHECKING, Dict, List, Tuple

from . import classify as _classify

if TYPE_CHECKING:  # pragma: no cover
    from .core import Environment, Simulation
    from .state import StateVariable

TINY = 5e-19


# ---------------------------------------------------------------------------
# Which variables take part in what
# ---------------------------------------------------------------------------

def _kind(sv) -> str | None:
    structure = getattr(sv, "structure", None)
    return structure.kind if structure is not None else None


def is_floating(sv) -> bool:
    """Surface-floating phytoplankton (PAlgalRec.SurfaceFloating)."""
    Plant = _state.Plant
    params = getattr(sv, "params", None)
    return (
        isinstance(sv, Plant) and params is not None
        and params.plant_type == "Phytoplankton" and bool(params.surface_floating)
    )


def is_floating_macrophyte(sv) -> bool:
    from .state import Plant
    params = getattr(sv, "params", None)
    return (
        isinstance(sv, Plant) and params is not None and params.plant_type == "Macrophytes"
        and (getattr(params, "macrophyte_type", None) or "benthic").strip().lower() != "benthic"
    )


def diffuses(sv) -> bool:
    """Whether the variable crosses the thermocline by TurbDiff: non-floating
    phytoplankton (TPlant.Derivative), plankton invertebrates
    (TAnimal.Derivative), water-column detritus (TSuspendedDetr/TDissDetr)
    and ammonia, nitrate, phosphate, carbon dioxide and oxygen."""
    Animal = _state.Animal
    Detritus = _state.Detritus
    Plant = _state.Plant
    if isinstance(sv, Plant):
        params = sv.params
        return (
            params is not None and params.plant_type == "Phytoplankton"
            and not params.surface_floating
        )
    if isinstance(sv, Animal):
        params = sv.params
        return params is not None and (params.animal_type or "").strip().lower() == "plankton invert"
    if isinstance(sv, Detritus):
        return sv.layer == "water"
    return _kind(sv) in (
        _classify.KIND_AMMONIA, _classify.KIND_NITRATE, _classify.KIND_PHOSPHORUS,
        _classify.KIND_OXYGEN, _classify.KIND_CO2,
    )


def migrates(sv) -> bool:
    """TStateVariable.CanMigrate: fish and nekton invertebrates."""
    Animal = _state.Animal
    if not isinstance(sv, Animal) or sv.params is None:
        return False
    animal_type = (sv.params.animal_type or "").strip().lower()
    return animal_type in ("fish", "nekton invert.")


def is_bed_variable(sv) -> bool:
    """A sediment-diagenesis state (layer below the water column)."""
    return _kind(sv) == _classify.KIND_DIAGENESIS


def _splits_by_area(sv) -> bool:
    """Convert_g_m2_to_mg_L and not fish: held in g/m2 on the bottom."""
    from .state import is_areal, is_fish
    return is_areal(sv) and not is_fish(sv)


# ---------------------------------------------------------------------------
# Onset and overturn
# ---------------------------------------------------------------------------

def _shared_memo(state_vars) -> dict:
    """Objects the two segments may share when duplicating: parameters,
    loadings and structure never change during a run."""
    memo: dict = {}
    for sv in state_vars:
        for attr in ("params", "loadings", "structure", "nutrient_flags"):
            obj = getattr(sv, attr, None)
            if obj is not None:
                memo[id(obj)] = obj
    return memo


def initiate(sim: "Simulation", t) -> None:
    """Initiate_Stratification: split the run into two segments at ``t``."""
    env = sim.env
    volume_sv = env.volume_sv
    env.split = True
    env.segment = "epi"
    epi_vars = sim.state_vars

    memo = _shared_memo(epi_vars)
    if env.food_web is not None:
        memo[id(env.food_web.interactions)] = env.food_web.interactions
    to_copy = [sv for sv in epi_vars if sv is not volume_sv]
    hypo_vars, food_web, diagenesis = copy.deepcopy(
        (to_copy, env.food_web, env.diagenesis), memo
    )

    hypo = copy.copy(env)
    hypo.segment = "hypo"
    hypo.food_web = food_web
    hypo.diagenesis = diagenesis
    if diagenesis is not None:
        diagenesis.denitr_l1 = env.diagenesis.denitr_l1     # one running total
    hypo.organism_losses = {}
    hypo.sink_to_hypo = {}
    hypo.o2_history = []   # TStates.Load starts PO2Concs empty
    hypo.daily_light_history = dict(env.daily_light_history)
    hypo.other = env
    hypo.segment_states = hypo_vars
    env.other = hypo
    env.segment_states = epi_vars

    total = env.volume
    v_epi = env.epilimnion_volume()
    v_hyp = env.hypolimnion_volume()
    benthic = env.epi_benthic_fraction()
    epi_by_name = {sv.name: sv for sv in epi_vars}
    split_fraction = {}
    for hyp in hypo_vars:
        epi = epi_by_name[hyp.name]
        conc = hyp.value
        if is_floating(hyp):
            epi.value = conc * total / v_epi
            hyp.value = 0.0
        elif _splits_by_area(hyp):
            frac = 1.0 if is_floating_macrophyte(hyp) else benthic
            epi.value = conc * total * frac / v_epi
            hyp.value = conc * total * (1.0 - frac) / v_hyp
            split_fraction[hyp.name] = frac
    # The toxicant in a carrier split by area is split with it; that in a
    # floating alga stays as it was (SetVars; CLAUDE.md 5.81).
    from .state import Toxicant
    for hyp in hypo_vars:
        if isinstance(hyp, Toxicant) and hyp.carrier_name in split_fraction:
            frac = split_fraction[hyp.carrier_name]
            epi = epi_by_name[hyp.name]
            conc = hyp.value
            epi.value = conc * total * frac / v_epi
            hyp.value = conc * total * (1.0 - frac) / v_hyp

    env.onset_benthic_area = hypo.onset_benthic_area = benthic
    env.init_mean_thick = env.mean_thickness()
    hypo.init_mean_thick = hypo.mean_thickness()

    # SetMeanDischarge for both segments: the year's mean from now, split
    # like the discharge (StratOutflow).
    mean_discharge = env.recompute_mean_discharge(t)
    env.mean_discharge = mean_discharge * env.seg_flow_share(env.strat_outflow)
    hypo.mean_discharge = mean_discharge * hypo.seg_flow_share(hypo.strat_outflow)

    # CalcRiskConc for the hypolimnion's organisms (SetVars): LCInfinite
    # anew, no resistance or kill yet (CLAUDE.md 5.82).
    from . import ecotoxicology as _ecotox
    _ecotox.calc_risk_conc(hypo_vars, hypo)

    sim.hypo_env = hypo
    sim.hypo_vars = hypo_vars


def overturn(sim: "Simulation") -> None:
    """TStates.Overturn: merge the hypolimnion back, volume-weighted (bed
    variables weighted by each segment's bed volume)."""
    env = sim.env
    hypo = sim.hypo_env
    if hypo is None:
        return
    v_epi = env.epilimnion_volume()
    v_hyp = env.hypolimnion_volume()
    total = v_epi + v_hyp
    bed_epi = env.epi_benthic_fraction()
    by_name = {sv.name: sv for sv in sim.hypo_vars}
    for epi in sim.state_vars:
        hyp = by_name.get(epi.name)
        if hyp is None:
            continue
        if is_bed_variable(epi):
            epi.value = epi.value * bed_epi + hyp.value * (1.0 - bed_epi)
        elif total > 0:
            epi.value = (epi.value * v_epi + hyp.value * v_hyp) / total

    env.split = False
    env.other = None
    env.segment_states = None
    env.init_mean_thick = None
    env.onset_benthic_area = None
    env.sink_to_hypo = {}
    sim.hypo_env = None
    sim.hypo_vars = []


def move_thermocline(sim: "Simulation", old_epi_volume: float) -> None:
    """Perform_Dilute_or_Concentrate's second half (AQSTUDY.inc
    :3924-3985): when MaxEpiThick moves, the water between the old and the
    new thermocline changes segment with its contents. The segment that
    gains mixes it in; the one that loses keeps its concentrations."""
    from .state import dilutes_with_volume
    env = sim.env
    new_epi = env.epilimnion_volume()
    total = env.volume
    delta = new_epi - old_epi_volume
    if abs(delta) <= 0.0 or new_epi <= 0 or total - new_epi <= 0:
        return
    old_hyp = total - old_epi_volume
    new_hyp = total - new_epi
    by_name = {sv.name: sv for sv in sim.hypo_vars}
    for epi in sim.state_vars:
        hyp = by_name.get(epi.name)
        if hyp is None or not dilutes_with_volume(epi):
            continue
        if delta > 0:   # the epilimnion takes hypolimnion water
            epi.value = (epi.value * old_epi_volume + delta * hyp.value) / new_epi
        else:
            hyp.value = (hyp.value * old_hyp - delta * epi.value) / new_hyp


# ---------------------------------------------------------------------------
# Coupling terms
# ---------------------------------------------------------------------------

def vertical_dispersion(env: "Environment", t, total_discharge: float) -> float:
    """TStates.CalcVertDispersion, m2/d: 1.37e4 x Retention^-2.269 for a
    retention time up to 180 d, else DynamicZMean x SegVolum[Hyp] /
    ThermoclArea x |T_hyp(t-1) - T_hyp(t+1)| / (T_epi - T_hyp).

    Packet VD1 (Corrected mode only, ``env.vertical_dispersion_setting``):
    "temperature" uses the second form whatever the retention time; a
    number is the dispersion itself, m2/d. Called only while the segment
    is split, so the unstratified segment's dispersion stays 0. "aquatox"
    (the default) is the code as it was."""
    setting = getattr(env, "vertical_dispersion_setting", "aquatox")
    area = env.thermocline_area()
    if setting != "aquatox" and not isinstance(setting, str):
        return float(setting) if area >= TINY else 0.0
    retention = env.volume / total_discharge if total_discharge > 0 else 1000.0
    if area < TINY or retention <= 0:
        return 0.0
    if retention <= 180.0 and setting == "aquatox":
        return 1.37e4 * retention ** -2.269
    epi_now, hyp_now = env.raw_temperature_pair(t)
    hyp_before = env.raw_temperature_pair(t - timedelta(days=1))[1]
    hyp_after = env.raw_temperature_pair(t + timedelta(days=1))[1]
    if epi_now is None or hyp_now is None or hyp_before is None or hyp_after is None:
        return 0.0
    if epi_now == hyp_now:
        return 100.0
    return (
        env.get_depth() * (env.hypolimnion_volume() / area)
        * abs(hyp_before - hyp_after) / (epi_now - hyp_now)
    )


def exchange_rates(
    env: "Environment", hypo: "Environment",
    epi_vars: List["StateVariable"], hypo_vars: List["StateVariable"],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """(epilimnion, hypolimnion) rates, g/m3/d by state name, of the terms
    coupling the two segments: TurbDiff, SinkToHypo's arrival
    (SinkFromEp, DetrSinkFromEp), Floating and StratMigration."""
    epi_rates: Dict[str, float] = {}
    hyp_rates: Dict[str, float] = {}
    v_epi = env.epilimnion_volume()
    v_hyp = env.hypolimnion_volume()
    if v_epi <= 0 or v_hyp <= 0:
        return epi_rates, hyp_rates

    def add(rates, name, value):
        if value:
            rates[name] = rates.get(name, 0.0) + value

    # TurbDiff: BulkMixCoeff = VertDispersion x ThermoclArea / StaticZMean
    # (ICZMean: a site only stratifies with bathymetry).
    zmean = env.depth_mean
    bulk = env.vert_dispersion * env.thermocline_area() / zmean if zmean > 0 else 0.0
    Toxicant = _state.Toxicant
    by_name = {sv.name: sv for sv in hypo_vars}
    oxygen_hyp = next((sv for sv in hypo_vars if _kind(sv) == _classify.KIND_OXYGEN), None)
    # This stage's TurbDiff of each carrier in each segment, and the
    # carriers whose whole hypolimnion stock moves up (floating, migrating).
    turb_diff: Dict[str, Tuple[float, float]] = {}
    moves_up = set()
    for epi in epi_vars:
        hyp = by_name.get(epi.name)
        if hyp is None or isinstance(epi, Toxicant):
            continue
        if bulk > 0 and diffuses(epi):
            tds = []
            for mine, theirs, volume, rates in (
                (epi, hyp, v_epi, epi_rates), (hyp, epi, v_hyp, hyp_rates),
            ):
                td = _turb_diff(bulk, volume, mine.value, theirs.value)
                add(rates, mine.name, td)
                tds.append(td)
            turb_diff[epi.name] = (tds[0], tds[1])
        if is_floating(epi):
            # Everything floats up: -State below, State x V_hyp/V_epi above.
            add(hyp_rates, hyp.name, -hyp.value)
            add(epi_rates, epi.name, hyp.value * v_hyp / v_epi)
            moves_up.add(epi.name)
        if migrates(epi) and oxygen_hyp is not None:
            limit = epi.params.o2_ec50_growth
            if limit is not None and oxygen_hyp.value <= limit:
                add(hyp_rates, hyp.name, -hyp.value)
                add(epi_rates, epi.name, hyp.value * v_hyp / v_epi)
                moves_up.add(epi.name)

    for name, sink in env.sink_to_hypo.items():
        if name in by_name:
            add(hyp_rates, name, sink * v_epi / v_hyp)

    _toxicant_exchange(env, epi_vars, by_name, bulk, v_epi, v_hyp, turb_diff, moves_up,
                       epi_rates, hyp_rates, add)
    return epi_rates, hyp_rates


def plant_exchange_terms(plant, env: "Environment") -> Tuple[float, float]:
    """(TurbDiff, SinkFromEpi) of ``plant`` in ``env``'s segment, g/m3/d, as
    ``exchange_rates`` adds them -- for packet H10's rate diagnostics only.
    Both are 0 unless the site is split; SinkFromEpi is the epilimnion's
    last recorded SinkToHypo arriving in the hypolimnion (0 in the
    epilimnion, TPlant.SinkFromEp)."""
    other = getattr(env, "other", None)
    if not getattr(env, "split", False) and not getattr(other, "split", False):
        return 0.0, 0.0
    if other is None or not other.segment_states:
        return 0.0, 0.0
    hypo_side = getattr(env, "segment", "epi") == "hypo"
    epi_env, hyp_env = (other, env) if hypo_side else (env, other)
    v_epi = epi_env.epilimnion_volume()
    v_hyp = epi_env.hypolimnion_volume()
    if v_epi <= 0 or v_hyp <= 0:
        return 0.0, 0.0
    theirs = next((sv for sv in other.segment_states if sv.name == plant.name), None)
    turb = 0.0
    zmean = epi_env.depth_mean
    bulk = epi_env.vert_dispersion * epi_env.thermocline_area() / zmean if zmean > 0 else 0.0
    if theirs is not None and bulk > 0 and diffuses(plant):
        turb = _turb_diff(bulk, v_hyp if hypo_side else v_epi, plant.value, theirs.value)
    sink_from_epi = 0.0
    if hypo_side:
        sink_from_epi = (getattr(epi_env, "sink_to_hypo", None) or {}).get(plant.name, 0.0) * v_epi / v_hyp
    return turb, sink_from_epi


def _turb_diff(bulk: float, volume: float, mine: float, theirs: float) -> float:
    """TStateVariable.TurbDiff into ``mine``'s segment, g/m3/d, limited to
    what either side holds."""
    td = bulk / volume * (theirs - mine)
    if td < 0 and -td > mine:
        td = -mine
    if td > 0 and td > theirs:
        td = theirs
    return td


def _toxicant_exchange(env, epi_vars, hyp_by_name, bulk, v_epi, v_hyp, turb_diff, moves_up,
                       epi_rates, hyp_rates, add) -> None:
    """The toxicants' side of the coupling (CLAUDE.md 5.81): the dissolved
    toxicant diffuses like a nutrient (TToxics.TurbDiff; not under
    KeepDissToxConst, which freezes its whole derivative); a carrier's
    toxicant moves with the carrier's TurbDiff at the ppb of the segment it
    leaves (TToxics.ToxDiff); what sinks from the epilimnion arrives at the
    epilimnion's ppb, *not* scaled by the segments' volumes as the carrier
    is (Windows' SFE in TAlgae_ZooTox and TParticleTox.Derivative); and the
    toxicant of a carrier moving up whole moves with it."""
    Toxicant = _state.Toxicant
    _ppb = _toxicant.ppb

    keep_constant = bool(getattr(getattr(env, "setup", None), "flags", {}).get("KeepDissToxConst", False))
    epi_by_name = {sv.name: sv for sv in epi_vars}
    for epi in epi_vars:
        if not isinstance(epi, Toxicant):
            continue
        hyp = hyp_by_name.get(epi.name)
        if hyp is None:
            continue
        if epi.is_dissolved:
            if bulk > 0 and not keep_constant:
                add(epi_rates, epi.name, _turb_diff(bulk, v_epi, epi.value, hyp.value))
                add(hyp_rates, hyp.name, _turb_diff(bulk, v_hyp, hyp.value, epi.value))
            continue
        carrier = epi.carrier_name
        carrier_epi, carrier_hyp = epi_by_name.get(carrier), hyp_by_name.get(carrier)
        if carrier_epi is None or carrier_hyp is None:
            continue
        ppb_epi = _ppb(epi.value, carrier_epi.value) * 1e-6
        ppb_hyp = _ppb(hyp.value, carrier_hyp.value) * 1e-6
        if carrier in turb_diff:
            td_epi, td_hyp = turb_diff[carrier]
            add(epi_rates, epi.name, td_epi * (ppb_hyp if td_epi > 0 else ppb_epi))
            add(hyp_rates, hyp.name, td_hyp * (ppb_epi if td_hyp > 0 else ppb_hyp))
        sink = env.sink_to_hypo.get(carrier, 0.0)
        if sink:
            add(hyp_rates, hyp.name, sink * ppb_epi)
        if carrier in moves_up:
            add(hyp_rates, hyp.name, -hyp.value)
            add(epi_rates, epi.name, hyp.value * v_hyp / v_epi)


def set_drivers(sim: "Simulation", t, epi_temp, hypo_temp, light_value, ice_transmission) -> None:
    """The hypolimnion's own drivers: its temperature, no wind
    (TWindLoading), and the day's light without the ice-cover reduction,
    which TLight applies to the epilimnion only."""
    from .state import EnvironmentalDriver
    hypo = sim.hypo_env
    for sv in sim.hypo_vars:
        structure = getattr(sv, "structure", None)
        driver = getattr(structure, "driver", None) if structure is not None else None
        if driver is None:
            continue
        if driver == "temperature" and hypo_temp is not None:
            sv.value = hypo_temp
        elif driver == "wind":
            sv.value = 0.0
        elif driver == "light" and light_value is not None:
            sv.value = light_value / ice_transmission if ice_transmission > 0 else light_value
        elif driver == "ph" and hypo.ph_forcing_mode == "calculated":
            sv.value = hypo.calculated_ph(sim.hypo_vars)
        elif isinstance(sv, EnvironmentalDriver):
            twin = next((e for e in sim.state_vars if e.name == sv.name), None)
            if twin is not None:
                sv.value = twin.value
    hypo.volume = sim.env.volume
    hypo.is_stratified = True


# Bound once, not per call (packet P1.2, item 3); at the end of the module so
# that circular imports resolve whichever module is loaded first.
from . import state as _state  # noqa: E402
from . import toxicant as _toxicant  # noqa: E402
