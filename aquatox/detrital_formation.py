# aquatox/detrital_formation.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: reminerl.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Detrital formation and detritus sedimentation, manual 5.1 eq. (150)-(155)
and (165)-(167), as AQUATOX's own source wires them between the six detritus
compartments (reminerl.inc: TDetritus.DetritalFormation, Mort_To_Detr,
Excr_To_Diss_Detr, PlantSink_To_Detr, SedDetritalFormation;
TSuspendedDetr.Sedimentation). CLAUDE.md 5.48.

Where dead and excreted organic matter goes:

- mortality of algae, macrophytes and animals: split over the four
  water-column compartments by ``MORT_TO_DETR``;
- algal photorespiration and animal excretion: dissolved detritus only,
  ``EXCR_TO_DISS_DETR``;
- algal sinking: sedimented detritus, 92 % labile (``PLANT_SINK_TO_DETR``);
- defecation: sedimented detritus, handled by ``aquatox.foodweb``.

Organisms record their loss terms in ``Environment.organism_losses`` while
their own ``rate()`` runs; the solver resets it before each evaluation and
calls ``formation_rates`` after every ``rate()`` has run, so the result does
not depend on the order of the state variables.

Sedimented detritus is credited in the same mg/L-per-day units as the water
column, as the source keeps it internally. Initial conditions of sedimented
detritus are not converted from the file's g/m2 (source:
Convert_Initial_Condition_Units) -- a separate, still-open gap.

Every organism is credited: fish, zoobenthos, periphyton and macrophytes
are held in g/m3 like the plankton (CLAUDE.md 5.49), so their losses are
in the same units as the water-column detritus.

Not done: periphyton sloughing and
toxic dislodging (5.22), macrophyte breakage (evaluates at zero velocity).
"""
from __future__ import annotations

from typing import Dict, List, TYPE_CHECKING

from . import ice as _ice
from . import light as _light

if TYPE_CHECKING:
    from .core import Environment
    from .state import Detritus, StateVariable

# (type, phase) of a water-column compartment.
DISS_REFR = ("refractory", "dissolved")
DISS_LAB = ("labile", "dissolved")
PART_REFR = ("refractory", "particulate")
PART_LAB = ("labile", "particulate")

# TDetritus.Mort_To_Detr.
MORT_TO_DETR = {
    "alga": {DISS_LAB: 0.27, DISS_REFR: 0.03, PART_LAB: 0.65, PART_REFR: 0.05},
    "macrophyte": {DISS_LAB: 0.24, DISS_REFR: 0.01, PART_LAB: 0.38, PART_REFR: 0.37},
    "bryophyte": {DISS_LAB: 0.00, DISS_REFR: 0.25, PART_LAB: 0.00, PART_REFR: 0.75},
    "animal": {DISS_LAB: 0.27, DISS_REFR: 0.03, PART_LAB: 0.56, PART_REFR: 0.14},
}

# TDetritus.Excr_To_Diss_Detr.
EXCR_TO_DISS_DETR = {
    "alga": {DISS_LAB: 0.9, DISS_REFR: 0.1},
    "macrophyte": {DISS_LAB: 0.8, DISS_REFR: 0.2},
    "bryophyte": {DISS_LAB: 0.8, DISS_REFR: 0.2},
    "animal": {DISS_LAB: 1.0, DISS_REFR: 0.0},
}

# TDetritus.PlantSink_To_Detr, sedimented labile / refractory.
PLANT_SINK_TO_DETR = {"labile": 0.92, "refractory": 0.08}

# GameteLoss -> SuspLabDetr (TDetritus.DetritalFormation).
GAMETE_TO_DETR = {PART_LAB: 1.0}

# TSuspendedDetr.Sedimentation: wind above which, in water no deeper than
# 1 m, sedimentation turns into resuspension.
RESUSPENSION_WIND = 5.5   # m/s
RESUSPENSION_DEPTH = 1.0  # m


def record_losses(env: "Environment", organism, group: str, *, mortality: float = 0.0,
                  excretion: float = 0.0, sink: float = 0.0, respiration: float = 0.0,
                  photosynthesis: float = 0.0, gamete: float = 0.0, **extra: float) -> None:
    """Called by an organism's ``rate()``: its losses this evaluation, g/m3/d.
    ``extra`` holds the terms only the toxicant chain reads (washout,
    fishing, emergence, sink_to_hypo, total_respiration, t_corr; CLAUDE.md
    5.81)."""
    losses = getattr(env, "organism_losses", None)
    if losses is None:
        return
    losses[organism.name] = {
        "organism": organism, "group": group, "mortality": mortality, "excretion": excretion,
        "sink": sink, "respiration": respiration, "photosynthesis": photosynthesis,
        "gamete": gamete, **extra,
    }


def formation_rates(state_vars: List["StateVariable"], env: "Environment") -> Dict[str, float]:
    """Detrital formation of every detritus compartment, mg/L/d, from the
    losses organisms recorded in this evaluation."""
    Detritus = _state.Detritus

    water: Dict[tuple, "Detritus"] = {}
    sediment: Dict[str, "Detritus"] = {}
    for sv in state_vars:
        if isinstance(sv, Detritus):
            if sv.layer == "water" and sv.phase is not None:
                water[(sv.type, sv.phase)] = sv
            elif sv.layer == "sediment":
                sediment[sv.type] = sv

    rates: Dict[str, float] = {}

    def credit(sv, amount: float) -> None:
        if sv is not None and amount:
            rates[sv.name] = rates.get(sv.name, 0.0) + amount

    routed = _nc.routed
    for losses in (getattr(env, "organism_losses", None) or {}).values():
        group = losses["group"]
        org = losses.get("organism")
        # In Corrected mode each split is routed to the poorer pools as far
        # as the organism's own N and P fall short (packet H13.2).
        for key, fraction in routed(env, org, "mortality", MORT_TO_DETR[group], water).items():
            credit(water.get(key), losses["mortality"] * fraction)
        for key, fraction in routed(env, org, "excretion", EXCR_TO_DISS_DETR[group], water).items():
            excreted = losses["excretion"]
            if group == "animal":
                # Windows (3.2) routes an animal's respiration to dissolved
                # detritus with its excretion: its L detr diss DF_Excretion
                # equals animal Respiration + Excretion + 0.9 x algal
                # excretion (CLAUDE.md 5.55).
                excreted += losses.get("respiration", 0.0)
            credit(water.get(key), excreted * fraction)
        if losses.get("gamete"):
            for key, fraction in routed(env, org, "gamete", GAMETE_TO_DETR, water).items():
                credit(water.get(key), losses["gamete"] * fraction)
        if losses["sink"]:
            sink_split = routed(env, org, "sink", PLANT_SINK_TO_DETR, sediment) if sediment else PLANT_SINK_TO_DETR
            for detr_type, fraction in sink_split.items():
                credit(sediment.get(detr_type), losses["sink"] * fraction)
    return rates


def resuspension(detritus: "Detritus", t, env: "Environment", state_vars: List["StateVariable"]) -> float:
    """TSuspendedDetr.Resuspension, mg/L/d, into a particulate compartment
    from the sedimented one of its type: SedState x EVel / Thick with the
    sediment model (EVel the layer-1 cohesives' erosion velocity), else 0
    (CLAUDE.md 5.81)."""
    Detritus = _state.Detritus

    model = getattr(env, "sed_layers", None)
    if model is None or detritus.layer != "water" or detritus.phase != "particulate":
        return 0.0
    _, erod_vel = _sl.detritus_velocities(model, env, t)
    thick = env.mean_thickness()
    if erod_vel <= 0 or thick <= 0:
        return 0.0
    bed = next((sv for sv in state_vars
                if isinstance(sv, Detritus) and sv.layer == "sediment" and sv.type == detritus.type), None)
    return (bed.value if bed is not None else 0.0) * erod_vel / thick


def sink_to_hypo(sedimented: float, env: "Environment") -> float:
    """DetrSinkToHypo (and a plant's SinkToHypo): the part of the
    epilimnion's sinking that lands in the hypolimnion's water column rather
    than on the epilimnion's bottom, g/m3 epilimnion/d. None of a
    resuspension (negative sinking)."""
    if sedimented <= 0:
        return 0.0
    return env.sink_to_hypo_fraction() * sedimented


def sedimentation(detritus: "Detritus", t, dt: float, env: "Environment",
                  state_vars: List["StateVariable"]) -> float:
    """TSuspendedDetr.Sedimentation for a lake without the sediment model or
    inorganic sediments, mg/L/d; negative is resuspension:

        KSed / Thick * State * Decel * DensFactor

    doubled under ice, reversed when wind >= 5.5 m/s over water no deeper
    than 1 m (limited to what the sedimented compartment holds).
    ``DensFactor`` is 1 without salinity. While split, ``sink_to_hypo`` of
    it goes to the hypolimnion (CLAUDE.md 5.72)."""
    Detritus = _state.Detritus
    _find_driver_value = _state._find_driver_value

    if detritus.layer != "water" or detritus.phase != "particulate":
        return 0.0
    thick = env.mean_thickness()
    model = getattr(env, "sed_layers", None)
    if model is not None:
        # With the sediment model: State x DVel / Thick, DVel the layer-1
        # cohesives' deposition velocity (CLAUDE.md 5.81).
        dep_vel, _ = _sl.detritus_velocities(model, env, t)
        return detritus.value * dep_vel / thick if thick > 0 else 0.0
    if env.k_sed is None or thick <= 0:
        return 0.0
    discharge = env.get_true_discharge(t, dt)
    decel = 1.0
    if env.mean_discharge > 0 and discharge > env.mean_discharge:
        decel = env.mean_discharge / discharge
    sedimented = env.k_sed / thick * detritus.value * decel

    wind = _find_driver_value(state_vars, "wind")
    if wind is not None and wind >= RESUSPENSION_WIND and thick <= RESUSPENSION_DEPTH:
        sedimented = -sedimented
    temperature = _find_driver_value(state_vars, "temperature")
    if _ice.is_ice(env, temperature):            # packet W1: the one ice signal
        sedimented *= 2.0
    if sedimented < 0:
        bed = next(
            (sv for sv in state_vars
             if isinstance(sv, Detritus) and sv.layer == "sediment" and sv.type == detritus.type),
            None,
        )
        bed_value = bed.value if bed is not None else 0.0
        sedimented = max(sedimented, -bed_value)
    return sedimented


# Bound once, not per call (packet P1.2, item 3); at the end of the module so
# that circular imports resolve whichever module is loaded first.
from . import sediment_layers as _sl  # noqa: E402
from . import state as _state  # noqa: E402
from . import nutrient_cycling as _nc  # noqa: E402
