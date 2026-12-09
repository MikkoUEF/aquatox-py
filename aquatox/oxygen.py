# aquatox/oxygen.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: reminerl.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Dissolved oxygen as AQUATOX's own source computes it (reminerl.inc:
TO2Obj.Derivative, Reaeration, KReaer, SumPhotosynthesis, SumRespiration).
CLAUDE.md 5.53.

    dO2/dt = Load + Reaeration + 1.6 x Photosynthesis
             - O2Biomass x (Decomposition + Respiration) - O2N x Nitrification
             - Washout

``Oxygen.rate()`` carries loading, reaeration, the decomposition of labile
detritus (``BOD``), nitrification and washout; photosynthesis and
respiration of every organism are added by the solver after all ``rate()``
calls (``biota_rate``), from ``Environment.organism_losses``.

Not done: sediment oxygen demand (the diagenesis model, chapter 7), the
anoxic flag and low-oxygen effects on animals (they need the O2 history
``O2EffectFrac`` keeps), stream velocity reaeration (no channel geometry).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, TYPE_CHECKING

from . import classify as _classify
from . import ice as _ice
from . import light as _light
from . import reaeration as _reaeration

if TYPE_CHECKING:
    from .core import Environment
    from .state import StateVariable

O2_PHOTO = 1.6  # TO2Obj.Derivative: O2 produced per unit photosynthesis
CO2_BIOMASS = 0.526  # TCO2Obj.Derivative: CO2 per unit respired/decomposed (Winberg)
UPTAKE_CO2 = 0.53    # TRemineralize.Assimilation: CO2 per unit photosynthesis
K_REAER_MAX = 24.0  # TO2Obj.KReaer's cap on the transfer rate, 1/d
BLOOM_DEPTH = 0.25  # m, reaeration depth under a cyanobacteria bloom


def o2_saturation(temperature: float, altitude: float = 0.0, salinity: float = 0.0) -> float:
    """O2Sat, mg/L: the APHA freshwater curve (Thomann and Mueller), a
    salinity term, and the altitude effect of Zison et al. (1978)."""
    tk = 273.15 + temperature
    ln_csf = (
        -139.34411 + 1.575701e5 / tk - 6.642308e7 / tk ** 2
        + 1.243800e10 / tk ** 3 - 8.621949e11 / tk ** 4
    )
    if salinity > 0:
        ln_csf -= salinity * (0.017674 - 10.754 / tk + 2140.7 / tk ** 2)
    alt_effect = (100.0 - 0.0035 * 3.28083 * altitude) / 100.0
    return math.exp(ln_csf) * alt_effect


def site_k_reaer(env: "Environment", temperature: float, wind: Optional[float]) -> float:
    """TO2Obj.KReaer for a standing water body: 0 under ice, the entered
    constant without ``UseCovar``, else the Schwarzenbach wind formula over
    the epilimnion's mean thickness, capped at 24/d, temperature-corrected.
    Velocity reaeration applies to streams only, and needs channel geometry
    no bundled study has."""
    if _ice.is_ice(env, temperature):        # packet W1: the one ice signal
        return 0.0
    if env.split and env.segment == "hypo":
        return 0.0
    if getattr(env, "linked_pair", False) and getattr(env, "link_vseg", None) == "hypo":
        return 0.0          # a linked hypolimnion segment: KReaer 0 (reminerl.inc :1448)
    if not env.use_covar:
        return env.entered_k_reaer
    thick = env.mean_thickness()
    k20 = min(_reaeration.k_reaer_standing(wind or 0.0, thick), K_REAER_MAX)
    return _reaeration.k_reaer_temperature_corrected(k20, temperature)


def reaeration(oxygen: float, env: "Environment", temperature: float, wind: Optional[float],
               state_vars: List["StateVariable"]) -> float:
    """TO2Obj.Reaeration, mg/L/d (negative: degassing). A cyanobacteria
    bloom (above 1 mg/L and above the other algae) confines the exchange
    depth to 0.25 m. Oxygen above twice saturation is returned to the air."""
    Plant = _state.Plant
    o2_sat = o2_saturation(temperature, env.altitude)
    thick = env.mean_thickness()
    blue_greens = other = 0.0
    for sv in state_vars:
        if isinstance(sv, Plant) and sv.params is not None and sv.params.plant_type == "Phytoplankton":
            if sv.value > 0:
                if sv.name.startswith("Cyanobacteria"):
                    blue_greens += sv.value
                else:
                    other += sv.value
    exchange_depth = BLOOM_DEPTH if blue_greens > 1.0 and blue_greens > other else thick
    exchange_depth = min(exchange_depth, thick)
    if exchange_depth <= 0:
        return 0.0
    rate = site_k_reaer(env, temperature, wind) * (o2_sat - oxygen) * thick / exchange_depth
    if oxygen > 2.0 * o2_sat and rate > 2.0 * o2_sat - oxygen:
        rate = 2.0 * o2_sat - oxygen
    return rate


def co2_saturation(temperature: float) -> float:
    """TCO2Obj.AtmosExch's CO2Sat, g/m3: Henry's constant (Bowie et al.
    1985) times the atmosphere's 0.00035 atm."""
    t_kelvin = 273.15 + temperature
    henry = 44000.0 * 10.0 ** (2385.73 / t_kelvin - 14.0184 + 0.0152642 * t_kelvin)
    return henry * 0.00035


def co2_atmospheric_exchange(co2: float, env: "Environment", temperature: float,
                             wind: Optional[float]) -> float:
    """TCO2Obj.AtmosExch (Schwarzenbach et al. 1993), g/m3/d: the oxygen
    reaeration coefficient scaled by (32/44)^0.25 times the deficit."""
    k_liq = site_k_reaer(env, temperature, wind) * (32.0 / 44.0) ** 0.25
    return k_liq * (co2_saturation(temperature) - co2)


def _assimilates_co2(plant, ph: Optional[float]) -> bool:
    """TRemineralize.Assimilation for CO2: algae (and bryophytes) take CO2
    up, except a plant precipitating CaCO3 (TPlant.Is_Pcp_CaCO3: pH >= 7.5
    and not a bryophyte or an "Other Algae" compartment), which draws its
    carbon from bicarbonate."""
    params = getattr(plant, "params", None)
    plant_type = (getattr(params, "plant_type", None) or "").strip()
    if plant_type not in ("Phytoplankton", "Periphyton", "Bryophytes"):
        return False
    other_alga = plant.name.startswith("OtherAlg")
    precipitating = ph is not None and ph >= 7.5 and not (plant_type == "Bryophytes" or other_alga)
    return not precipitating


def co2_biota_rate(state_vars: List["StateVariable"], env: "Environment") -> Dict[str, float]:
    """TCO2Obj.Derivative's organism terms: 0.526 x respiration of every
    organism (as oxygen's, CLAUDE.md 5.55) - 0.53 x photosynthesis of the
    plants that assimilate CO2 (none unless ammonia or nitrate is present,
    as in the source)."""
    Plant = _state.Plant
    _find_driver_value = _state._find_driver_value
    co2 = next(
        (sv for sv in state_vars
         if getattr(getattr(sv, "structure", None), "kind", None) == _classify.KIND_CO2),
        None,
    )
    losses = getattr(env, "organism_losses", None) or {}
    if co2 is None or not losses:
        return {}
    resp = sum(
        rec.get("respiration", 0.0) + (rec["excretion"] if rec["group"] == "animal" else 0.0)
        for rec in losses.values()
    )
    ph = _find_driver_value(state_vars, "ph")
    nitrogen = sum(
        sv.value for sv in state_vars
        if getattr(getattr(sv, "structure", None), "kind", None)
        in (_classify.KIND_AMMONIA, _classify.KIND_NITRATE)
    )
    assim = 0.0
    if nitrogen > 0:
        for rec in losses.values():
            org = rec.get("organism")
            if isinstance(org, Plant) and _assimilates_co2(org, ph):
                assim += rec.get("photosynthesis", 0.0) * UPTAKE_CO2
    return {co2.name: CO2_BIOMASS * resp - assim}


def biota_rate(state_vars: List["StateVariable"], env: "Environment") -> Dict[str, float]:
    """1.6 x photosynthesis - O2Biomass x respiration of every organism,
    from this evaluation's recorded losses."""
    oxygen = next(
        (sv for sv in state_vars
         if getattr(getattr(sv, "structure", None), "kind", None) == _classify.KIND_OXYGEN),
        None,
    )
    losses = getattr(env, "organism_losses", None) or {}
    if oxygen is None or not losses:
        return {}
    photo = sum(rec.get("photosynthesis", 0.0) for rec in losses.values())
    # Animals: the whole TAnimal.Respiration R, i.e. the recorded
    # respiration plus excretion after the 5.51 split (Windows' Oxygen
    # Respiration column, CLAUDE.md 5.55).
    resp = sum(
        rec.get("respiration", 0.0) + (rec["excretion"] if rec["group"] == "animal" else 0.0)
        for rec in losses.values()
    )
    return {oxygen.name: O2_PHOTO * photo - (env.o2_biomass or 0.0) * resp}


# Bound once, not per call (packet P1.2, item 3); at the end of the module so
# that circular imports resolve whichever module is loaded first.
from . import state as _state  # noqa: E402
