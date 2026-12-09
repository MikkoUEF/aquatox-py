# aquatox/p_ledger.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: Numerical.inc, reminerl.inc, State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Packet J4b step 2: where does lake A's surplus P come from?

A diagnostic ledger, off unless ``env.p_ledger`` is a dict (``enable``):
the P mass (kg) three candidates add outside the recorded fluxes, time
integrated over accepted steps --

``zero_clamp``
    states below 0 set to 0 at the start of a step (Numerical.inc
    AdaptiveStep / CheckZeroState; solver.zero_negative_states), each
    state's P content times its volume;
``l1_po4_set``
    the steady-state layer-1 phosphate CalculateSOD sets instead of
    integrating (diagenesis.calculate_sod), change times the layer volume;
``tp_inflow_clamp``
    with Total-P inflow, organic P above the total: the inorganic part is
    held at 0 (nutrient_cycling.nutrient_loading; reminerl.inc
    TotNutrient_Dynamic_Inflow), so the organic excess enters on top.

Nothing here changes a result.
"""
from __future__ import annotations

from typing import Dict

CANDIDATES = ("zero_clamp", "l1_po4_set", "tp_inflow_clamp")


def enable(env) -> Dict[str, float]:
    env.p_ledger = {c: 0.0 for c in CANDIDATES}
    env.p_ledger_rate = 0.0
    return env.p_ledger


def p_content_and_volume(sv, env):
    """(g P per unit of the state, m3 it fills) or None: nutrients, water
    detritus and organisms in the water (g/m3), diagenesis P states. Buried
    detritus (g/m2) is not lake mass: 3.2's Tot. Mass sums SedmRefrDetr ..
    SuspLabDetr only (State.inc:4467) and books burial as a loss
    (reminerl.inc:2199-2207; ``burial_terms``, CAL2b B1)."""
    from . import classify as _classify
    from .diagenesis import diagenesis_volume
    from .nutrient_cycling import organism_ratio
    from .state import Animal, Detritus, Plant

    st = getattr(sv, "structure", None)
    kind = getattr(st, "kind", None)
    if kind == _classify.KIND_PHOSPHORUS:
        return 1.0, env.seg_volume()
    if kind == _classify.KIND_DIAGENESIS and env.diagenesis is not None:
        if sv.name.endswith("PO4") or "POP" in sv.name:
            layer = 1 if sv.name.startswith("L1") else 2
            return 1.0, diagenesis_volume(env, env.diagenesis, layer)      # g P/m3 of the layer
        return None
    if isinstance(sv, Detritus) and sv.layer == "buried":
        return None
    if isinstance(sv, (Detritus, Plant, Animal)):
        ratio = organism_ratio(sv, env, "P")
        if ratio:
            return ratio, env.seg_volume()
    return None


def burial_terms(seg_vars, env, content) -> Dict[str, float]:
    """``{"burial: <buried pool>": g/d}`` (negative, a loss): DailyBurial of
    sedimented detritus into the buried pool of its type, where that pool
    exists (TSedimentedDetr.Derivative, ``Bur`` only if PBD <> nil), times
    the sedimented pool's nutrient ratio and the segment volume, as 3.2's
    TrackMB books ``Burial`` (reminerl.inc:2199-2207). ``content(sv, env)``
    is ``p_content_and_volume`` or ``budget.n_content_and_volume``."""
    from .state import Detritus, daily_burial

    out: Dict[str, float] = {}
    for bur in seg_vars:
        if not (isinstance(bur, Detritus) and bur.layer == "buried"):
            continue
        bed = next((sv for sv in seg_vars if isinstance(sv, Detritus) and sv.layer == "sediment"
                    and sv.type == bur.type), None)
        cv = content(bed, env) if bed is not None and bed.type == "refractory" else None
        if cv is not None and cv[0]:
            out[f"burial: {bur.name}"] = -daily_burial(bed, env) * cv[0] * cv[1]
    return out


def record_clamp(state_vars, y, env) -> None:
    """Before ``zero_negative_states``: the P the clamp is about to add."""
    ledger = getattr(env, "p_ledger", None)
    if ledger is None:
        return
    for sv, v in zip(state_vars, y):
        if v < 0:
            pv = p_content_and_volume(sv, env)
            if pv is not None:
                ledger["zero_clamp"] += -v * pv[0] * pv[1] * 1e-3


def record_l1_po4(env, old: float, new: float, volume: float) -> None:
    ledger = getattr(env, "p_ledger", None)
    if ledger is not None:
        ledger["l1_po4_set"] += (new - old) * volume * 1e-3


def note_inflow_excess(env, excess_mg_l_d: float) -> None:
    if getattr(env, "p_ledger", None) is not None:
        env.p_ledger_rate = excess_mg_l_d * env.seg_volume()        # g/d


def accept_step(env, h: float) -> None:
    ledger = getattr(env, "p_ledger", None)
    if ledger is not None:
        ledger["tp_inflow_clamp"] += env.p_ledger_rate * h * 1e-3
