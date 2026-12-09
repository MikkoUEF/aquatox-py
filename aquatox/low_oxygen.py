# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: animal.inc, State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Low-oxygen effects on animals (TAnimal.O2EffectFrac, animal.inc
:1808-1892; CLAUDE.md 5.79).

Each segment keeps the oxygen of the last four days, one value per
accepted step (TStates.PO2Concs, State.inc :3454-3474). For a daily-step
run the effect is evaluated over 24, 48 and 96 hours: the highest oxygen in
each window (the present value included) enters

    EffectPct = ((MaxO2 - 0.204 + 0.064 ln h) / (0.191 ln h + 0.392)
                 - (EffectConc + 0.007 EffectPct50)) / -0.007

clamped to 0-100, and the largest over the windows with enough history
counts. EffectConc is O2_EC50growth (feeding: IngestS x (1 - RedGrow)),
O2_EC50repro (invertebrate gamete loss) or O2_LethalConc at O2_LethalPct
(mortality x State).
"""
from __future__ import annotations

import bisect
import math
from typing import TYPE_CHECKING, List, Optional

from . import classify as _classify
from . import core as _core      # day_number; core imports this module too

if TYPE_CHECKING:  # pragma: no cover
    from .core import Environment

CALC_TIMES_H = (24.0, 48.0, 96.0)   # CALCTIMES[CALCSTART1Day..CALCSTOP]
GROWTH, REPRO, MORTALITY = "growth", "repro", "mortality"


def record(env: "Environment", day: float, oxygen: float) -> None:
    """UpdateO2Concs: newest first, nothing older than four days."""
    history = env.o2_history
    history.insert(0, (day, oxygen))
    while history and day - history[-1][0] > 4.0:
        history.pop()


def o2_windows(history: List[tuple], now: float, oxygen: float) -> tuple:
    """The part of O2EffectFrac that does not depend on the animal: for
    each window with enough history, ``(MaxO2 - 0.204 + 0.064 ln h) /
    (0.191 ln h + 0.392)``. ``history`` is newest first."""
    if not history:
        return ()
    times, values = zip(*history)
    neg_times = [-w for w in times]          # ascending
    out = []
    for i, hours in enumerate(CALC_TIMES_H):
        # Entries with passed - 0.001 <= hours/24, i.e. time >= now - hours/24 - 0.001.
        k = bisect.bisect_right(neg_times, -(now - hours / 24.0 - 0.001))
        if k == 0:
            continue
        if i > 0 and not (now - times[k - 1] > CALC_TIMES_H[i - 1] / 24.0):
            continue
        max_o2 = max(oxygen, max(values[:k]))
        log_h = math.log(hours)
        out.append((max_o2 - 0.204 + 0.064 * log_h) / (0.191 * log_h + 0.392))
    return tuple(out)


def effect_fraction(params, effect: str, history: List[tuple], now: float, oxygen: float,
                    windows: Optional[tuple] = None) -> float:
    """O2EffectFrac for a daily step, 0-1. ``history`` is newest first;
    ``windows`` is ``o2_windows(history, now, oxygen)`` when the caller has
    it already."""
    if effect == MORTALITY:
        conc = getattr(params, "o2_lethal_conc", None)
        pct = getattr(params, "o2_lethal_pct", None)
    else:
        conc = getattr(params, "o2_ec50_growth" if effect == GROWTH else "o2_ec50_repro", None)
        pct = 50.0
    if not conc or pct is None or pct > 99.9 or pct < 0.1 or not history:
        return 0.0
    if windows is None:
        windows = o2_windows(history, now, oxygen)
    intercept = conc + 0.007 * pct
    frac = 0.0
    for a in windows:
        pct_effect = (a - intercept) / -0.007
        pct_effect = min(max(pct_effect, 0.0), 100.0)
        frac = max(frac, pct_effect / 100.0)
    return frac


def _oxygen(state_vars) -> Optional[float]:
    return next(
        (sv.value for sv in state_vars
         if getattr(getattr(sv, "structure", None), "kind", None) == _classify.KIND_OXYGEN),
        None,
    )


def animal_effect(animal, effect: str, env: "Environment", t, state_vars) -> float:
    """``effect_fraction`` for an animal in the segment ``env``. Within a
    rate evaluation (``env.eval_cache``) the oxygen and its windows are
    found once for every animal (packet P1.2)."""
    params = getattr(animal, "params", None)
    if params is None:
        return 0.0
    ev = getattr(env, "eval_cache", None)
    if ev is None:
        oxygen = _oxygen(state_vars)
    else:
        key = ("o2", id(state_vars))
        if key in ev:
            oxygen = ev[key]
        else:
            oxygen = ev[key] = _oxygen(state_vars)
    if oxygen is None:
        return 0.0
    # LastO2CalcTime / LastO2Calc: once per animal, effect and TPresent.
    now = _core.day_number(t)
    cache = env.__dict__.setdefault("_o2_effect_cache", {})
    key = (animal.name, effect)
    hit = cache.get(key)
    if hit is not None and hit[0] == now:
        return hit[1]
    history = getattr(env, "o2_history", None) or []
    windows = None
    if ev is not None:
        wkey = ("o2_windows", now, oxygen)
        windows = ev.get(wkey)
        if windows is None:
            windows = ev[wkey] = o2_windows(history, now, oxygen)
    value = effect_fraction(params, effect, history, now, oxygen, windows)
    cache[key] = (now, value)
    return value
