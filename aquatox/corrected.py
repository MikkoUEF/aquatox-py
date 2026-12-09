# aquatox/corrected.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: reminerl.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Corrected mode's nutrient rules (packet H13, CLAUDE.md 5.102).

AQUATOX keeps every compartment at a fixed N:organic and P:organic ratio and
takes the difference from the water whenever matter moves into a richer
compartment (``nutrient_cycling.biota_rates``, ``state._detrital_nutrient_flux``;
5.99). In Corrected mode no process may do that: a deficit is resolved by
limiting the flux or by routing the matter to a poorer compartment. Real
uptake -- algal assimilation and the microbial immobilisation of colonization
-- stays, limited by what the water holds (``availability_guard``).

- ``consumer_balance`` (H13.2): an animal keeps its body ratio by assimilating
  no more organic matter than its assimilated N and P can build; the rest is
  egested, and its faeces carry no more N and P than are left.
- ``route`` (H13.2, the other organism terms): mortality, excretion, animal
  respiration, gamete loss and sinking go to labile detritus only as far as
  the organism's own N and P cover it; the rest to the refractory pool of the
  same phase.
- ``colonization_limit`` (H13.3): the manual's nitrogen limitation of
  colonization (eq. 158-159), and the same form for phosphorus.
- ``availability_guard`` (H13.4): within a rate evaluation, the uptake of
  dissolved P, ammonia and nitrate is scaled down so the step cannot take
  more than is there.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

NUTRIENTS = ("N", "P")


def consumer_balance(consumed: float, assimilated: float, eaten: Mapping[str, float],
                     assimilated_nutrient: Mapping[str, float], body: Mapping[str, Optional[float]],
                     faeces: str, labile: Mapping[str, float], refractory: Mapping[str, float],
                     labile_share: float) -> Tuple[float, float, float, Dict[str, float]]:
    """One predator's consumption in a rate evaluation, kept stoichiometric.

    ``consumed`` C and ``assimilated`` A (organic matter, g/m3/d, A = sum of
    each prey's C_i x a_i less the toxicant's extra egestion), ``eaten`` the N
    and P in the food (sum C_i x r_i), ``assimilated_nutrient`` E the N and P
    in the assimilated food (sum C_i x a_i x r_i, food-specific), ``body`` the
    animal's N2Org / P2Org. Faeces go to ``faeces`` "sediment" (the fixed-ratio
    sedimented labile and refractory detritus, ``labile`` / ``refractory``
    their N and P ratios; AQUATOX's labile share ``labile_share``,
    Def2SedLabDetr), "diagenesis" (the bed's POC/PON/POP, which take any
    composition) or "none".

    Returns (A', D', x, F): the organic matter assimilated and egested, the
    labile share of the faeces and the N and P they carry (g/m3/d). Then
    ``eaten - A' x body - F`` >= 0 is released to the water and nothing is
    taken from it.

    The rule (Sterner & Elser 2002, consumer homeostasis): A' = min(A, E/r)
    over N and P; the organic matter not assimilated goes to egestion. Into
    the fixed-ratio sediment pools the faeces' labile share is lowered from
    ``labile_share`` until their N and P are covered by what is left; if
    even all-refractory faeces are not covered, A' is lowered further. Into
    the diagenesis bed the faeces carry labile detritus' ratio as in AQUATOX
    (``diagenesis.deposition``) when that much is left, else all that is
    left. AQUATOX instead keeps A and books the faeces at the detritus'
    ratio, taking ``(C - D) x r - eaten + D x r_faeces`` from the water
    (reminerl.inc CalcAnimPredn :567-598, NutrRelDefecation :947-980)."""
    rs = {n: body.get(n) for n in NUTRIENTS if body.get(n)}
    a1 = max(0.0, assimilated)
    for n, r in rs.items():
        a1 = min(a1, max(0.0, assimilated_nutrient.get(n, 0.0)) / r)
    if faeces == "sediment":
        x = _faeces_labile_share(consumed, a1, eaten, rs, labile, refractory, labile_share)
        if x is None:
            # even refractory faeces are not covered: assimilate less
            for n, r in rs.items():
                if r > refractory[n]:
                    a1 = min(a1, max(0.0, (eaten.get(n, 0.0) - consumed * refractory[n]) / (r - refractory[n])))
            x = _faeces_labile_share(consumed, a1, eaten, rs, labile, refractory, labile_share) or 0.0
        egested = consumed - a1
        f = {n: egested * (x * labile[n] + (1.0 - x) * refractory[n]) for n in NUTRIENTS}
        return a1, egested, x, f
    egested = consumed - a1
    left = {n: max(0.0, eaten.get(n, 0.0) - a1 * rs.get(n, 0.0)) for n in NUTRIENTS}
    if faeces == "diagenesis":
        return a1, egested, labile_share, {n: min(egested * labile[n], left[n]) for n in NUTRIENTS}
    return a1, egested, labile_share, left


def _faeces_labile_share(consumed, a1, eaten, rs, labile, refractory, x0) -> Optional[float]:
    """The largest labile share <= x0 whose faeces' N and P are covered by
    what the predator does not keep; None if not even 0 is."""
    egested = consumed - a1
    x = x0
    if egested <= 0:
        return x
    for n in NUTRIENTS:
        left = eaten.get(n, 0.0) - a1 * rs.get(n, 0.0)
        need_refr = egested * refractory[n]
        if left < need_refr * (1.0 - 1e-12):
            return None
        span = labile[n] - refractory[n]
        if span > 0:
            x = min(x, (left / egested - refractory[n]) / span)
    return max(0.0, min(x, x0))


def _partner(key):
    """The refractory pool a labile one's share moves to: the same phase in
    the water column, the sedimented refractory pool in the bed."""
    if isinstance(key, tuple):
        return ("refractory", key[1]) if key[0] == "labile" else None
    return "refractory" if key == "labile" else None


def route(fractions: Mapping, pools: Mapping, source: Mapping[str, Optional[float]],
          ratio_of) -> Dict:
    """``fractions`` (destination key -> share, AQUATOX's Mort_To_Detr,
    Excr_To_Diss_Detr, PlantSink_To_Detr or the gamete's SuspLabDetr) for
    matter of ``source`` N and P ratios, routed so the destinations hold no
    more N or P than it carries: each labile share is scaled by one common
    factor s in [0, 1] and the rest goes to the refractory pool of the same
    phase (``pools`` holds the compartments present, ``ratio_of(pool,
    nutrient)`` their ratios). s = 1 (AQUATOX's split) when that is covered.
    If not even s = 0 is, s = 0 and the remaining difference is left to the
    availability guard (never seen in the four studies, CLAUDE.md 5.102)."""
    fixed = {n: 0.0 for n in NUTRIENTS}
    movable = {n: 0.0 for n in NUTRIENTS}
    moves = []
    for key, share in fractions.items():
        if key not in pools or not share:
            continue
        partner = _partner(key)
        if partner is not None and partner in pools:
            moves.append((key, partner, share))
            for n in NUTRIENTS:
                r_lab = ratio_of(pools[key], n) or 0.0
                r_refr = ratio_of(pools[partner], n) or 0.0
                fixed[n] += share * r_refr
                movable[n] += share * (r_lab - r_refr)
        else:
            for n in NUTRIENTS:
                fixed[n] += share * (ratio_of(pools[key], n) or 0.0)
    s = 1.0
    for n in NUTRIENTS:
        r = source.get(n)
        if r is None:
            continue
        if fixed[n] + movable[n] > r and movable[n] > 0:
            s = min(s, (r - fixed[n]) / movable[n])
    if s >= 1.0 or not moves:
        return dict(fractions)
    s = max(0.0, s)
    out = dict(fractions)
    for key, partner, share in moves:
        out[key] = share * s
        out[partner] = out.get(partner, 0.0) + share * (1.0 - s)
    return out


#: Half-saturation of phosphorus for colonization, mg/L. Neither the manual
#: nor the 3.2 source has one (the source's only colonization limitation is
#: the commented-out nitrogen one, reminerl.inc :514-542); packet H13.3's
#: library-free default, not a fitted or literature value.
KP_COLONIZATION = 0.005


def colonization_limit(ammonia: float, nitrate: float, phosphate: Optional[float]) -> float:
    """H13.3: the nutrient limitation of colonization, min(NLimit, PLimit).

    NLimit is the manual's eq. 158-159 (printed p. 159), N = NH4 + NO3 with
    MinN 0.1 and HalfSatN 0.15 g/m3 -- the constants the source still
    declares (reminerl.inc :516-517) beside the commented-out ``If N > MinN
    then NLimit := (N - MinN)/(N - MinN + HalfSatN)`` (:539-542; AQUATOX
    uses NLimit = 1, CLAUDE.md 5.48). PLimit = P / (P + KP_COLONIZATION).
    Colonization takes ``(P2OrgLab - P2Org_Refr) x Colonization`` of P from
    the water, so without a P term it runs on at zero phosphate (lake B
    7's largest draw, CLAUDE.md 5.102)."""
    n_limit = _remin.nitrogen_limitation(ammonia, nitrate)
    if phosphate is None:
        return n_limit
    p = max(0.0, phosphate)
    return min(n_limit, p / (p + KP_COLONIZATION))


def availability_guard(seg_vars, env, rates, h: Optional[float], uptake) -> Dict[str, float]:
    """H13.4: the uptake of dissolved P, ammonia and nitrate in one rate
    evaluation scaled so a step of ``h`` days cannot take more than there is.

    For each of the three compartments, U is its uptake (algal assimilation,
    ``uptake`` from ``nutrient_cycling.biota_rates``; the N and P that
    colonization immobilises) and R its whole derivative. When
    ``S + h x R < 0`` the uptake is scaled by f = (S/h + R + U) / U (0 at the
    least), so the step's removal is at most what is there plus what comes
    in. Ammonia and nitrate are one N supply (packet K7A): what a process
    cannot take from a short ammonia pool it takes from nitrate as far as
    nitrate has room, and a process drawing on several compartments (an alga
    on PO4, NH4 and NO3; colonization on PO4 and NH4) is scaled by the share
    of its N, or of its P, that it gets, whichever is smaller, so every
    removal scales together. The scaled-away part is undone
    consistently -- the alga's photosynthesis with its O2 and CO2, the
    colonization's refractory -> labile transfer -- so nothing is created.
    ``rates`` (a list over ``seg_vars``) is changed in place; returns the
    changes by state name (the audit's "availability guard" term).

    The 3.2 source had such a guard on phosphate and commented it out
    (reminerl.inc :2808-2810, ``If (State < VSmall) and (inputs < VSmall)
    then dB := 0``; CLAUDE.md 5.99); this one keeps the inputs and limits
    only the uptake."""
    if not h or h <= 0:
        return {}
    index = {sv.name: i for i, sv in enumerate(seg_vars)}
    pools = {}
    for kind, key in ((_classify.KIND_PHOSPHORUS, "P"), (_classify.KIND_AMMONIA, "NH4"),
                      (_classify.KIND_NITRATE, "NO3")):
        sv = next((s for s in seg_vars if getattr(getattr(s, "structure", None), "kind", None) == kind), None)
        if sv is not None:
            pools[key] = sv
    if not pools:
        return {}
    colonization = []
    for sv in seg_vars:
        if not isinstance(sv, _state.Detritus) or sv.type != "refractory" or sv.layer == "buried":
            continue
        target = sv.colonization_target(seg_vars)
        if target is None:
            continue
        col = sv.colonization(seg_vars, env)
        if col <= 0:
            continue
        draw = {}
        for n, key in (("P", "P"), ("N", "NH4")):
            r, rt = _state._nutrient_to_organic(sv, env, n), _state._nutrient_to_organic(target, env, n)
            if r is not None and rt is not None:
                draw[key] = col * (rt - r)
        colonization.append((sv, target, col, draw))
    demand = {key: 0.0 for key in pools}
    for _, photo, up in uptake:
        for key, x in up.items():
            if key in demand and x > 0:
                demand[key] += x
    for _, _, _, draw in colonization:
        for key, x in draw.items():
            if key in demand and x > 0:
                demand[key] += x
    factor = {}
    for key, sv in pools.items():
        u = demand[key]
        r = rates[index[sv.name]]
        s = max(sv.value, 0.0)
        if u <= 0 or s + h * r >= 0:
            factor[key] = 1.0
        else:
            factor[key] = min(1.0, max(0.0, (s / h + r + u) / u))
    if all(f >= 1.0 for f in factor.values()):
        return {}
    changes: Dict[str, float] = {}

    def add(sv, x):
        if sv is not None and x:
            rates[index[sv.name]] += x
            changes[sv.name] = changes.get(sv.name, 0.0) + x

    # Packet K7A: ammonia and nitrate are one N supply. What a process cannot
    # take from a short ammonia pool it takes from nitrate, as far as nitrate
    # has room in this step (S/h + R, R already net of its own uptake); a
    # process is then limited by the share of its N and P it gets, not by the
    # smallest pool factor -- before, an alga drawing a trace of ammonia lost
    # its whole photosynthesis while nitrate was plentiful.
    f_nh4 = factor.get("NH4", 1.0)
    shift_share = 0.0
    if f_nh4 < 1.0 and "NO3" in pools and factor.get("NO3", 1.0) >= 1.0:
        unmet = sum((1.0 - f_nh4) * up.get("NH4", 0.0) for _, _, up in uptake if up.get("NH4", 0.0) > 0)
        unmet += sum((1.0 - f_nh4) * d.get("NH4", 0.0) for _, _, _, d in colonization if d.get("NH4", 0.0) > 0)
        no3 = pools["NO3"]
        room = max(0.0, max(no3.value, 0.0) / h + rates[index[no3.name]])
        if unmet > 0:
            shift_share = min(1.0, room / unmet)

    def settle(up):
        """(g, {pool key: uptake returned to it}) for one process's ``up``."""
        x_p = up.get("P", 0.0) if "P" in factor else 0.0
        x_a = max(up.get("NH4", 0.0), 0.0) if "NH4" in factor else 0.0
        x_n = max(up.get("NO3", 0.0), 0.0) if "NO3" in factor else 0.0
        g_p = factor["P"] if x_p > 0 else 1.0
        need_n = x_a + x_n
        take_a = factor.get("NH4", 1.0) * x_a
        shifted = (1.0 - factor.get("NH4", 1.0)) * x_a * shift_share
        take_n = factor.get("NO3", 1.0) * x_n
        g_n = (take_a + shifted + take_n) / need_n if need_n > 0 else 1.0
        g = min(1.0, g_p, g_n)
        back = {}
        if x_p > 0:
            back["P"] = (1.0 - g) * x_p
        if need_n > 0:
            scale = g / g_n if g_n > 0 else 0.0
            back["NH4"] = x_a - take_a * scale
            back["NO3"] = x_n - (take_n + shifted) * scale
        return g, back

    oxygen = next((s for s in seg_vars if getattr(getattr(s, "structure", None), "kind", None)
                   == _classify.KIND_OXYGEN), None)
    co2 = next((s for s in seg_vars if getattr(getattr(s, "structure", None), "kind", None)
                == _classify.KIND_CO2), None)
    ph = _state._find_driver_value(seg_vars, "ph")
    nitrogen = sum(sv.value for k, sv in pools.items() if k != "P")
    losses = getattr(env, "organism_losses", None) or {}
    for plant, photo, up in uptake:
        if photo <= 0:
            continue
        g, back = settle(up)
        for key, x in back.items():
            add(pools.get(key), x)
        if g >= 1.0:
            continue
        cut = (1.0 - g) * photo
        add(plant, -cut)
        add(oxygen, -_oxygen.O2_PHOTO * cut)
        if co2 is not None and nitrogen > 0 and _oxygen._assimilates_co2(plant, ph):
            add(co2, _oxygen.UPTAKE_CO2 * cut)
        rec = losses.get(plant.name)
        if rec is not None:
            rec["photosynthesis"] = g * photo
    for sv, target, col, draw in colonization:
        g, back = settle({k: x for k, x in draw.items() if x > 0})
        for key, x in back.items():
            add(pools.get(key), x)
        if g >= 1.0:
            continue
        cut = (1.0 - g) * col
        add(sv, cut)
        add(target, -cut)
    return changes


from . import remineralization as _remin  # noqa: E402
from . import classify as _classify  # noqa: E402
from . import oxygen as _oxygen  # noqa: E402
from . import state as _state  # noqa: E402
