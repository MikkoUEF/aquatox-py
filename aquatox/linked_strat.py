# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: linkedsegs.inc, Numerical.inc, plant.inc, reminerl.inc, State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Linked stratified segment pairs: an epilimnion segment and a hypolimnion
segment of a linked study, joined by feedback links (AQUATOX 3.2's way to
stratify a linked study; CLAUDE.md 5.86 says linked mode has no dynamic
stratification, and this is what replaces it).

``setup_stratification`` is TLinkedSegs.SetupStratification
(linkedsegs.inc :315-414): every segment with ``IsStrat`` looks over its
incoming and outgoing feedback links for a partner with ``IsStrat`` and the
opposite ``IsEpilimnion``; the pair gets ``Stratified``, ``VSeg``,
``EpiSegment``/``HypoSegment`` and ``ThermLink`` (the first qualifying
link) and ``ThermLink2`` (a second). A segment with ``IsStrat`` and no
partner is Windows' one error.

What the pair changes in the process code (Aquatox mode, from the source):

- the epilimnion's algal sinking and detritus settling are split, a share
  ``1 - AreaFrac(MaxEpiThick, ZMax)`` (``ThermoclArea / SurfArea`` without
  bathymetry) going to the hypolimnion segment's water (TPlant/
  TSuspendedDetr.Sedimentation, plant.inc :447-452, reminerl.inc
  :1779-1788), where it arrives as ``SinkToHypo x SegVol(epi) /
  SegVol(hypo)`` (TOrganism.SinkFromEp, TSuspendedDetr.DetrSinkFromEp,
  plant.inc :461-477, reminerl.inc :1794-1808);
- the thermocline area is the ThermLink's XSection, or the bathymetric
  one when that is 0 (TStates.ThermoclArea, State.inc :561-582);
- ``WellMixed``: the mean of the ThermLink(s)' water flows above 30 % of
  the pair's volume, once a day (State.inc :2609-2638); then both segments
  average the light climate over the pair (DepthTop 0, DepthBottom over
  both, extinction weighted by segment thickness; State.inc :2606,
  :2482-2510, plant.inc :893-956);
- the hypolimnion's light starts at ``MaxEpiThick`` below the surface, through
  the epilimnion's own extinction (plant.inc :843-930);
- ``MeanThick`` of each is its own ``SegVol / SurfArea`` (TVolume.
  DeltaVolume, State.inc :7342-7360);
- the bathymetric shape ``P_Shape`` is recomputed at the start of the run
  from the pair's summed ``ICZMean`` (TStates.ChangeData, State.inc
  :2972-2980, called by Integrate, Numerical.inc :429);
- the hypolimnion segment has no constant evaporation (TVolume.Evaporation,
  State.inc :7607);
- temperatures of the other segment come from the partner
  (TStates.GetTemperatures, State.inc :2672-2683).

Diffusion over the feedback links stays as for any linked study: only with
CharLength > 0 (TStateVariable.SegmentDiffusion).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Dict, List, Optional

if TYPE_CHECKING:  # pragma: no cover
    from .core import Environment
    from .linked import Link, LinkedStudy

#: TStates.WellMixed: the mean ThermLink flow above this share of the pair's volume.
WELL_MIXED_SHARE = 0.3


class StratificationSetupError(ValueError):
    """Windows' SetupStratification error (and the port's stricter checks)."""


@dataclass
class StratInfo:
    """One segment's side of a stratified pair (TStates.Stratified, VSeg,
    EpiSegment/HypoSegment, ThermLink, ThermLink2)."""
    seg_id: str
    vseg: str                         # "epi" | "hypo"
    partner: str
    therm_link: "Link"
    therm_link2: Optional["Link"] = None

    @property
    def therm_links(self) -> List["Link"]:
        return [lk for lk in (self.therm_link, self.therm_link2) if lk is not None]


def _flag(text: str, key: str) -> Optional[bool]:
    m = re.search(r'^\s*"%s":\s*(TRUE|FALSE)' % re.escape(key), text, re.M | re.I)
    return None if m is None else m.group(1).upper() == "TRUE"


def strat_flags(study: "LinkedStudy") -> Dict[str, tuple]:
    """(IsStrat, IsEpilimnion) of every segment, from its own block (TStates
    fields stored per segment)."""
    out = {}
    for seg_id, seg in study.segments.items():
        out[seg_id] = (bool(_flag(seg.text, "IsStrat")), _flag(seg.text, "IsEpilimnion") is not False)
    return out


def setup_stratification(study: "LinkedStudy") -> Dict[str, StratInfo]:
    """TLinkedSegs.SetupStratification over the study's segments in file
    order. Returns the stratified segments' StratInfo (others are not
    stratified). Raises StratificationSetupError with Windows' message for a
    segment with IsStrat and no partner; and, stricter than Windows (which
    silently keeps the last), when a segment finds partners in two different
    segments."""
    flags = strat_flags(study)
    order = list(study.segments)
    fb_in = {s: [lk for lk in study.links if lk.is_feedback and lk.to_id == s] for s in order}
    fb_out = {s: [lk for lk in study.links if lk.is_feedback and lk.from_id == s] for s in order}
    # TStates fields as SetupStratification leaves them; reset when the loop reaches a segment.
    stratified: Dict[str, bool] = {s: False for s in order}
    vseg: Dict[str, str] = {s: "epi" for s in order}
    link1: Dict[str, object] = {s: None for s in order}
    link2: Dict[str, object] = {s: None for s in order}
    partner_of: Dict[str, str] = {}
    partners_seen: Dict[str, set] = {}
    errors: List[str] = []

    def verify(me: str, other: str, lk) -> bool:
        # Verify_Potential_Partner
        if other not in flags:
            return False
        o_strat, o_epi = flags[other]
        m_epi = flags[me][1]
        if not o_strat or o_epi == m_epi:
            return False
        stratified[me] = stratified[other] = True
        if link1[me] is None:
            link1[me] = lk
            link1[other] = lk
        else:
            link2[me] = lk
            link2[other] = lk
        if m_epi:
            vseg[me], vseg[other] = "epi", "hypo"
        else:
            vseg[me], vseg[other] = "hypo", "epi"
        partner_of[me], partner_of[other] = other, me
        partners_seen.setdefault(me, set()).add(other)
        partners_seen.setdefault(other, set()).add(me)
        return True

    for seg in order:
        vseg[seg] = "epi"
        stratified[seg] = False
        link1[seg] = link2[seg] = None
        is_strat, is_epi = flags[seg]
        if not is_strat:
            continue
        found = False
        for lk in fb_in[seg]:
            if verify(seg, lk.from_id, lk):
                found = True
        for lk in fb_out[seg]:
            if verify(seg, lk.to_id, lk):
                found = True
        if not found:
            this = "Epilimnion" if is_epi else "Hypolimnion"
            other = "Hypolimnion" if is_epi else "Epilimnion"
            errors.append(f"Error:  Segment {seg} ({this} Segment) is not linked to {other} segment.")
    for seg, seen in partners_seen.items():
        if len(seen) > 1:
            errors.append(f"Segment {seg} is linked to more than one {'Hypolimnion' if flags[seg][1] else 'Epilimnion'} "
                          f"segment ({', '.join(sorted(seen))}); Windows AQUATOX does not check this and keeps the "
                          f"last one found, the port refuses it.")
    if errors:
        raise StratificationSetupError("\n".join(errors))
    out = {}
    for seg in order:
        if stratified[seg]:
            out[seg] = StratInfo(seg, vseg[seg], partner_of[seg], link1[seg], link2[seg])
    return out


def attach(envs: Dict[str, "Environment"], pairs: Dict[str, StratInfo]) -> None:
    """Give each paired segment's Environment its side of the pair, and the
    run-time P_Shape of TStates.ChangeData (the pair's summed ICZMean)."""
    for seg_id, info in pairs.items():
        env = envs.get(seg_id)
        partner = envs.get(info.partner)
        if env is None or partner is None:
            continue
        env.link_vseg = info.vseg
        env.link_partner = partner
        env.therm_links = info.therm_links
        env.well_mixed_day = None
        env.well_mixed_value = False
    for seg_id, info in pairs.items():
        env = envs.get(seg_id)
        partner = envs.get(info.partner)
        if env is None or partner is None:
            continue
        # TAQTSite.ChangeData(ZM): P_Shape = 6 ZM / ZMax - 3 within [-1, 1],
        # with bathymetry only; ZM = ICZMean of both segments.
        if env.use_bathymetry and env.depth_max:
            zm = (env.depth_mean or 0.0) + (partner.depth_mean or 0.0)
            env.shape_parameter = max(-1.0, min(1.0, 6.0 * zm / env.depth_max - 3.0))


def sink_arrivals(epi_env: "Environment", hyp_env: "Environment") -> Dict[str, float]:
    """SinkFromEp / DetrSinkFromEp in the hypolimnion segment, g/m3/d by state
    name: the epilimnion's SinkToHypo of this evaluation x SegVol(epi) /
    SegVol(hypo)."""
    v_hyp = hyp_env.seg_volume()
    if v_hyp <= 0:
        return {}
    factor = epi_env.seg_volume() / v_hyp
    return {name: rate * factor for name, rate in (epi_env.sink_to_hypo or {}).items() if rate}


def vertical_exchange(e_env: "Environment", h_env: "Environment", e_states, h_states):
    """The pair's exchange terms that are not link flows, g/m3/d by state
    name, as (epilimnion rates, hypolimnion rates):

    - TPlant.Floating (plant.inc :482-500): every surface-floating
      phytoplankton of the hypolimnion segment rises, ``-State`` there and
      ``State x SegVol(hyp) / SegVol(epi)`` in the epilimnion segment;
    - TStateVariable.StratMigration (State.inc :6691-6758) for fish and
      nekton invertebrates: while WellMixed, fish move to equal g/m2 between
      the segments; otherwise when the hypolimnion's oxygen is at or below
      the animal's O2_EC50growth all of it leaves the hypolimnion for the
      epilimnion (the salinity branch needs salinity, which a lake has not).
    """
    from . import hypolimnion as _h
    from . import classify as _c
    v_e, v_h = e_env.seg_volume(), h_env.seg_volume()
    epi_rates: Dict[str, float] = {}
    hyp_rates: Dict[str, float] = {}
    if v_e <= 0 or v_h <= 0:
        return epi_rates, hyp_rates
    hyp_by_name = {sv.name: sv for sv in h_states}
    oxygen_h = next((sv for sv in h_states if _h._kind(sv) == _c.KIND_OXYGEN), None)
    well_mixed = e_env.well_mixed()

    def add(rates, name, value):
        if value:
            rates[name] = rates.get(name, 0.0) + value

    for epi in e_states:
        hyp = hyp_by_name.get(epi.name)
        if hyp is None:
            continue
        if _h.is_floating(epi):
            add(hyp_rates, hyp.name, -hyp.value)
            add(epi_rates, epi.name, hyp.value * v_h / v_e)
            continue
        if not _h.migrates(epi):
            continue
        from .state import is_fish
        if is_fish(epi) and well_mixed:
            # Migr_gm2 = mean of the two g/m2 - this segment's g/m2, per segment
            here_e = epi.value / e_env.area * v_e if e_env.area else 0.0
            here_h = hyp.value / h_env.area * v_h if h_env.area else 0.0
            mean = (here_e + here_h) / 2.0
            if e_env.area:
                add(epi_rates, epi.name, (mean - here_e) * e_env.area / v_e)
            if h_env.area:
                add(hyp_rates, hyp.name, (mean - here_h) * h_env.area / v_h)
            continue
        limit = getattr(epi.params, "o2_ec50_growth", None)
        if oxygen_h is not None and limit is not None and oxygen_h.value <= limit:
            add(hyp_rates, hyp.name, -hyp.value)
            add(epi_rates, epi.name, hyp.value * v_h / v_e)
    return epi_rates, hyp_rates
