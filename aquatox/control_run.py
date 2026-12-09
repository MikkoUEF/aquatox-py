# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: AQSTUDY.inc, global.pas.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Control-run emulation (packet MW1, CLAUDE.md 5.122).

A Windows AQUATOX study holds two runs: the *perturbed* run (the study as
written) and the *control* run. Before the control run
``TAQUATOXSegment.SetupControlRun`` (AQSTUDY.inc, 3.2 source ~l. 395-575)
changes the study as its ``Control_Opt_Rec`` says, runs it and restores it.
Its four sub-records (global.pas ``Control_Opt_SubRec``) apply to:

    Nutrient  Ammonia, Nitrate, Phosphate (not CO2, not oxygen)
    Detritus  SedmRefrDetr .. SuspLabDetr, and the detrital input record
              (``TDissRefrDetr.InputRecord``); not buried detritus
    Sediment  Sand .. NonCohesives2: sand, silt, clay, TSS, the diagenesis
              variables, cohesives and non-cohesives
    Tox       the water-column toxicants H2OTox1..20

and, for each such state variable:

    OmitInflow    inflow ConstLoad 0, UseConstant TRUE (the series is not read)
    SetMult       MultLdg 1, and Alt_MultLdg 1 where the variable has
                  alternative loadings (global.pas ``Has_Alt_Loadings``)
    ZeroInitCond  initial condition 0
    OmitPS/DP/NPS that alternative slot's Alt_ConstLoad 0, Alt_UseConstant
                  TRUE, where the variable has alternative loadings

Organisms are not in the options: their loadings and multipliers stay as
the study has them. Neither are the climate drivers, the water volume, CO2
and oxygen.

Not emulated, and refused (``ControlRunError``): toxicants carried by
organisms, detritus or sediment (Windows decides them by ``OmitTox``/
``OmitBuried``, which the text export does not write), linked studies,
sand/silt/clay solids, and Sediment.ZeroInitCond where the study has solids
or diagenesis variables. TSS is a driver in the port: Sediment.SetMult and
OmitInflow act on it (``_apply_tss``); it has no alternative loadings.

The port's own load scaling (``LoadingSlot.scale``: scenario drivers,
``scale_p_load``) is not a MultLdg and is kept, as a scaling baked into the
file's values would be in Windows.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from . import loadings as _loadings

CATEGORIES = ("Tox", "Nutrient", "Sediment", "Detritus")
FLAGS = ("ZeroInitCond", "OmitInflow", "OmitPS", "OmitDP", "OmitNPS", "SetMult")
_ALT_FLAG = {_loadings.SLOT_POINT_SOURCE: "OmitPS", _loadings.SLOT_DIRECT_PRECIP: "OmitDP",
             _loadings.SLOT_NONPOINT_SOURCE: "OmitNPS"}
_ALT_SLOTS = tuple(_ALT_FLAG)

_RECORD_RE = re.compile(r'"Control_Opt_Rec":\s*\{(.*?)\}', re.DOTALL)
_FLAG_RE = re.compile(r'"(Tox|Nutrient|Sediment|Detritus)\.(\w+)":\s*(TRUE|FALSE)')


class ControlRunError(ValueError):
    """The study's control run cannot be emulated."""


@dataclass(frozen=True)
class ControlOptions:
    """``Control_Opt_Rec`` as the file writes it: category -> flag -> bool."""

    flags: Dict[str, Dict[str, bool]]

    def get(self, category: str, flag: str) -> bool:
        return self.flags[category][flag]

    def lines(self) -> List[str]:
        """The options that are set, e.g. "Nutrient: OmitPS OmitDP SetMult"."""
        out = []
        for cat in CATEGORIES:
            on = [f for f in FLAGS if self.flags[cat][f]]
            out.append(f"{cat}: {' '.join(on) if on else '(nothing)'}")
        return out


def parse(text: str) -> Optional[ControlOptions]:
    """The file's ``Control_Opt_Rec``, or None when it has none. A record
    that lacks one of the 24 flags is refused: no default is assumed."""
    m = _RECORD_RE.search(text)
    if m is None:
        return None
    flags: Dict[str, Dict[str, bool]] = {c: {} for c in CATEGORIES}
    for cat, name, value in _FLAG_RE.findall(m.group(1)):
        flags[cat][name] = value == "TRUE"
    missing = [f"{c}.{f}" for c in CATEGORIES for f in FLAGS if f not in flags[c]]
    if missing:
        raise ControlRunError(f"Control_Opt_Rec lacks {', '.join(missing)}")
    return ControlOptions(flags)


def read(path) -> ControlOptions:
    """``parse`` of a study file; refuses a file without the record."""
    with open(path, encoding="latin-1") as f:
        text = f.read()
    opts = parse(text)
    if opts is None:
        raise ControlRunError(f"{path}: no Control_Opt_Rec, so no control run to emulate")
    return opts


# ---------------------------------------------------------------------------
# Which state variables, and with alternative loadings or not
# ---------------------------------------------------------------------------

def category(sv) -> Optional[str]:
    """The ``Control_Opt_Rec`` sub-record that governs ``sv``, or None
    (organisms, CO2, oxygen, drivers, the volume, buried detritus, and the
    sediment-category variables the port does not load: TSS, which is a
    driver here (``_apply_tss``), the diagenesis layers and the bed)."""
    from . import state as _st
    if isinstance(sv, (_st.Ammonia, _st.Nitrate, _st.Phosphorus)):
        return "Nutrient"
    if isinstance(sv, _st.Detritus):
        return None if sv.layer == "buried" else "Detritus"
    if isinstance(sv, _st.Toxicant) and sv.is_dissolved:
        return "Tox"
    return None


def has_alt_loadings(sv) -> bool:
    """global.pas ``Has_Alt_Loadings`` for the variables ``category`` names:
    nutrients, water-column detritus (DissRefrDetr..SuspLabDetr), water
    toxicants; not sedimented detritus."""
    from . import state as _st
    if isinstance(sv, _st.Detritus):
        return sv.layer == "water"
    return category(sv) is not None


def _refusals(sim, opts: "ControlOptions") -> List[str]:
    from . import state as _st
    out = []
    if getattr(sim, "linked_run", None) is not None:
        out.append("a linked study")
    carried = [sv.name for sv in sim.state_vars if isinstance(sv, _st.Toxicant) and not sv.is_dissolved]
    if carried:
        out.append(f"toxicants carried by organisms, detritus or sediment ({len(carried)}, e.g. {carried[0]!r}): "
                   "Windows decides them by OmitTox/OmitBuried, which the text export does not write")
    if sim.env.inorganic_solids_mode == "sand_silt_clay":
        out.append("sand/silt/clay solids (Sediment options on those records)")
    if opts.get("Sediment", "ZeroInitCond") and any(
            isinstance(sv, (_st.InorganicSolids, _st.SedimentBed)) or getattr(sv, "name", "").startswith(("L1 ", "L2 "))
            for sv in sim.state_vars):
        out.append("Sediment.ZeroInitCond with solids or diagenesis variables")
    return out


# ---------------------------------------------------------------------------
# Applying it
# ---------------------------------------------------------------------------

def _omit(slot) -> bool:
    """ConstLoad 0, UseConstant TRUE. Whether that changes the load."""
    changed = slot.has_series or bool(slot.const_load)
    slot.const_load, slot.use_constant = 0.0, True
    return changed


def _set_mult(slot) -> bool:
    changed = slot.multiplier != 1.0
    slot.mult_ldg = 1.0
    return changed


def _apply_record(rec, cat: str, opts: ControlOptions, alt: bool, who: str, notes: List[str]) -> None:
    if rec is None:
        return
    if opts.get(cat, "OmitInflow") and _omit(rec.inflow):
        notes.append(f"{who}: inflow load set to 0 ({cat}.OmitInflow)")
    if opts.get(cat, "SetMult"):
        slots = [rec.inflow] + ([rec.slot(s) for s in _ALT_SLOTS] if alt else [])
        for sl in slots:
            old = sl.multiplier
            if _set_mult(sl):
                notes.append(f"{who}: {sl.slot} MultLdg {old:g} -> 1 ({cat}.SetMult)")
    if alt:
        for s in _ALT_SLOTS:
            flag = _ALT_FLAG[s]
            if opts.get(cat, flag) and _omit(rec.slot(s)):
                notes.append(f"{who}: {s} load set to 0 ({cat}.{flag})")


def apply(sim, opts: ControlOptions) -> List[str]:
    """Change ``sim`` (built, not yet run) as Windows' control-run setup
    does; one line per change that alters what the model reads. Refuses
    linked studies and carrier toxicants (see the module docstring)."""
    refused = _refusals(sim, opts)
    if refused:
        raise ControlRunError("control run not emulated for " + "; ".join(refused))
    notes: List[str] = []
    env = sim.env
    for sv in sim.state_vars:
        cat = category(sv)
        if cat is None:
            continue
        # A detritus compartment's own LoadingsRecord is set too, as Windows
        # does, but neither Windows nor the port reads it (the water-column
        # loads come from the detrital input, CLAUDE.md 5.48): no note.
        own = notes if category(sv) != "Detritus" else []
        _apply_record(getattr(sv, "loadings", None), cat, opts, has_alt_loadings(sv), sv.name, own)
        if opts.get(cat, "ZeroInitCond") and getattr(sv, "value", 0.0):
            sv.value = 0.0
            if hasattr(sv, "initial_condition"):
                sv.initial_condition = 0.0
            notes.append(f"{sv.name}: initial condition set to 0 ({cat}.ZeroInitCond)")
    # the detrital input (TDissRefrDetr.InputRecord.Load): the record the
    # port reads for every water-column detritus load (CLAUDE.md 5.48)
    di = getattr(env, "detrital_input", None)
    if di is not None:
        _apply_record(di.load, "Detritus", opts, True, "detrital input", notes)
    _apply_tss(env, opts, notes)
    sim.control_run = True
    return notes


def _apply_tss(env, opts: ControlOptions, notes: List[str]) -> None:
    """TSS is a driver in the port (``Environment.get_tss``): SetMult is its
    ``driver_mult``, OmitInflow a constant 0. TSS has no alternative
    loadings (``Has_Alt_Loadings``)."""
    if env.tss_forcing_mode == "none":
        return
    if opts.get("Sediment", "SetMult") and env.driver_mult.get("TSS", 1.0) != 1.0:
        notes.append(f"TSS: MultLdg {env.driver_mult['TSS']:g} -> 1 (Sediment.SetMult)")
        env.driver_mult.pop("TSS")
    if opts.get("Sediment", "OmitInflow"):
        env.tss_forcing_mode, env.tss_constant = "constant", 0.0
        notes.append("TSS: load set to 0 (Sediment.OmitInflow)")


# ---------------------------------------------------------------------------
# Comparing with Windows results (packet MW1 step 3)
# ---------------------------------------------------------------------------

def changes(path) -> List[str]:
    """What the control run of the study at ``path`` changes in what the
    model reads (``apply``'s lines on a fresh template); empty when it
    changes nothing, so control and perturbed runs are the same run. A
    study the emulation refuses gives one line saying so."""
    from .evaluator import load_study
    try:
        st = load_study(path)
        if st.linked:
            return ["(a linked study: what its control run changes is not worked out)"]
        return apply(st.template(), read(st.path))
    except ControlRunError as exc:
        return [f"(cannot tell: {exc})"]


def comparison_warnings(port_control_run: bool, reference_kind: Optional[str], reference_path,
                        period_warnings: Optional[List[str]] = None) -> List[str]:
    """Warnings for a port run compared with a stored Windows run: a run of
    the study as written against Windows' control run (or the reverse) when
    the study's ``Control_Opt_Rec`` changes anything the study uses, and the
    file's several runs of one period (``period_warnings``)."""
    out = list(period_warnings or [])
    if reference_kind == "control" and not port_control_run:
        diff = changes(reference_path)
        if diff:
            out.append("the Windows reference is the CONTROL run, but the port ran the study as written; "
                       f"the control run changes {len(diff)} thing(s) this study uses: " + "; ".join(diff[:6])
                       + ("; ..." if len(diff) > 6 else "")
                       + ". Run the port with --control-run, or compare with --reference-run perturbed.")
    elif reference_kind == "perturbed" and port_control_run:
        diff = changes(reference_path)
        if diff:
            out.append("the Windows reference is the PERTURBED run (the study as written), but the port ran "
                       f"the control run, which changes: " + "; ".join(diff[:6])
                       + ("; ..." if len(diff) > 6 else "") + ".")
    elif reference_kind is None:
        out.append("the Windows reference's kind (control or perturbed) is unknown: the file's layout names "
                   "no result slot")
    return out
