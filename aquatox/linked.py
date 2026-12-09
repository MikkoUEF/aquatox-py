# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: segment.inc, State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Linked (multi-segment) AQUATOX studies (manual 3.8, printed pp. 62-65;
docs/recipe_phase_I_linked.md, packet I1).

A linked export opens with ``--- LINKED AQUATOX SIMULATION: TEXT BASED I/O
FILE ---``. Its first ``TAQUATOXSegment`` block is the study's template: it
holds what is global to the linked system -- the SetupRecord, each
organism's AnimalRecord/PlantRecord and trophic interactions, the state
variables' names and flags -- and no results. It is followed by one block
per segment (with a ``SegNumber``) carrying that segment's initial
conditions, loadings, site, remineralization and volume records and its
Windows results, and by the links (TSegmentLink.Load, segment.inc: Name,
FromID, ToID, LinkType 0 cascade / 1 feedback, CharLength, then the
Diffusion, WaterFlow and XSection series and three BedLoad series).

``load_linked_study`` reads all of it; ``LinkedStudy.segment_text`` builds
one segment as a single-segment export (the segment's own blocks with the
template's global lines put back), so the single-segment parser
(``ScenarioIO.load_from_text``) reads each segment unchanged.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

LINKED_HEADER = "--- LINKED AQUATOX SIMULATION: TEXT BASED I/O FILE ---"
SINGLE_HEADER = "--- AQUATOX SIMULATION: TEXT BASED I/O FILE ---"
_SEGMENT_KEY = '"TAQUATOXSegment"'
CASCADE, FEEDBACK = 0, 1


class LinkedStudyNotSupported(NotImplementedError):
    """A linked study was offered where one segment is expected."""


def is_linked_text(text: str) -> bool:
    first_line = text.lstrip("﻿").split("\n", 1)[0].strip()
    return first_line == LINKED_HEADER or text.count(_SEGMENT_KEY) > 1


def refuse_linked_study(text: str, path: str | Path) -> None:
    """Raise ``LinkedStudyNotSupported`` if ``text`` is a linked export or
    holds more than one segment; return quietly otherwise (packet H8: the
    single-segment loaders must not model just the first segment)."""
    if not is_linked_text(text):
        return
    raise LinkedStudyNotSupported(
        f"{Path(path).name} is a linked AQUATOX study with {text.count(_SEGMENT_KEY)} "
        "segments. The single-segment loader would model just the first "
        "segment; load it with aquatox.linked.load_linked_study."
    )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class Link:
    """One TSegmentLink. Series are {date: value}, empty when not given."""
    name: str
    from_id: str
    to_id: str
    link_type: int
    char_length: float
    diffusion: Dict[datetime, float] = field(default_factory=dict)
    water_flow: Dict[datetime, float] = field(default_factory=dict)
    xsection: Dict[datetime, float] = field(default_factory=dict)
    bedload: List[Dict[datetime, float]] = field(default_factory=list)

    @property
    def is_feedback(self) -> bool:
        return self.link_type == FEEDBACK


@dataclass
class Segment:
    seg_id: str
    name: str
    text: str            # the segment's own TAQUATOXSegment block


@dataclass
class LinkedStudy:
    path: str
    template: str                     # the template block
    segments: Dict[str, Segment]      # by SegNumber, in file order
    links: List[Link]
    #: The model mode every segment is built in (aquatox.modes, packet H13).
    model_mode: str = "aquatox"
    #: The dynamic diagenesis layer 1's method in every segment (packet R4).
    layer1_solver: str = "explicit"
    #: Packet W1: ice settings for every segment (aquatox.ice.IceSettings;
    #: None = Windows' temperature rule), and per-segment ones that replace it.
    ice: Optional[object] = None
    ice_segments: Dict[str, object] = field(default_factory=dict)
    #: segment_text's answers: the merge (difflib over the template's and
    #: the segment's lines) takes ~0.5 s a segment and was repeated for
    #: migrations and unvalidated_features (packet P1). Each is kept with
    #: the very segment and template strings it was made from and used only
    #: while the study still holds those (a copy may swap a segment in).
    _segment_texts: Dict[str, tuple] = field(default_factory=dict, init=False, repr=False, compare=False)

    # -- the topology the recipe asks to report ---------------------------
    def feedback_set(self) -> List[str]:
        """Segments joined by feedback links, in file order."""
        ids = set()
        for link in self.links:
            if link.is_feedback:
                ids.update((link.from_id, link.to_id))
        return [s for s in self.segments if s in ids]

    def cascade_segments(self) -> List[str]:
        fb = set(self.feedback_set())
        return [s for s in self.segments if s not in fb]

    def cascade_order(self) -> List[str]:
        """Cascade segments upstream to downstream (a topological order of
        the cascade links among them)."""
        cascade = self.cascade_segments()
        upstream = {s: set() for s in cascade}
        for link in self.links:
            if not link.is_feedback and link.to_id in upstream and link.from_id in upstream:
                upstream[link.to_id].add(link.from_id)
        order, done = [], set()
        while len(order) < len(cascade):
            ready = [s for s in cascade if s not in done and upstream[s] <= done]
            if not ready:
                raise ValueError("cascade links form a cycle")
            for s in ready:
                order.append(s)
                done.add(s)
        return order

    def needed_for(self, seg_ids: List[str]) -> tuple:
        """(cascade segments, whether the feedback set runs) that a run of
        ``seg_ids`` needs: each cascade segment's cascade ancestors, and for
        a feedback segment the whole feedback set with every cascade
        segment."""
        feedback = set(self.feedback_set())
        if any(s in feedback for s in seg_ids):
            return self.cascade_order(), True
        wanted = set(seg_ids)
        grew = True
        while grew:
            grew = False
            for link in self.links:
                if not link.is_feedback and link.to_id in wanted and link.from_id not in wanted:
                    wanted.add(link.from_id)
                    grew = True
        return [s for s in self.cascade_order() if s in wanted], False

    def one_way_feedback_links(self) -> List[Link]:
        pairs = {(l.from_id, l.to_id) for l in self.links if l.is_feedback}
        return [l for l in self.links if l.is_feedback and (l.to_id, l.from_id) not in pairs]

    def feedback_set_is_contiguous(self) -> bool:
        members = self.feedback_set()
        if not members:
            return True
        adjacent = {s: set() for s in members}
        for link in self.links:
            if link.is_feedback:
                adjacent[link.from_id].add(link.to_id)
                adjacent[link.to_id].add(link.from_id)
        seen, stack = set(), [members[0]]
        while stack:
            s = stack.pop()
            if s in seen:
                continue
            seen.add(s)
            stack.extend(adjacent[s] - seen)
        return seen == set(members)

    def cascade_downstream_of_feedback(self) -> List[Link]:
        """Cascade links leaving the feedback set: the manual forbids a
        cascade segment below the feedback set."""
        fb = set(self.feedback_set())
        return [l for l in self.links if not l.is_feedback and l.from_id in fb and l.to_id not in fb]

    def report(self) -> dict:
        """What I1 reports, as data."""
        fracs = [float(v) for v in re.findall(r'"FracMigr":\s*([-\d.E+]+)', self.template)]
        for seg in self.segments.values():
            fracs += [float(v) for v in re.findall(r'"FracMigr":\s*([-\d.E+]+)', seg.text)]
        strat = [s for s, seg in self.segments.items() if re.search(r'"IsStrat":\s*TRUE', seg.text)]
        return {
            "segments": len(self.segments),
            "links": len(self.links),
            "cascade_links": sum(not l.is_feedback for l in self.links),
            "feedback_links": sum(l.is_feedback for l in self.links),
            "feedback_set": self.feedback_set(),
            "cascade_order": self.cascade_order(),
            "one_way_feedback": [(l.from_id, l.to_id) for l in self.one_way_feedback_links()],
            "nonzero_migration": sum(1 for f in fracs if f != 0.0),
            "stratified_segments": strat,
            "diffusion_links": [(l.from_id, l.to_id) for l in self.links if l.is_feedback and l.char_length > 0],
            "feedback_set_contiguous": self.feedback_set_is_contiguous(),
            "cascade_below_feedback": [(l.from_id, l.to_id) for l in self.cascade_downstream_of_feedback()],
        }

    # -- features the lake B study does not use (packet I7) -------------
    def migrations(self, seg_id: str) -> List[tuple]:
        """(PName, FracMigr, ToSeg, MM, DD) of every animal's MigrInput slot
        in the segment with FracMigr > 0 (TAnimal.MigrInput, five slots at
        the end of each animal's block)."""
        text = self.segment_text(seg_id)
        names = [(m.start(), m.group(1)) for m in re.finditer(r'"PName\^":\s*"([^"]*)"', text)]
        slot = re.compile(r'"FracMigr":\s*([-\d.E+]+)\s*\n\s*"ToSeg":\s*"([^"]*)"\s*\n'
                          r'\s*"MM":\s*(\d+)\s*\n\s*"DD":\s*(\d+)')
        out = []
        for k, (at, name) in enumerate(names):
            end = names[k + 1][0] if k + 1 < len(names) else len(text)
            for m in slot.finditer(text, at, end):
                frac = float(m.group(1))
                if frac > 0:
                    out.append((name, frac, m.group(2), int(m.group(3)), int(m.group(4))))
        return out

    def unvalidated_features(self) -> List[str]:
        """What the study uses that no Windows run has validated in this
        port (packet I7): stratified segments, bedload, toxicants carried
        between segments, diffusion over feedback links and animal
        migration (the last two implemented from the source, tested on
        synthetic cases only)."""
        found = []
        fb = set(self.feedback_set())
        for link in self.links:
            if link.is_feedback and link.char_length > 0 and any(link.diffusion.values()):
                found.append(f"diffusion over feedback link {link.from_id}->{link.to_id}")
            if any(any(v != 0 for v in series.values()) for series in link.bedload):
                found.append(f"bedload on link {link.from_id}->{link.to_id}")
        for seg_id, seg in self.segments.items():
            if re.search(r'"IsStrat":\s*TRUE', seg.text):
                found.append(f"stratified segment {seg_id}")
            if seg_id in fb:
                for name, frac, to_seg, mm, dd in self.migrations(seg_id):
                    found.append(f"migration of {name} from {seg_id} to {to_seg or '-'}")
        if '"ChemicalRecord"' in self.template or '"TToxics"' in self.template:
            found.append("toxicants (their washout and washin between segments are not carried)")
        return found

    # -- one segment as a single-segment export ---------------------------
    def segment_text(self, seg_id: str) -> str:
        """The segment as a single-segment export: its own block with the
        template's global lines (names, flags, AnimalRecord, PlantRecord,
        TrophInt) merged into its state variables, and the template's
        SetupRecord."""
        seg = self.segments[seg_id].text
        tpl = self.template
        cached = self._segment_texts.get(seg_id)
        if cached is not None and cached[0] is seg and cached[1] is tpl:
            return cached[2]
        s0, s1 = _states_region(seg)
        t0, t1 = _states_region(tpl)
        merged = _merge_states(tpl[t0:t1], seg[s0:s1])
        setup = _block(tpl, '"SetupRecord": {')
        text = SINGLE_HEADER + "\n" + seg[:s0] + merged + seg[s1:] + (setup or "")
        self._segment_texts[seg_id] = (seg, tpl, text)
        return text

    def build_simulation(self, seg_id: str):
        """A ``Simulation`` of one segment with its links' water flows
        (CLAUDE.md 5.86): inflow and discharge are the volume screen's plus
        every incoming and outgoing link's."""
        from .core import Simulation
        env, state_vars = self.load_segment(seg_id)
        env.link_inflows = [l.water_flow for l in self.links if l.to_id == seg_id]
        env.link_outflows = [l.water_flow for l in self.links if l.from_id == seg_id]
        sim = (Simulation.from_parsed(env, state_vars).set_mode(self.model_mode)
               .set_layer1_solver(self.layer1_solver))
        ice = self.ice_segments.get(seg_id, self.ice)
        if ice is not None:
            from . import ice as _ice
            _ice.set_ice(sim, ice)
        return sim

    def segment_reference(self, seg_id: str, reference_run="default"):
        """Windows' results of one segment (its own TResultsCollections);
        ``reference_run`` picks the stored run (``control``, ``perturbed``,
        ``first``, ``last`` or a span index; the default: control if stored,
        else perturbed; regression.select_reference_run, packets TL2.1, MW1)."""
        from .regression import read_reference_aquatox_text
        return read_reference_aquatox_text(self.segment_text(seg_id), f"{seg_id}.txt",
                                           span=reference_run)

    def stored_runs(self, seg_id: str):
        """The distinct stored Windows runs of one segment, with their slot
        and LastRun/ControlRun stamp (regression.stored_runs)."""
        from .regression import stored_runs
        return stored_runs(self.segment_text(seg_id))

    def load_segment(self, seg_id: str):
        """(Environment, state variables) of one segment, by the
        single-segment parser."""
        from .io_utils import ScenarioIO
        return ScenarioIO.load_from_text(self.segment_text(seg_id))


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

_PASCAL_EPOCH = datetime(1899, 12, 30)


def block_spans(text: str) -> tuple:
    """``((template start, end), {SegNumber: (start, end)}, end of the
    segments)``: where each ``TAQUATOXSegment`` block lies in the linked
    file's text; the links follow the last one."""
    starts = [m.start() for m in re.finditer(r'^"TAQUATOXSegment": \{', text, re.M)]
    link_match = re.search(r'\n "TCollection": \{\n  "Count": (\d+)\n  "Name":', text)
    end_of_segments = link_match.start() if link_match else len(text)
    bounds = list(zip(starts, starts[1:] + [end_of_segments]))
    segments: Dict[str, tuple] = {}
    for a, b in bounds[1:]:
        seg_id = re.search(r'^ "SegNumber": "([^"]*)"', text[a:b], re.M)
        if seg_id is None:
            raise ValueError("a segment block without a SegNumber after the template")
        segments[seg_id.group(1)] = (a, b)
    return bounds[0], segments, (end_of_segments if link_match else None)


def global_data_in_segments(segments: Dict[str, "Segment"]) -> List[tuple]:
    """(segment, key) for every organism parameter subtree or name a
    segment's state variables carry themselves. Windows writes a linked
    study's global data (AnimalRecord, PlantRecord, TrophInt, names) once,
    in the template (packet I2), so any hit means a segment could differ
    from the rest and the global/site classification is wrong."""
    hits = []
    for seg_id, seg in segments.items():
        a, b = _states_region(seg.text)
        region = seg.text[a:b]
        for key in sorted(_GLOBAL_TREES | {'"ChemicalRecord"', '"PName^"'}):
            if key in region:
                hits.append((seg_id, key.strip('"')))
    return hits


def load_linked_study(path: str | Path) -> LinkedStudy:
    text = Path(path).read_text(encoding="latin-1", errors="replace")
    if not is_linked_text(text):
        raise ValueError(f"{Path(path).name} is not a linked AQUATOX study")
    (t0, t1), spans, links_at = block_spans(text)
    template = text[t0:t1]
    segments: Dict[str, Segment] = {}
    for seg_id, (a, b) in spans.items():
        block = text[a:b]
        name = re.search(r'^ "StudyName": "([^"]*)"', block, re.M)
        segments[seg_id] = Segment(seg_id, name.group(1) if name else "", block)
    hits = global_data_in_segments(segments)
    if hits:
        raise ValueError(
            "global data held per segment, which this port reads from the "
            "template only: " + ", ".join(f"{s}: {k}" for s, k in hits))
    links = _parse_links(text[links_at:]) if links_at is not None else []
    return LinkedStudy(str(path), template, segments, links)


def _parse_links(text: str) -> List[Link]:
    lines = text.split("\n")
    i = 0
    links: List[Link] = []

    def value(line: str) -> str:
        return line.split(":", 1)[1].strip().strip('"')

    def series() -> Dict[datetime, float]:
        nonlocal i
        while '"TCollection"' not in lines[i]:
            i += 1
        count = int(value(lines[i + 1]))
        i += 2
        out: Dict[datetime, float] = {}
        for _ in range(count):
            # "ObjID", "Date", "Loading"
            date = float(value(lines[i + 1]))
            load = float(value(lines[i + 2]))
            out[_PASCAL_EPOCH + timedelta(days=date)] = load
            i += 3
        return out

    while i < len(lines):
        if lines[i].startswith('  "Name":'):
            name = value(lines[i])
            from_id = value(lines[i + 1])
            to_id = value(lines[i + 2])
            link_type = int(value(lines[i + 3]))
            char_length = float(value(lines[i + 4]))
            i += 5
            diffusion, flow, xsection = series(), series(), series()
            bedload = [series(), series(), series()]
            links.append(Link(name, from_id, to_id, link_type, char_length,
                              diffusion, flow, xsection, bedload))
        else:
            i += 1
    return links


# ---------------------------------------------------------------------------
# Putting the template's global lines back into a segment
# ---------------------------------------------------------------------------

#: Lines the template writes and a segment omits (TStateVariable.Store
#: with the linked study's global data): names and GUI flags.
_GLOBAL_KEYS = {'"PName^"', '"PRequiresData^"', '"PHasData^"', '"PShowRates^"',
                '"PTrackResults^"', '"PSavePPB^"', '"PSaveBAFs^"', '"PSameSpecies^"'}
#: Subtrees held only in the template: the organisms' parameters.
_GLOBAL_TREES = {'"AnimalRecord"', '"PlantRecord"', '"TrophInt"'}


def _states_region(block: str) -> tuple:
    """The TStates collection of state variables: from ``"TStates"`` to
    the first results collection."""
    a = block.index('"TStates": {')
    b = block.find('"TResultsCollection"', a)
    if b < 0:
        b = len(block)
    b = block.rfind("\n", a, b) + 1
    return a, b


def _key(line: str) -> str:
    stripped = line.strip()
    indent = len(line) - len(line.lstrip())
    m = re.match(r'("[^"]*")', stripped)
    token = m.group(1) if m else re.split(r"[:=]", stripped, 1)[0]
    return f"{indent}{token}"


def _subtree_end(lines: List[str], start: int) -> int:
    """Index after the subtree opening at ``lines[start]`` ("...": {)."""
    depth = 0
    for k in range(start, len(lines)):
        depth += lines[k].count("{") - lines[k].count("}")
        if depth <= 0 and k > start:
            return k + 1
    return len(lines)


def _merge_states(template: str, segment: str) -> str:
    t_lines = template.split("\n")
    s_lines = segment.split("\n")
    matcher = difflib.SequenceMatcher(None, [_key(l) for l in t_lines], [_key(l) for l in s_lines],
                                      autojunk=False)
    out: List[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        out.extend(s_lines[j1:j2])
        if tag in ("delete", "replace"):
            k = i1
            while k < i2:
                token = _key(t_lines[k]).lstrip("0123456789")
                if token in _GLOBAL_TREES and t_lines[k].rstrip().endswith("{"):
                    end = _subtree_end(t_lines, k)
                    out.extend(t_lines[k:end])
                    k = end
                    continue
                if token in _GLOBAL_KEYS:
                    out.append(t_lines[k])
                k += 1
    return "\n".join(out)


def _block(text: str, opener: str) -> Optional[str]:
    i = text.find(opener)
    if i < 0:
        return None
    line_start = text.rfind("\n", 0, i) + 1
    lines = text[line_start:].split("\n")
    end = _subtree_end(lines, 0)
    return "\n".join(lines[:end]) + "\n"


# ---------------------------------------------------------------------------
# Running: cascade segments (packet I3)
# ---------------------------------------------------------------------------

#: Cash-Karp fifth-order weights (WriteCascadeWashout's C1, C3, C4, C6).
_CK = (37.0 / 378.0, 0.0, 250.0 / 621.0, 125.0 / 594.0, 0.0, 512.0 / 1771.0)


class CascadeRecorder:
    """TStates.WriteCascadeWashout: a segment's washout of every state,
    integrated over each day with the accepted steps' Cash-Karp weights
    (WashoutStep = Washout x SegVol), and split among its outgoing
    cascade links by their share of the day's discharge."""

    def __init__(self, links: List[Link]):
        self.links = links
        self.days: Dict[object, Dict[str, float]] = {}
        self.discharge: Dict[object, float] = {}

    def accept(self, env, h: float, t_end: datetime) -> None:
        stages = env.washout_stages
        last = stages[-6:] if len(stages) >= 6 else stages[-1:]
        env.washout_stages = []
        if getattr(env, "water_vol_zero", False) or not last:
            # With its water "zero" a segment's derivatives are not taken,
            # and Windows' WashoutStep keeps the last values it had.
            last = getattr(self, "_last", [])
        self._last = last
        weights = _CK if len(last) == 6 else (1.0,)
        day = (t_end - timedelta(days=h / 2.0)).date()
        bucket = self.days.setdefault(day, {})
        names = set().union(*last) if last else set()
        for name in names:
            # Each stage holds WashoutStep (Washout x SegVol at that stage),
            # so a segment gone dry keeps handing down what it last held.
            mass = sum(w * s.get(name, 0.0) for w, s in zip(weights, last)) * h
            bucket[name] = bucket.get(name, 0.0) + mass
        self.discharge[day] = env.water_flows(datetime(day.year, day.month, day.day))[1]

    def clear(self) -> None:
        """Forget the recorded days (after a spin-up pass)."""
        self.days.clear()
        self.discharge.clear()

    def mass(self, link: Link, day) -> Dict[str, float]:
        """What ``link`` carries on ``day``: the day's washout mass (g, or
        the state's unit x m3) x the link's share of the discharge."""
        bucket = self.days.get(day)
        discharge = self.discharge.get(day, 0.0)
        if not bucket or discharge < 5e-19:
            return {}
        from .core import Environment
        flow = Environment._get_series_value(link.water_flow, datetime(day.year, day.month, day.day))
        share = flow / discharge
        return {name: value * share for name, value in bucket.items()}


def diffuses(sv) -> bool:
    """Whether a state takes SegmentDiffusion over feedback links: the
    phytoplankton, plankton invertebrates, water-column detritus, oxygen,
    CO2 and the nutrients (the Derivative of each calls it)."""
    from .state import Animal, Detritus, Plant
    if isinstance(sv, Plant):
        return getattr(sv.params, "plant_type", None) == "Phytoplankton"
    if isinstance(sv, Animal):
        return (getattr(sv.params, "animal_type", "") or "").strip().lower() == "plankton invert"
    if isinstance(sv, Detritus):
        return sv.layer == "water"
    kind = getattr(getattr(sv, "structure", None), "kind", None)
    from . import classify as _c
    return kind in {_c.KIND_AMMONIA, _c.KIND_NITRATE, _c.KIND_PHOSPHORUS,
                    getattr(_c, "KIND_OXYGEN", None), getattr(_c, "KIND_CO2", None)} - {None}


def _no_washin(state_vars) -> set:
    """States that take no washin: oxygen with NoLoadOrWash (TO2Obj)."""
    return {sv.name for sv in state_vars if getattr(sv, "no_load_or_wash", False)}


def _cascade_washin(sources):
    """Cascade_Washin: each incoming cascade link's mass of the day over
    this segment's volume."""
    def washin(when, state_vars, env):
        day = when.date()
        volume = env.seg_volume()
        out: Dict[str, float] = {}
        if volume <= 0:
            return out
        closed = _no_washin(state_vars)
        for link, recorder in sources:
            for name, mass in recorder.mass(link, day).items():
                if mass > 0 and name not in closed:
                    out[name] = out.get(name, 0.0) + mass / volume
        return out
    return washin


class _CouplingRates(dict):
    """The feedback coupling's rates by block, with the stratified pairs'
    exchange apart for the budget (``vertical``, g/m3/d by state): "added",
    what this coupling adds (sinking arriving, floating, migration, either
    sign), and "internal", what a segment's own rates already hold (the
    epilimnion's SinkToHypo loss)."""

    def __init__(self):
        super().__init__()
        self.vertical = {"added": {}, "internal": {}}


class LinkedRun:
    """A linked study's run: cascade segments one by one, upstream to
    downstream, each recording what it hands down its cascade links."""

    #: Features implemented from the source but not validated against a
    #: Windows run: run only when asked to (``allow``).
    IMPLEMENTED = ("diffusion over feedback link", "migration of", "stratified segment")

    @classmethod
    def allowed_features(cls, allow_unvalidated) -> tuple:
        """The features ``allow_unvalidated`` lets run: all of
        ``IMPLEMENTED`` for True, none for False / empty, else exactly the
        named ones (each must be one of ``IMPLEMENTED``; packet TL1.1, the
        calibration spec's ``[model] allow_unvalidated``)."""
        if allow_unvalidated is True:
            return cls.IMPLEMENTED
        if not allow_unvalidated:
            return ()
        if isinstance(allow_unvalidated, str):
            allow_unvalidated = [allow_unvalidated]
        names = tuple(allow_unvalidated)
        unknown = [n for n in names if n not in cls.IMPLEMENTED]
        if unknown:
            raise ValueError(f"allow_unvalidated: unknown feature(s) {unknown}; "
                             f"one of {list(cls.IMPLEMENTED)}")
        return names

    def __init__(self, study: LinkedStudy, allow_unvalidated=False):
        """``allow_unvalidated``: True runs every implemented-but-unvalidated
        feature (``IMPLEMENTED``), a sequence of their names only those."""
        from . import linked_strat as _ls
        allowed = self.allowed_features(allow_unvalidated)
        self.study = study
        self.sims: Dict[str, object] = {}
        self.recorders: Dict[str, CascadeRecorder] = {}
        #: Stratified segment pairs (TLinkedSegs.SetupStratification), by segment.
        self.pairs = _ls.setup_stratification(study)
        fb = set(study.feedback_set())
        outside = sorted(s for s in self.pairs if s not in fb)
        if outside:
            raise LinkedStudyNotSupported(
                "stratified segments outside the feedback set (not supported): " + ", ".join(outside))
        found = study.unvalidated_features()
        blocked = [f for f in found if not (allowed and f.startswith(allowed))]
        if blocked:
            raise LinkedStudyNotSupported(
                "this linked study uses what no Windows run has validated in "
                "this port (CLAUDE.md 5.90): " + "; ".join(blocked))

    def simulation(self, seg_id: str):
        sim = self.sims.get(seg_id)
        if sim is None:
            sim = self.study.build_simulation(seg_id)
            env = sim.env
            # the budget books each segment apart (p_audit.seg_label)
            env.link_segment = seg_id
            out_cascade = [l for l in self.study.links if l.from_id == seg_id and not l.is_feedback]
            if out_cascade:
                env.washout_stages = []
                recorder = CascadeRecorder(out_cascade)
                env.cascade_recorder = recorder
                self.recorders[seg_id] = recorder
            self.sims[seg_id] = sim
        return sim

    def _connect_cascade_inputs(self, seg_id: str) -> None:
        sources = [(l, self.recorders[l.from_id]) for l in self.study.links
                   if l.to_id == seg_id and not l.is_feedback and l.from_id in self.recorders]
        if sources:
            self.simulation(seg_id).env.washin = _cascade_washin(sources)

    def run_cascade(self, seg_ids: Optional[List[str]] = None,
                    time_end: Optional[datetime] = None, time_start: Optional[datetime] = None) -> None:
        for seg_id in self.study.cascade_order():
            if seg_ids is not None and seg_id not in seg_ids:
                continue
            sim = self.simulation(seg_id)
            self._connect_cascade_inputs(seg_id)
            sim.run(time_end=time_end, time_start=time_start)

    # -- the feedback set (packet I4) --------------------------------------
    def _feedback_coupling(self, seg_ids: List[str], t0: datetime):
        """TStateVariable.WashIn over the feedback links: into each segment,
        every upstream segment's Washout of this derivative evaluation x
        its volume x the link's share of its discharge, over this
        segment's volume."""
        from .core import Environment
        index = {s: i for i, s in enumerate(seg_ids)}
        incoming: Dict[int, List[tuple]] = {}
        for link in self.study.links:
            if link.is_feedback and link.to_id in index and link.from_id in index:
                incoming.setdefault(index[link.to_id], []).append((link, index[link.from_id]))
        envs = [self.sims[s].env for s in seg_ids]
        states = [self.sims[s].state_vars for s in seg_ids]
        closed = [_no_washin(self.sims[s].state_vars) for s in seg_ids]
        diffusing = [{sv.name: sv for sv in self.sims[s].state_vars if diffuses(sv)} for s in seg_ids]
        diffusion_links = [(link, index[link.from_id], index[link.to_id]) for link in self.study.links
                           if link.is_feedback and link.char_length > 0
                           and link.from_id in index and link.to_id in index]

        # Stratified pairs: (epilimnion index, hypolimnion index).
        strat_pairs = [(index[s], index[info.partner]) for s, info in self.pairs.items()
                       if info.vseg == "epi" and s in index and info.partner in index]
        from . import linked_strat as _ls

        def coupling(t_days: float) -> Dict[int, Dict[str, float]]:
            when = t0 + timedelta(days=t_days)
            out: Dict[int, Dict[str, float]] = _CouplingRates()
            for link, i, j in diffusion_links:
                # TStateVariable.SegmentDiffusion (eq. 33): Disp x XSection /
                # CharLength x (other - this) over this segment's volume,
                # both ways over the link.
                coef = (Environment._get_series_value(link.diffusion, when)
                        * Environment._get_series_value(link.xsection, when) / link.char_length)
                if coef == 0.0:
                    continue
                vol_i, vol_j = envs[i].seg_volume(), envs[j].seg_volume()
                for name, sv in diffusing[i].items():
                    other = diffusing[j].get(name)
                    if other is None:
                        continue
                    flux = coef * (sv.value - other.value)          # g/d, from i to j
                    if vol_j > 0:
                        out.setdefault(j, {})[name] = out.get(j, {}).get(name, 0.0) + flux / vol_j
                    if vol_i > 0:
                        out.setdefault(i, {})[name] = out.get(i, {}).get(name, 0.0) - flux / vol_i
            for i, sources in incoming.items():
                volume = envs[i].seg_volume()
                if volume <= 0:
                    continue
                washin: Dict[str, float] = {}
                for link, j in sources:
                    flow = Environment._get_series_value(link.water_flow, when)
                    if flow <= 5e-19:
                        continue
                    up = envs[j]
                    discharge = up.water_flows(when)[1]
                    if discharge <= 0:
                        continue
                    factor = up.seg_volume() * flow / discharge / volume
                    for name, rate in up.washout.items():
                        if name not in closed[i]:
                            washin[name] = washin.get(name, 0.0) + rate * factor
                merged = out.setdefault(i, {})
                for name, rate in washin.items():
                    merged[name] = merged.get(name, 0.0) + rate
            # SinkFromEp / DetrSinkFromEp: the epilimnion segment's SinkToHypo
            # of this evaluation arrives in its hypolimnion segment.
            # Floating and StratMigration move between the two as well.
            for e, h in strat_pairs:
                epi_x, hyp_x = _ls.vertical_exchange(envs[e], envs[h], states[e], states[h])
                for name, rate in _ls.sink_arrivals(envs[e], envs[h]).items():
                    hyp_x[name] = hyp_x.get(name, 0.0) + rate
                for block, rates in ((e, epi_x), (h, hyp_x)):
                    if not rates:
                        continue
                    merged = out.setdefault(block, {})
                    added = out.vertical["added"].setdefault(block, {})
                    for name, rate in rates.items():
                        merged[name] = merged.get(name, 0.0) + rate
                        added[name] = added.get(name, 0.0) + rate
                if envs[e].sink_to_hypo:
                    # already in the epilimnion's own rates (its SinkToHypo loss)
                    out.vertical["internal"][e] = {n: -r for n, r in envs[e].sink_to_hypo.items()}
            return out
        return coupling

    def _migrate(self, seg_ids: List[str], when: datetime) -> None:
        """TStates.MigrateAnimals (State.inc :3616-3661), once a day in the
        feedback set: on MM/DD, FracMigr of the animal's mass moves to the
        ToSeg segment (concentration x volume, over the other volume)."""
        if not hasattr(self, "_migration_table"):
            self._migration_table = {s: self.study.migrations(s) for s in seg_ids}
        for seg_id in seg_ids:
            for name, frac, to_seg, mm, dd in self._migration_table.get(seg_id, []):
                if (when.month, when.day) != (mm, dd) or to_seg not in self.sims or to_seg == seg_id:
                    continue
                src, dst = self.sims[seg_id], self.sims[to_seg]
                a = next((sv for sv in src.state_vars if sv.name == name), None)
                b = next((sv for sv in dst.state_vars if sv.name == name), None)
                if a is None or b is None:
                    continue
                v_src, v_dst = src.env.seg_volume(), dst.env.seg_volume()
                moving = a.value * v_src * frac
                a.value -= moving / v_src
                if v_dst > 0:
                    b.value += moving / v_dst

    def _attach_pairs(self, seg_ids: List[str]) -> None:
        """Each paired segment's side of its pair (aquatox.linked_strat), once."""
        if not self.pairs or getattr(self, "_pairs_attached", False):
            return
        from . import linked_strat as _ls
        envs = {s: self.sims[s].env for s in seg_ids if s in self.sims}
        _ls.attach(envs, self.pairs)
        for s, info in self.pairs.items():
            if s in self.sims and info.partner in self.sims:
                self.sims[s].env.link_partner_states = self.sims[info.partner].state_vars
        self._pairs_attached = True

    def run_feedback(self, time_end: Optional[datetime] = None,
                     time_start: Optional[datetime] = None) -> None:
        """The feedback set solved simultaneously, one adaptive step for
        all its segments (TLinkedSegs.Run), after the cascade segments
        whose washout it receives."""
        from .solver import ODESolver
        seg_ids = self.study.feedback_set()
        sims = [self.simulation(s) for s in seg_ids]
        for s in seg_ids:
            self._connect_cascade_inputs(s)
        solver = ODESolver.from_setup(sims[0].env.setup)
        self._attach_pairs(seg_ids)
        paired_envs = [self.sims[s].env for s in seg_ids if s in self.pairs]
        gens = [sim.run_steps(time_end=time_end, time_start=time_start) for sim in sims]
        while True:
            requests = []
            for gen in gens:
                try:
                    requests.append(next(gen))
                except StopIteration:
                    requests.append(None)
            if all(r is None for r in requests):
                return
            if any(r is None for r in requests):
                raise RuntimeError("feedback segments ran out of step together")
            t, dt, _ = requests[0]
            for env in paired_envs:
                env.link_time = t
            self._migrate(seg_ids, t)
            blocks = [(sim.state_vars + sim.hypo_vars, sim.env) for sim in sims]
            solver.integrate_blocks(blocks, t, dt, [r[2] for r in requests],
                                    coupling=self._feedback_coupling(seg_ids, t))

    def run(self, segments: Optional[List[str]] = None, end: Optional[datetime] = None,
            spinup_years: float = 0, on_pass=None) -> None:
        """The whole linked study: cascade segments, then the feedback set.
        ``segments`` limits it to what those segments need
        (``LinkedStudy.needed_for``); ``end`` stops every segment early.
        ``spinup_years`` > 0 first runs the period's own forcing that long
        and starts the run from the end state of every segment
        (``aquatox.spinup``; ``on_pass(i, end, "start"|"end")`` around each
        pass)."""
        if segments is None:
            cascade, feedback = self.study.cascade_order(), bool(self.study.feedback_set())
        else:
            cascade, feedback = self.study.needed_for(segments)
        ids = cascade + (self.study.feedback_set() if feedback else [])
        if end is not None:
            for seg_id in ids:
                self.simulation(seg_id).env.setup.last_day = end
        if spinup_years:
            from . import spinup as _spinup
            setup = self.simulation(ids[0]).env.setup
            first, last = setup.first_day, setup.last_day
            with _spinup.budget_paused():
                for i, pass_end in enumerate(_spinup.spinup_passes(first, last, spinup_years)):
                    if on_pass is not None:
                        on_pass(i, pass_end, "start")
                    self._run_once(cascade, feedback, pass_end, first)
                    if on_pass is not None:        # before the rows are cleared
                        on_pass(i, pass_end, "end")
                    for seg_id in ids:
                        _spinup.clear_outputs(self.sims[seg_id])
                    for recorder in self.recorders.values():
                        recorder.clear()
        self._run_once(cascade, feedback, None, None)

    def _run_once(self, cascade, feedback, time_end, time_start) -> None:
        self.run_cascade(cascade, time_end=time_end, time_start=time_start)
        if feedback:
            self.run_feedback(time_end=time_end, time_start=time_start)


# ---------------------------------------------------------------------------
# Validation against Windows' own per-segment results (packet I5)
# ---------------------------------------------------------------------------

# The four calibration targets: aquatox.regression.CALIBRATION_TARGETS
# (imported where used; regression imports this module at load time).


@dataclass
class LinkedReport:
    """One ``RegressionReport`` per segment, feedback set first."""

    path: str
    reports: Dict[str, object] = field(default_factory=dict)
    seconds: float = 0.0
    model_mode: str = "aquatox"

    @property
    def passed(self) -> bool:
        return bool(self.reports) and all(r.passed for r in self.reports.values())

    def summary_line(self) -> str:
        bad = [s for s, r in self.reports.items() if not r.passed]
        line = (f"{Path(self.path).name}: {len(self.reports) - len(bad)}/{len(self.reports)} "
                f"segments within tolerance")
        if bad:
            line += f"; FAILED: {', '.join(bad)}"
        return line

    def targets_table(self) -> str:
        """The four calibration targets per segment, median / p90 of
        |model/reference - 1|, the acceptance verdict (J0) and the pointwise
        outcome."""
        from .regression import CALIBRATION_TARGETS

        def cell(rep, name):
            c = next((c for c in rep.comparisons if c.name == name), None)
            if c is None:
                return "no reference"
            if c.uncompared:
                return f"UNCOMPARED ({c.status})"
            if c.median_rel_dev is None:
                return c.outcome
            return (f"{c.median_rel_dev:.3f} / {c.p90_rel_dev:.3f} "
                    f"{c.acceptance} (pointwise {c.outcome})")

        lines = ["| segment | " + " | ".join(CALIBRATION_TARGETS) + " |",
                 "|---|" + "---|" * len(CALIBRATION_TARGETS)]
        for seg, rep in self.reports.items():
            lines.append(f"| {seg} | " + " | ".join(cell(rep, n) for n in CALIBRATION_TARGETS) + " |")
        return "\n".join(lines)

    def to_markdown(self) -> str:
        out = [
            "# AQUATOX linked regression report", "",
            f"* Study: `{self.path}`",
            f"* Model mode: {self.model_mode}",
            f"* Overall: **{'PASS' if self.passed else 'FAIL'}** ({self.summary_line()})",
            f"* Run time: {self.seconds:.0f} s", "",
            "## Calibration targets (median / p90 relative deviation)", "",
            self.targets_table(), "",
        ]
        for seg, rep in self.reports.items():
            body = rep.to_markdown().split("\n", 1)[1]
            out += [f"## Segment {seg}", body]
        return "\n".join(out)


def compare_linked(path: str | Path, segments: Optional[List[str]] = None,
                   end: Optional[datetime] = None, tolerances=None,
                   mode: Optional[str] = None, allow_unvalidated: bool = False,
                   csv_prefix: Optional[str] = None,
                   reference_run="default") -> LinkedReport:
    """Run a linked study and compare each segment with Windows' results
    stored in the same file (it is its own reference, like the optional Finnish study 1999).
    ``segments`` limits the run and the report; ``tolerances`` defaults to
    ``ToleranceSet.for_windows_comparison``; ``mode`` is the model mode
    (aquatox.modes); ``allow_unvalidated`` runs features not yet validated
    (as ``LinkedRun``); ``csv_prefix`` also writes each segment's model
    series to ``<prefix>_<segment>.csv`` (';', decimal '.');
    ``reference_run`` picks each segment's stored Windows run (``control``,
    ``perturbed``, ``first``, ``last`` or a span index; the default: control
    if stored, else perturbed; packets TL2.1, MW1). The choice is checked against
    every segment before the run starts."""
    import time
    from .regression import ToleranceSet, compare, run_model_on_simulation

    started = time.time()
    study = load_linked_study(path)
    study.model_mode = _modes.check(mode)
    wanted = segments if segments is not None else study.feedback_set() + study.cascade_order()
    from .regression import select_reference_run
    for seg_id in wanted:                       # fail before a long run, not after
        select_reference_run(reference_run, study.stored_runs(seg_id))
    run = LinkedRun(study, allow_unvalidated=allow_unvalidated)
    run.run(segments, end)
    report = LinkedReport(str(path), model_mode=study.model_mode)
    for seg_id in wanted:
        sim = run.sims[seg_id]
        model = run_model_on_simulation(sim, already_run=True)
        model.source = f"{Path(path).name} [{seg_id}]"
        if csv_prefix:
            _write_series_csv(model, f"{csv_prefix}_{seg_id}.csv")
        tol = tolerances or ToleranceSet.for_windows_comparison(sim.env.setup.relative_error)
        report.reports[seg_id] = compare(model, study.segment_reference(seg_id, reference_run), tol)
    report.seconds = time.time() - started
    return report


def _write_series_csv(series, path: str) -> None:
    """A SeriesSet's columns by date, ';'-separated (for later analysis)."""
    import csv as _csv
    cols = series.names
    dates = series.dates()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f, delimiter=";")
        w.writerow(["date"] + cols)
        for d in dates:
            w.writerow([d.strftime("%Y-%m-%d")] + [series.series[c].get(d, "") for c in cols])


from . import modes as _modes  # noqa: E402
