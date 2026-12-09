# aquatox/evaluator.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Phase J, J1: the calibration evaluator -- the one function the
optimizers call; nothing else in the calibration toolkit runs the model.

    evaluate(study, vector, *, window=None, outputs=TARGETS) -> Result

**The vector** (``Vector``, a mapping of key -> value) has five classes of
entry, told apart by the key (``entry_class``):

1. *shared biological* -- ``plant:<name>:<field>``, ``animal:<name>:<field>``,
   ``chemical:<i>:<field>``, ``chemical_params:<i>:<field>`` (F2's keys,
   ``aquatox.parameter_vector``). The value is set on that organism or
   chemical in every segment of a linked study.
2. *segment site* -- ``site:<field>`` or ``site:<segment>/<field>`` for the
   site, remineralization and nitrogen fields in ``SITE_FIELDS``, and
   ``diagenesis:<symbol>`` (or ``diagenesis:<segment>/<symbol>``) for the
   chapter 7 ``TParameter`` values, and ``remin:site:<field>`` (or
   ``remin:<segment>:<field>``) for the remineralization record's fields that
   the writer can put back (``parameter_vector.REMIN_FIELDS``, packet
   CAL1.1). In a linked study the segment is required.
3. *grouped multiplier* -- ``group:<group>:<field>``, multiplying that field
   of every organism in the group and so keeping the model builder's
   species differences. Groups come from the study (``groups``): a plant's
   plant type and taxonomic type, an animal's animal type and guild, e.g.
   ``phytoplankton.diatoms`` or ``fish.game_fish``.
4. *initial value* -- a multiplier: ``init:<PName>`` on one state
   variable's initial value, ``init:fish`` on every fish, ``init:sediment_p``
   on every P compartment of the diagenesis bed (L1/L2 PO4, L2 POP_G1-3),
   ``init:sediment_detritus`` on sedimented detritus (the studies without a
   diagenesis bed); ``init:<segment>/<...>`` in a linked study.
5. *structural* -- ``structural:fishing:<animal>`` (its FishingFrac) and
   ``structural:switch:<flag>`` (a SetupRecord flag, 0 or 1, e.g.
   ``NFix_UseRatio``). In the vector, but ``optimize`` is False by default.

Classes 1, 2 and 5 carry absolute values, 3 and 4 multipliers (1 = the
file). Each entry may carry a prior range (``Entry.lower``/``upper``); the
optimizers read those, this module does not.

**Run conditions.** By default (``step="fixed"``) the evaluator forces
``UseFixStepSize`` with the study's own ``FixStepSize`` whatever the file
says, and records whether it had to (``Result.forced_fixed_step``);
``step="file"`` keeps the study's own setting (screening, J4b). ``window=(start, end)`` runs that
sub-period from the study's own initial state. ``evaluate_many`` runs
evaluations in a process pool (spawn, one model per process, default
``cores - 1`` workers, no threads inside a run). Results are cached on
disk (``Cache``) by study-file SHA-256, the canonical vector, the window,
the outputs and the code version (``code_version``). A run that raises,
exceeds its wall-clock limit or produces NaN returns ``status="failed"``
with the reason; it never raises into the caller.
"""
from __future__ import annotations

import concurrent.futures as _futures
import hashlib
import json
import math
import multiprocessing
import os
import pickle
import re
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import modes as _modes
from . import parameter_vector as _pv

#: The default outputs: the four calibration targets.
TARGETS: Tuple[str, ...] = (
    "chlorophyll_a_ug_l", "phosphorus_total_mg_l", "nitrogen_total_mg_l", "oxygen_mg_l",
)

SHARED, SITE, GROUP, INITIAL, STRUCTURAL = "shared", "site", "group", "initial", "structural"
ENTRY_CLASSES = (SHARED, SITE, GROUP, INITIAL, STRUCTURAL)

#: Site-level fields a class 2 entry may set, on ``Environment``: the site's
#: extinction coefficients (5.46), remineralization (5.16, 5.48), nitrogen
#: (5.50), sinking (5.48) and reaeration (5.53) constants.
SITE_FIELDS: Tuple[str, ...] = (
    "water_extinction", "ecoeff_sed", "ecoeff_dom", "ecoeff_pom",
    "decay_max_lab", "colonize_max", "remin_t_opt", "remin_t_max",
    "remin_ph_min", "remin_ph_max", "k_nitri", "k_denitri", "k_sed",
    "n2org_lab", "p2org_lab", "n2org_refr", "p2org_refr",
    "n2org_diss_lab", "p2org_diss_lab", "n2org_diss_refr", "p2org_diss_refr",
    "o2_biomass", "o2n", "entered_k_reaer",
)


class VectorError(KeyError):
    """A vector entry that does not address anything in this study."""


# ---------------------------------------------------------------------------
# The vector
# ---------------------------------------------------------------------------

def entry_class(key: str) -> str:
    """Which of the five classes a key belongs to."""
    family = key.split(":", 1)[0]
    if family in ("plant", "animal", "chemical", "chemical_params"):
        return SHARED
    if family in ("site", "diagenesis", "remin"):
        return SITE
    if family == "group":
        return GROUP
    if family == "init":
        return INITIAL
    if family == "structural":
        return STRUCTURAL
    raise VectorError(f"unknown vector entry family {family!r} in {key!r}")


@dataclass(frozen=True)
class Entry:
    """One vector entry: its key, value and (optionally) prior range."""

    key: str
    value: float
    lower: Optional[float] = None
    upper: Optional[float] = None
    optimize: Optional[bool] = None

    @property
    def kind(self) -> str:
        return entry_class(self.key)

    @property
    def for_optimizer(self) -> bool:
        """Structural entries are not for the optimizer unless asked."""
        if self.optimize is not None:
            return self.optimize
        return self.kind != STRUCTURAL


class Vector:
    """An ordered set of entries, one per key."""

    def __init__(self, entries: Iterable[Entry] | Mapping[str, float] = ()):
        if isinstance(entries, Mapping):
            entries = [Entry(k, float(v)) for k, v in entries.items()]
        self.entries: Dict[str, Entry] = {}
        for e in entries:
            entry_class(e.key)                       # validates the family
            self.entries[e.key] = e

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries.values())

    def values(self) -> Dict[str, float]:
        return {k: e.value for k, e in self.entries.items()}

    def with_values(self, values: Mapping[str, float]) -> "Vector":
        """A copy with some values replaced (the keys must exist)."""
        unknown = set(values) - set(self.entries)
        if unknown:
            raise VectorError(f"not in this vector: {sorted(unknown)}")
        return Vector(Entry(e.key, float(values.get(e.key, e.value)), e.lower, e.upper, e.optimize)
                      for e in self.entries.values())

    def of_class(self, kind: str) -> List[Entry]:
        return [e for e in self.entries.values() if e.kind == kind]

    def canonical(self) -> str:
        """Exact, order-independent text of the vector, for the cache key:
        every value as ``float.hex`` so no digit is rounded away."""
        return json.dumps(sorted((k, float(e.value).hex()) for k, e in self.entries.items()))


def _as_vector(vector) -> Vector:
    if vector is None:
        return Vector()
    if isinstance(vector, Vector):
        return vector
    return Vector(vector)


# ---------------------------------------------------------------------------
# Groups (class 3), derived from the study
# ---------------------------------------------------------------------------

def _slug(text: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_") or "none"


def group_of(sv) -> Optional[str]:
    """The group of a plant or animal state variable, from its own record:
    ``<plant type>.<taxonomic type>`` or ``<animal type>.<guild>``."""
    from .state import Animal, Plant

    params = getattr(sv, "params", None)
    if params is None:
        return None
    if isinstance(sv, Plant):
        return f"{_slug(params.plant_type)}.{_slug(params.taxonomic_type)}"
    if isinstance(sv, Animal):
        return f"{_slug(params.animal_type)}.{_slug(params.guild_taxa)}"
    return None


def groups(state_vars) -> Dict[str, List[object]]:
    """Group name -> the plant or animal state variables in it."""
    out: Dict[str, List[object]] = {}
    for sv in state_vars:
        g = group_of(sv)
        if g is not None:
            out.setdefault(g, []).append(sv)
    return out


def group_fields(members) -> List[str]:
    """The numeric fields every member of a group carries (F2's field
    lists), which a grouped multiplier can scale."""
    from .state import Plant

    fields = None
    for sv in members:
        names = _pv._PLANT_FIELDS if isinstance(sv, Plant) else _pv._ANIMAL_FIELDS
        have = {f for f in names
                if isinstance(getattr(sv.params, f, None), (int, float))
                and not isinstance(getattr(sv.params, f, None), bool)}
        fields = have if fields is None else fields & have
    names = _pv._PLANT_FIELDS if members and isinstance(members[0], Plant) else _pv._ANIMAL_FIELDS
    return [f for f in names if f in (fields or set())]


# ---------------------------------------------------------------------------
# Applying a vector to one segment
# ---------------------------------------------------------------------------

def _split_segment(rest: str) -> Tuple[Optional[str], str]:
    if "/" in rest:
        seg, name = rest.split("/", 1)
        return seg, name
    return None, rest


_SEDIMENT_P = re.compile(r"^L[12] (PO4|POP_G[123])$")


def initial_members(state_vars, target: str) -> List[object]:
    """The state variables an ``init:`` entry multiplies."""
    from . import classify as _classify
    from .state import Animal, Detritus, WaterVolume

    if target == "fish":
        return [sv for sv in state_vars if isinstance(sv, Animal) and sv.params is not None
                and (sv.params.animal_type or "").strip().lower() == "fish"]
    if target == "sediment_p":
        return [sv for sv in state_vars
                if getattr(sv, "structure", None) is not None
                and sv.structure.kind == _classify.KIND_DIAGENESIS and _SEDIMENT_P.match(sv.name)]
    if target == "sediment_detritus":
        return [sv for sv in state_vars if isinstance(sv, Detritus) and sv.layer == "sediment"]
    found = [sv for sv in state_vars if sv.name == target]
    if len(found) > 1:
        raise VectorError(f"init:{target}: {len(found)} state variables share that name")
    if found and isinstance(found[0], WaterVolume):
        raise VectorError("init: the water volume is not an initial value to calibrate")
    return found


def apply_vector(sims: Mapping[Optional[str], object], vector: Vector) -> None:
    """Write the vector onto freshly built simulations, before they run.
    ``sims`` maps segment id -> Simulation; a single study is ``{None: sim}``.
    Absolute entries (classes 1, 5, 2) are written before the multipliers
    (3, then 4). Raises ``VectorError`` naming the entry if one addresses
    nothing."""
    linked = None not in sims
    all_sims = list(sims.values())

    def segment_sims(key: str, seg: Optional[str]):
        if seg is None:
            if linked:
                raise VectorError(f"{key}: a linked study needs the segment ('<segment>/...')")
            return all_sims
        if seg not in sims:
            raise VectorError(f"{key}: no segment {seg!r} in this run")
        return [sims[seg]]

    # Absolute values first, then the multipliers on top of them, so the
    # result does not depend on the order of the keys.
    order = {SHARED: 0, STRUCTURAL: 1, SITE: 2, GROUP: 3, INITIAL: 4}
    for e in sorted(vector, key=lambda e: order[e.kind]):
        kind, key, value = e.kind, e.key, e.value
        # A NaN parameter does not always reach the outputs: max(0, nan) is 0
        # in Python, so e.g. a NaN extinction coefficient silently zeroes
        # the light limitation. Refused here instead.
        if not math.isfinite(value):
            raise VectorError(f"{key}: value {value} is not finite")
        if kind == SHARED:
            for sim in all_sims:
                try:
                    _pv.set_values(sim, [key], [value])
                except KeyError as exc:
                    raise VectorError(str(exc)) from None
        elif kind == SITE and key.startswith("remin:"):
            parts = key.split(":")
            if len(parts) != 3:
                raise VectorError(f"malformed remin key {key!r}, expected 'remin:<site|segment>:<field>'")
            seg = None if parts[1] == _pv.REMIN_INSTANCE else parts[1]
            for sim in segment_sims(key, seg):
                try:
                    _pv.set_values(sim, [f"remin:{_pv.REMIN_INSTANCE}:{parts[2]}"], [value])
                except KeyError as exc:
                    raise VectorError(str(exc)) from None
        elif kind == SITE:
            family, rest = key.split(":", 1)
            seg, name = _split_segment(rest)
            for sim in segment_sims(key, seg):
                if family == "site":
                    if name not in SITE_FIELDS:
                        raise VectorError(f"{key}: {name!r} is not a site field ({', '.join(SITE_FIELDS)})")
                    setattr(sim.env, name, value)
                else:
                    diag = sim.env.diagenesis
                    if diag is None or name not in diag.params:
                        raise VectorError(f"{key}: no diagenesis parameter {name!r} in this study")
                    diag.params[name] = value
        elif kind == GROUP:
            parts = key.split(":")
            if len(parts) != 3:
                raise VectorError(f"malformed group key {key!r}, expected 'group:<group>:<field>'")
            _, group, fld = parts
            touched = 0
            for sim in all_sims:
                members = groups(sim.state_vars).get(group, [])
                for sv in members:
                    old = getattr(sv.params, fld, None)
                    if not isinstance(old, (int, float)) or isinstance(old, bool):
                        raise VectorError(f"{key}: {sv.name} has no numeric {fld!r}")
                    setattr(sv.params, fld, old * value)
                    touched += 1
            if touched == 0:
                raise VectorError(f"{key}: no organism in group {group!r}")
        elif kind == INITIAL:
            seg, target = _split_segment(key.split(":", 1)[1])
            touched = 0
            for sim in segment_sims(key, seg):
                for sv in initial_members(sim.state_vars, target):
                    sv.value *= value
                    touched += 1
            if touched == 0:
                raise VectorError(f"{key}: nothing to multiply ({target!r})")
        else:
            parts = key.split(":", 2)
            if len(parts) != 3 or parts[1] not in ("fishing", "switch"):
                raise VectorError(f"malformed structural key {key!r}")
            _, what, name = parts
            for sim in all_sims:
                if what == "fishing":
                    try:
                        _pv.set_values(sim, [f"animal:{name}:fishing_frac"], [value])
                    except KeyError as exc:
                        raise VectorError(str(exc)) from None
                else:
                    flags = sim.env.setup.flags
                    if name not in flags:
                        raise VectorError(f"{key}: no setup flag {name!r} in this study")
                    flags[name] = bool(value)


def default_vector(study, *, classes: Sequence[str] = ENTRY_CLASSES,
                   segment: Optional[str] = None) -> Vector:
    """Every entry this study can take, at the file's values (multipliers at
    1): what the "default vector reproduces the unmodified run" test runs.
    For a linked study, class 2 and 4 entries are for ``segment`` (default:
    none of them)."""
    study = load_study(study)
    sim = study.template(segment)
    entries: List[Entry] = []
    if SHARED in classes:
        for key in _pv.list_available_keys(sim):
            if entry_class(key) == SHARED:
                entries.append(Entry(key, _pv.get_values(sim, [key])[0]))
    prefix = f"{segment}/" if study.linked and segment is not None else ""
    site_ok = not study.linked or segment is not None
    if SITE in classes and site_ok:
        for name in SITE_FIELDS:
            v = getattr(sim.env, name, None)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                entries.append(Entry(f"site:{prefix}{name}", float(v)))
        if sim.env.diagenesis is not None:
            for name, v in sorted(sim.env.diagenesis.params.items()):
                entries.append(Entry(f"diagenesis:{prefix}{name}", float(v)))
        inst = segment if study.linked else _pv.REMIN_INSTANCE
        for name, attr in _pv.REMIN_FIELDS.items():
            v = getattr(sim.env, attr, None)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                entries.append(Entry(f"remin:{inst}:{name}", float(v)))
    if GROUP in classes:
        for g, members in sorted(groups(sim.state_vars).items()):
            for fld in group_fields(members):
                entries.append(Entry(f"group:{g}:{fld}", 1.0))
    if INITIAL in classes and site_ok:
        for agg in ("fish", "sediment_p", "sediment_detritus"):
            if initial_members(sim.state_vars, agg):
                entries.append(Entry(f"init:{prefix}{agg}", 1.0))
    if STRUCTURAL in classes:
        from .state import Animal
        for sv in sim.state_vars:
            if isinstance(sv, Animal) and sv.params is not None and sv.params.fishing_frac is not None:
                entries.append(Entry(f"structural:fishing:{sv.params.name}", sv.params.fishing_frac))
        for name, v in sorted(sim.env.setup.flags.items()):
            if isinstance(v, bool):
                entries.append(Entry(f"structural:switch:{name}", 1.0 if v else 0.0))
    return Vector(entries)


# ---------------------------------------------------------------------------
# Studies
# ---------------------------------------------------------------------------

def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Study:
    """A study file parsed once per process: a single-segment study's
    ``(env, state_vars)`` or a linked study's ``LinkedStudy``."""

    def __init__(self, path: str | Path):
        from .linked import is_linked_text

        self.path = str(Path(path).resolve())
        self.sha256 = file_sha256(self.path)
        with open(self.path, encoding="latin-1") as f:
            self.linked = is_linked_text(f.read(200))
        self._parsed = None
        self._linked = None

    @property
    def name(self) -> str:
        return Path(self.path).name

    def parsed(self):
        if self._parsed is None:
            from .core import Simulation
            self._parsed = Simulation.parse_scenario(self.path)
        return self._parsed

    def linked_study(self):
        if self._linked is None:
            from .linked import load_linked_study
            self._linked = load_linked_study(self.path)
        return self._linked

    def template(self, segment: Optional[str] = None):
        """A fresh simulation of the study (a linked study's ``segment``, or
        its first feedback or cascade segment), for reading values."""
        from .core import Simulation

        if not self.linked:
            return Simulation.from_parsed(*self.parsed())
        study = self.linked_study()
        seg = segment or (study.feedback_set() + study.cascade_order())[0]
        return study.build_simulation(seg)


_STUDIES: Dict[str, Study] = {}


def load_study(study) -> Study:
    """The per-process cached ``Study`` for a path (or the Study itself)."""
    if isinstance(study, Study):
        return study
    key = str(Path(study).resolve())
    s = _STUDIES.get(key)
    if s is None or s.sha256 != file_sha256(key):
        s = _STUDIES[key] = Study(key)
    return s


# ---------------------------------------------------------------------------
# Code version and cache
# ---------------------------------------------------------------------------

_CODE_VERSION: Optional[str] = None


def code_version() -> str:
    """``git describe --always --dirty --tags`` of this package; with
    uncommitted changes, plus a hash of the diff, so two different dirty
    trees never share cache entries. Without git: a hash of the sources."""
    global _CODE_VERSION
    if _CODE_VERSION is not None:
        return _CODE_VERSION
    here = Path(__file__).resolve().parent
    try:
        desc = subprocess.run(["git", "describe", "--always", "--dirty", "--tags"], cwd=here,
                              capture_output=True, text=True, check=True, timeout=30).stdout.strip()
        if desc.endswith("-dirty"):
            diff = subprocess.run(["git", "diff", "HEAD", "--", "."], cwd=here.parent,
                                  capture_output=True, check=True, timeout=30).stdout
            desc += "+" + hashlib.sha256(diff).hexdigest()[:12]
    except (OSError, subprocess.SubprocessError):
        h = hashlib.sha256()
        for p in sorted(here.glob("*.py")):
            h.update(p.name.encode())
            h.update(p.read_bytes())
        desc = "src-" + h.hexdigest()[:12]
    _CODE_VERSION = desc
    return desc


class Cache:
    """Results on disk, one pickle per key, under ``directory``."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.pkl"

    def get(self, key: str) -> Optional["Result"]:
        p = self._path(key)
        if not p.exists():
            return None
        try:
            with open(p, "rb") as f:
                return pickle.load(f)
        except (OSError, pickle.UnpicklingError, EOFError):
            return None

    def put(self, key: str, result: "Result") -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".tmp{os.getpid()}")
        with open(tmp, "wb") as f:
            pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, p)


def cache_key(study: Study, vector: Vector, window, outputs, segments, daily: bool = True,
              step: str = "fixed", extra: Optional[Callable] = None, mode: str = "aquatox",
              budget: bool = False, layer1_solver: str = "explicit", ice: Optional[Mapping] = None,
              spinup_years: float = 0, allow_unvalidated: Sequence[str] = (),
              control_run: bool = False, vertical_dispersion="aquatox") -> str:
    spec = {
        "mode": mode,
        # an extra is named by its import path: it must be a module-level function
        "extra": None if extra is None else f"{extra.__module__}.{extra.__qualname__}",
        "daily": daily,
        "step": step,
        "study": study.sha256,
        "vector": vector.canonical(),
        "window": [d.isoformat() for d in window] if window else None,
        "outputs": list(outputs),
        "segments": sorted(segments) if segments else None,
        "code": code_version(),
    }
    if budget:                  # only when on: earlier keys stay valid
        spec["budget"] = True
    if layer1_solver != "explicit":     # packet R4, likewise
        spec["layer1_solver"] = layer1_solver
    if spinup_years:                    # likewise
        spec["spinup_years"] = float(spinup_years)
    if vertical_dispersion != _modes.VD_AQUATOX:    # packet VD1, likewise
        spec["vertical_dispersion"] = _modes.vertical_dispersion_text(vertical_dispersion)
    if control_run:                     # packet MW1, likewise
        spec["control_run"] = True
    if allow_unvalidated:               # packet TL1, likewise: a refused run is cached as failed
        spec["allow_unvalidated"] = sorted(allow_unvalidated)
    if ice:                             # packet W1, likewise; the ice file by content
        spec["ice"] = {k: (_file_sha256(v) if k in ("ice_dates", "ice_series") and v else v)
                       for k, v in sorted(ice.items())}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class SegmentOutput:
    """One segment's requested outputs: the reported rows (epilimnion while
    stratified, else the whole segment) and the hypolimnion's, by name."""

    series: Dict[str, Dict[datetime, float]] = field(default_factory=dict)
    hypolimnion: Dict[str, Dict[datetime, float]] = field(default_factory=dict)
    units: Dict[str, str] = field(default_factory=dict)
    extras: Dict[str, object] = field(default_factory=dict)
    #: MaxEpiThick (m) on each day the segment was stratified; the days
    #: missing from it were mixed. Observations are matched to a layer by it.
    thermocline: Dict[datetime, float] = field(default_factory=dict)
    #: Packet TL1.2: "epi" or "hypo" when the segment is one side of a linked
    #: stratified pair (aquatox.linked_strat), else None. Observations are
    #: then matched by their sampling depth to one side (objectives.match).
    pair_layer: Optional[str] = None


@dataclass
class Result:
    """What ``evaluate`` returns. ``status`` is "ok" or "failed"; a failed
    result says why in ``reason`` and carries no outputs."""

    status: str
    reason: str = ""
    segments: Dict[str, SegmentOutput] = field(default_factory=dict)
    study: str = ""
    study_sha256: str = ""
    vector: Dict[str, float] = field(default_factory=dict)
    window: Optional[Tuple[datetime, datetime]] = None
    forced_fixed_step: bool = False
    fix_step_size: Optional[float] = None
    #: "fixed" or "file" (``evaluate(step=)``) and whether the run in the
    #: end used a fixed step.
    step: str = "fixed"
    used_fix_step: Optional[bool] = None
    #: The storage step of the rows (days): 1 unless ``daily=False``.
    store_step: Optional[float] = None
    #: The model mode of the run (aquatox.modes, packet H13).
    model_mode: str = "aquatox"
    #: The dynamic diagenesis layer 1's method (packet R4).
    layer1_solver: str = "explicit"
    #: The epilimnion-hypolimnion dispersion setting (packet VD1):
    #: "aquatox", "temperature" or a constant, m2/d.
    vertical_dispersion: object = "aquatox"
    code_version: str = ""
    seconds: float = 0.0
    cache_hit: bool = False
    #: Packet R3.5: the solver's step statistics (``solver.SolverStats.summary``)
    #: of a single-segment run.
    solver_stats: Dict[str, object] = field(default_factory=dict)
    #: A linked run's N and P budget with ``budget=True``: ``{"P": ...,
    #: "N": ...}`` of the lake (``budget.lake_from_segments``: load, outflow
    #: through the outlets, created, change, terms) and ``"segments"``, each
    #: segment's own (``budget.SegmentBook``). None otherwise (a single
    #: segment's is in ``output.extras["budget"]``).
    budget: Optional[Dict[str, object]] = None
    #: Spin-up before the run, years (``aquatox.spinup``).
    spinup_years: float = 0.0
    #: The run was Windows' control run (``aquatox.control_run``, packet
    #: MW1): ``Control_Opt_Rec`` applied before the run.
    control_run: bool = False
    #: What the control-run setup changed, one line each.
    control_notes: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def output(self) -> SegmentOutput:
        """The single segment of an unlinked study."""
        if len(self.segments) != 1:
            raise KeyError(f"{len(self.segments)} segments; pick one from .segments")
        return next(iter(self.segments.values()))


class EvaluationTimeout(Exception):
    pass


class _Deadline:
    """The wall-clock limit: SIGALRM in the main thread (it interrupts a
    stalled step too), else a check once per simulated day."""

    def __init__(self, seconds: Optional[float]):
        self.seconds = seconds
        self.until = None if seconds is None else time.monotonic() + seconds
        self._old = None

    def __enter__(self):
        if self.seconds is not None and threading.current_thread() is threading.main_thread() \
                and hasattr(signal, "setitimer"):
            def fire(signum, frame):
                raise EvaluationTimeout(f"wall-clock limit of {self.seconds:g} s exceeded")
            self._old = signal.signal(signal.SIGALRM, fire)
            signal.setitimer(signal.ITIMER_REAL, self.seconds)
        return self

    def check(self, *_):
        if self.until is not None and time.monotonic() > self.until:
            raise EvaluationTimeout(f"wall-clock limit of {self.seconds:g} s exceeded")

    def __exit__(self, *exc):
        if self._old is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self._old)
        return False


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _force_fixed_step(sim) -> bool:
    """UseFixStepSize with the study's own FixStepSize; True if the file had
    it off."""
    from .solver import ODESolver

    setup = sim.env.setup
    forced = not setup.use_fix_step_size
    setup.use_fix_step_size = True
    sim.solver = ODESolver.from_setup(setup)
    return forced


class _DayHook:
    """``Simulation.on_day``: the wall-clock check, and MaxEpiThick on each
    stratified day."""

    def __init__(self, deadline: "_Deadline"):
        self.deadline = deadline
        self.thermocline: Dict[datetime, float] = {}

    def __call__(self, sim, t):
        self.deadline.check()
        if sim.hypo_env is not None and sim.env.max_zmix is not None:
            self.thermocline[datetime(t.year, t.month, t.day)] = float(sim.env.max_zmix)


def _collect(sim, outputs: Sequence[str], extra: Optional[Callable]) -> SegmentOutput:
    from .regression import hypolimnion_targets, run_model_on_simulation

    model = run_model_on_simulation(sim, already_run=True)
    out = SegmentOutput()
    hook = sim.on_day
    if isinstance(hook, _DayHook):
        out.thermocline = dict(hook.thermocline)
    rows = None
    for name in outputs:
        if name in model.series:
            out.series[name] = dict(model.series[name])
            out.units[name] = model.units.get(name, "")
        else:
            # any other column of the run's rows (e.g. a diagnostic series)
            rows = rows if rows is not None else sim.output_results()
            col = {t: float(r[name]) for t, r in rows if isinstance(r.get(name), (int, float))}
            if col:
                out.series[name] = col
    hypo = hypolimnion_targets(sim)
    for name in outputs:
        if hypo.get(name):
            out.hypolimnion[name] = hypo[name]
    if extra is not None:
        out.extras = extra(sim) or {}
    return out


def _non_finite(out: SegmentOutput, sim=None) -> Optional[str]:
    """The first non-finite number among the outputs and, at the end of the
    run, every state of the segment (a NaN outside the kept outputs is a
    failed run too)."""
    if sim is not None:
        for sv in list(sim.state_vars) + list(sim.hypo_vars):
            v = sv.value
            if isinstance(v, float) and not math.isfinite(v):
                return f"state {sv.name} is {v} at the end of the run"
    for part in (out.series, out.hypolimnion):
        for name, s in part.items():
            for t, v in s.items():
                if not math.isfinite(v):
                    return f"{name} is {v} on {t:%Y-%m-%d}"
    return None


def ice_settings(ice: Optional[Mapping]):
    """Packet W1: ``aquatox.ice.IceSettings`` from an options mapping
    (``ice_dates``, ``ice_series``, ``ice_light_transmission``,
    ``under_ice_algal_depth_m``, ``ice_fraction_threshold``); None for none."""
    if not ice:
        return None
    from . import ice as _ice
    unknown = set(ice) - {"ice_dates", "ice_series", "ice_light_transmission", "under_ice_algal_depth_m",
                          "ice_fraction_threshold"}
    if unknown:
        raise ValueError(f"unknown ice option(s) {sorted(unknown)}")
    return _ice.build(ice.get("ice_dates"), ice.get("ice_series"), ice.get("ice_light_transmission"),
                      ice.get("under_ice_algal_depth_m"), ice.get("ice_fraction_threshold"))


def _file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run_single(study: Study, vector: Vector, window, deadline: _Deadline, daily: bool, step: str,
                mode: str = "aquatox", budget: bool = False, layer1_solver: str = "explicit",
                ice: Optional[Mapping] = None, spinup_years: float = 0, control_run: bool = False,
                vertical_dispersion="aquatox"):
    from .core import Simulation

    sim = (Simulation.from_parsed(*study.parsed()).set_mode(mode).set_layer1_solver(layer1_solver)
           .set_vertical_dispersion(vertical_dispersion))
    sim.control_notes = []
    if control_run:
        from . import control_run as _cr
        sim.control_notes = _cr.apply(sim, _cr.read(study.path))
    if ice:
        from . import ice as _ice
        _ice.set_ice(sim, ice_settings(ice))
    forced = _force_fixed_step(sim) if step == "fixed" else False
    apply_vector({None: sim}, vector)
    setup = sim.env.setup
    if daily:
        setup.store_step_size = 1.0
    start, end = window if window else (setup.first_day, setup.last_day)
    if spinup_years:
        from .spinup import spin_up
        sim.on_day = deadline.check          # the time limit holds during spin-up too
        spin_up(sim, spinup_years, last_day=end, first_day=start)
    sim.on_day = _DayHook(deadline)
    if budget:
        from . import budget as _bd
        audit = _bd.start()
        try:
            sim.run(time_start=start, time_end=end)
        finally:
            _bd.stop()
        sim.budget_summary = audit.summary()["budget"]
    else:
        sim.run(time_start=start, time_end=end)
    return {None: sim}, forced, setup.fix_step_size, (start, end)


def _run_linked(study: Study, vector: Vector, window, segments, deadline: _Deadline, daily: bool,
                step: str, mode: str = "aquatox", layer1_solver: str = "explicit",
                ice: Optional[Mapping] = None, budget: bool = False, spinup_years: float = 0,
                allow_unvalidated: Sequence[str] = ()):
    from .linked import LinkedRun

    linked = study.linked_study()
    linked.model_mode = mode
    linked.layer1_solver = layer1_solver
    linked.ice = ice_settings(ice)
    run = LinkedRun(linked, allow_unvalidated=tuple(allow_unvalidated or ()))
    if segments is None:
        cascade, feedback = linked.cascade_order(), bool(linked.feedback_set())
    else:
        cascade, feedback = linked.needed_for(list(segments))
    seg_ids = list(cascade) + (linked.feedback_set() if feedback else [])
    sims = {s: run.simulation(s) for s in seg_ids}
    for s, sim in sims.items():
        # for an ``extra`` that needs the other segments (link budgets)
        sim.linked_run, sim.segment_id = run, s
    forced = False
    for sim in sims.values():
        if step == "fixed":
            forced = _force_fixed_step(sim) or forced
        sim.on_day = _DayHook(deadline)
        if daily:
            sim.env.setup.store_step_size = 1.0
    apply_vector(sims, vector)
    setup = next(iter(sims.values())).env.setup
    start, end = window if window else (setup.first_day, setup.last_day)
    for sim in sims.values():
        sim.env.setup.first_day, sim.env.setup.last_day = start, end
    summary = None
    if budget:
        from . import budget as _bd
        audit = _bd.start()
        try:
            run.run(segments, spinup_years=spinup_years)
        finally:
            _bd.stop()
        full = audit.summary()
        summary = dict(full.get("lake_from_segments") or {})
        summary["segments"] = full.get("segments") or {}
    else:
        run.run(segments, spinup_years=spinup_years)
    wanted = list(segments) if segments is not None else seg_ids
    return {s: sims[s] for s in wanted}, forced, setup.fix_step_size, (start, end), summary


def evaluate(study, vector=None, *, window: Optional[Tuple[datetime, datetime]] = None,
             outputs: Sequence[str] = TARGETS, segments: Optional[Sequence[str]] = None,
             time_limit: Optional[float] = None, cache: Optional[Cache | str | Path] = None,
             extra: Optional[Callable] = None, daily: bool = True, step: str = "fixed",
             mode: Optional[str] = None, budget: bool = False,
             layer1_solver: Optional[str] = None, ice: Optional[Mapping] = None,
             spinup_years: float = 0, allow_unvalidated: Sequence[str] = (),
             control_run: bool = False, vertical_dispersion=None) -> Result:
    """Run ``study`` with ``vector`` applied and return its outputs.

    ``outputs`` names the series to keep (the four targets by default; any
    column ``run_model_on_simulation`` emits works); the hypolimnion's
    targets come with them when the run stratified. ``segments`` limits a
    linked study to what those segments need. ``extra(sim)`` (a module-level
    function, so a worker process can import it) adds a dict of derived
    quantities per segment. ``daily`` writes a row every day whatever the
    file's StoreStepSize, so each observation has its day's row; the
    dynamics do not depend on it (the loop steps a day at a time, CLAUDE.md
    5.67). ``step`` is "fixed" (UseFixStepSize forced, for J5-J7) or "file"
    (the study's own setting, for screening: Windows' adaptive and fixed
    runs of lake B 1-1 differ by a median 0.09 %, far below a x0.5-x2
    perturbation; packet J4b). ``mode`` is the model mode, "aquatox" (the
    default) or "corrected" (aquatox.modes); it is part of the cache key and
    recorded in ``Result.model_mode``. ``budget`` keeps the run's N and P
    budget (``aquatox.budget``, R1.6; diagnosis only, bit-identical outputs,
    ~1.7x the run time) as ``extras["budget"]`` of the segment (single
    studies only). ``layer1_solver`` integrates a dynamic diagenesis layer 1
    "explicit" (default, as Windows) or "exponential" (packet R4); part of
    the cache key when not explicit, recorded in ``Result.layer1_solver``.
    ``ice`` (packet W1, Corrected mode only): the ice options as
    ``ice_settings`` takes them; part of the cache key (with the ice file's
    content) when given. ``spinup_years`` runs the window's own forcing that
    long first and starts the run from its end state (``aquatox.spinup``;
    the budget covers the run only); part of the cache key when > 0. A
    linked study's ``budget`` is ``Result.budget`` (the lake's and each
    segment's). ``allow_unvalidated`` (packet TL1.1, linked studies) names
    the features implemented but not validated against Windows that may run
    (``LinkedRun.IMPLEMENTED``, e.g. "stratified segment"); without it such a
    study fails with ``LinkedStudyNotSupported``; part of the cache key when
    given. ``control_run`` runs Windows' control run instead of the study
    as written (``aquatox.control_run``: the study's ``Control_Opt_Rec``
    applied; packet MW1); part of the cache key when on, recorded in
    ``Result.control_run`` and ``Result.control_notes``.
    ``vertical_dispersion`` (packet VD1, Corrected mode only, single
    segments): "aquatox" (default), "temperature" or a positive constant,
    m2/d (``Simulation.set_vertical_dispersion``); part of the cache key when
    not "aquatox", recorded in ``Result.vertical_dispersion``; a linked study
    with anything but "aquatox" fails (its pairs' exchange comes from the
    link data). ``ValueError`` at once for a bad value or a non-default one in
    Aquatox mode. Never raises for a failed run."""
    if step not in ("fixed", "file"):
        raise ValueError(f"step must be 'fixed' or 'file', not {step!r}")
    mode = _modes.check(mode)
    layer1_solver = _modes.check_layer1_solver(layer1_solver)
    vertical_dispersion = _modes.check_vertical_dispersion(vertical_dispersion)
    if vertical_dispersion != _modes.VD_AQUATOX and mode != _modes.CORRECTED:
        raise ValueError(_modes._VD_AQUATOX_ONLY.format(_modes.vertical_dispersion_text(vertical_dispersion)))
    started = time.monotonic()
    vec = _as_vector(vector)
    if cache is not None and not isinstance(cache, Cache):
        cache = Cache(cache)
    if spinup_years < 0:
        raise ValueError(f"spinup_years must be >= 0, got {spinup_years}")
    result = Result(status="failed", vector=vec.values(), model_mode=mode, layer1_solver=layer1_solver,
                    spinup_years=float(spinup_years or 0), control_run=bool(control_run),
                    vertical_dispersion=vertical_dispersion)
    key = None
    try:
        st = load_study(study)
        result.study, result.study_sha256 = st.path, st.sha256
        result.code_version = code_version()
        if st.linked is False and segments:
            raise VectorError("segments= is for a linked study")
        if cache is not None:
            key = cache_key(st, vec, window, outputs, segments, daily, step, extra, mode, budget,
                            layer1_solver, ice, spinup_years, allow_unvalidated, control_run,
                            vertical_dispersion)
            hit = cache.get(key)
            if hit is not None:
                hit.cache_hit = True
                return hit
        with _Deadline(time_limit) as deadline:
            if st.linked:
                if control_run:
                    from .control_run import ControlRunError
                    raise ControlRunError("control run of a linked study: not emulated")
                if vertical_dispersion != _modes.VD_AQUATOX:
                    raise ValueError("vertical_dispersion is for a single segment (packet VD1): a linked "
                                     "study's stratified pairs exchange through their link data")
                sims, forced, fix, win, result.budget = _run_linked(
                    st, vec, window, segments, deadline, daily, step, mode, layer1_solver, ice, budget,
                    spinup_years, allow_unvalidated)
            else:
                sims, forced, fix, win = _run_single(st, vec, window, deadline, daily, step, mode, budget,
                                                     layer1_solver, ice, spinup_years, control_run,
                                                     vertical_dispersion)
                result.control_notes = list(sims[None].control_notes)
            result.forced_fixed_step, result.fix_step_size, result.window = forced, fix, win
            result.step = step
            result.used_fix_step = next(iter(sims.values())).env.setup.use_fix_step_size
            result.store_step = next(iter(sims.values())).env.setup.store_step_size
            stats = getattr(getattr(next(iter(sims.values())), "solver", None), "stats", None)
            if stats is not None and not st.linked:
                result.solver_stats = stats.summary()
            for seg, sim in sims.items():
                out = _collect(sim, outputs, extra)
                pair = getattr(getattr(sim, "linked_run", None), "pairs", None) or {}
                if seg in pair:
                    out.pair_layer = pair[seg].vseg
                if getattr(sim, "budget_summary", None) is not None:
                    out.extras = dict(out.extras or {}, budget=sim.budget_summary)
                bad = _non_finite(out, sim)
                if bad:
                    raise FloatingPointError(f"non-finite output in segment {seg or '-'}: {bad}")
                result.segments[seg or ""] = out
        result.status = "ok"
        result.seconds = time.monotonic() - started
        if key is not None:
            cache.put(key, result)
    except EvaluationTimeout as exc:
        result.segments = {}
        result.reason = f"stalled: {exc}"
    except BaseException as exc:            # a failed run is a result
        if isinstance(exc, KeyboardInterrupt):
            raise
        result.segments = {}
        result.reason = f"{type(exc).__name__}: {exc}"
        if key is not None and not isinstance(exc, (MemoryError,)):
            result.seconds = time.monotonic() - started
            cache.put(key, result)
    result.seconds = time.monotonic() - started
    return result


# ---------------------------------------------------------------------------
# Many evaluations in parallel
# ---------------------------------------------------------------------------

def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def _worker(args) -> Result:
    study_path, vector, kwargs = args
    return evaluate(study_path, vector, **kwargs)


def evaluate_many(study, vectors: Sequence, *, max_workers: Optional[int] = None,
                  progress: Optional[Callable[[int, Result], None]] = None,
                  **kwargs) -> List[Result]:
    """``evaluate`` for each vector, in a spawn-context process pool (one
    model per process); results in the order of ``vectors``. A worker that
    dies (e.g. out of memory) gives a failed result for its vector.
    ``max_workers=1`` runs serially in this process. ``progress(i, result)``
    is called as each run completes."""
    path = load_study(study).path
    cache = kwargs.get("cache")
    if cache is not None and isinstance(cache, Cache):
        kwargs["cache"] = str(cache.directory)
    jobs = [(path, _as_vector(v), kwargs) for v in vectors]
    workers = max_workers or default_workers()
    if workers <= 1 or len(jobs) <= 1:
        out = []
        for i, j in enumerate(jobs):
            out.append(_worker(j))
            if progress is not None:
                progress(i, out[-1])
        return out
    ctx = multiprocessing.get_context("spawn")
    results: List[Optional[Result]] = [None] * len(jobs)
    with _futures.ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=ctx) as pool:
        futures = {pool.submit(_worker, j): i for i, j in enumerate(jobs)}
        for fut in _futures.as_completed(futures):
            i = futures[fut]
            try:
                results[i] = fut.result()
            except BaseException as exc:          # BrokenProcessPool and the like
                results[i] = Result(status="failed", reason=f"worker: {type(exc).__name__}: {exc}",
                                    vector=jobs[i][1].values(), study=path)
            if progress is not None:
                progress(i, results[i])
    return results  # type: ignore[return-value]
