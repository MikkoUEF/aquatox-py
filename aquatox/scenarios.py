# aquatox/scenarios.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Packet R1: scenario files, the drivers they apply, and the runner.

A scenario is a TOML file (read with the standard library's ``tomllib``)::

    study    = "my_lake.txt"   # relative to the TOML file
    mode     = "corrected"                                # aquatox | corrected
    period   = { start = 2020-10-15, years = 30 }         # or end = 2050-10-14
    forcing  = { method = "resample_years", seed = 1, replicates = 5 }
    segments = ["all"]                                    # linked studies only

    [[driver]]
    what = "P_load"
    multiplier = [0.5, 0.8, 1.0, 1.2, 1.5]                # a list is a sweep

``load(path)`` reads and checks the file (``ScenarioError`` names the
problem: an unknown key, an unknown driver, a sweep of mismatched length);
``Scenario.check_against(sim)`` checks what needs the study (organisms,
parameter keys). ``Scenario.expand()`` gives the runs: the drivers' sweeps
crossed (``combine = "factorial"``, the default) or taken side by side
(``combine = "zip"``), a ``pulse`` counted as a two-level factor (absent /
present) so every pulse run has its paired run without it.

The drivers (``apply_driver``) change a freshly built ``Simulation`` before
it runs; a value of 1 (no offset, no pulse) changes nothing, so the identity
scenario is the plain run:

``P_load`` / ``N_load`` / ``organic_load``  multiplier
    every slot (inflow, point source, direct precipitation, nonpoint
    source) of the records that carry the nutrient, through the slot's own
    ``scale`` (not its MultLdg, which a control run sets to 1; packet MW1).
    ``P_load``: phosphate (which carries the total-P inflow where the
    Total-P flags are set), the shared detrital input, and every organism's
    own loading -- so the total P entering is exactly x the multiplier,
    also where the dissolved part is the clamped remainder
    ``max(TP - organic, 0)`` (``nutrient_cycling.nutrient_loading``).
    Organic matter and N arriving with the same detritus and organisms move
    with it (fixed ratios). ``N_load``: nitrate and ammonia (nitrate's
    record carries total N for both where the Total-N flags are set: exact
    there); detrital and organism N are not scaled, since that would move
    P too. ``organic_load``: the detrital input.
``PO4_load``  multiplier
    The phosphate (dissolved inorganic P) record only: detritus, organic
    matter and organisms' loads are unchanged (packet K7A). Refused when the
    study's Total-P flags are set, because the phosphate record then carries
    total P and its dissolved part is the remainder after the organic part.
    Which to use: ``PO4_load`` for a measure that changes dissolved P without
    the organic matter that comes with it (wastewater P removal, P
    precipitation, a fertiliser cut acting on dissolved P); ``P_load`` for a
    measure that changes everything the inflow carries in proportion
    (catchment runoff, erosion control, a change of the inflow's land use).
    Where inflow TP comes mostly as detritus, ``P_load`` also changes the
    dissolved organic matter and so the light climate (eq. 41): in lake B
    segment 7 its x1.5 lowers chlorophyll while ``PO4_load`` x1.5 raises it.
``flow``  multiplier
    Inflow x m; discharge raised by (m - 1) x inflow, so the water volume
    follows the same path and only the residence time changes. Loadings
    given as concentrations follow the inflow. Not for Manning volumes.
``level``  offset, m
    A Known-values volume series: the study's own volume path (its Known
    values, its constant volume, or the dynamic water balance of its flows)
    plus area x offset, and the initial volume with it. A study not on
    Known values is switched to them for that run, and the note says so.
``parameter``  ``key = ...``, ``value`` (a list is a sweep)
    Any evaluator vector key (``aquatox.evaluator.apply_vector``).
``remove``  ``organism``, ``date``
    The organism is set to zero at the start of that day (``on_day``, after
    the day's row is recorded: the output shows 0 from the next row) and its
    loadings are blocked from then on. Only that state variable: a life
    stage that grows into it (juvenile -> adult fish) is not removed.
``pulse``  ``loads = {P, PO4, N, NH4, NO3, organic, TSS}`` (x normal), ``start``, ``days``
    The loads multiplied for ``days`` days from ``start``, on top of any
    other driver.
"""
from __future__ import annotations

import copy
import csv as _csv
import difflib
import hashlib as _hashlib
import itertools
import json as _json
import math
import os as _os
try:
    import tomllib
except ModuleNotFoundError:     # Python 3.10
    import tomli as tomllib
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import modes as _modes


class ScenarioError(ValueError):
    """A scenario file that cannot be run as written."""


#: Packet W1: ice cover (Corrected mode only; aquatox.ice). A linked study
#: may also give ``ice_series_<segment>`` per segment.
ICE_KEYS = ("ice_dates", "ice_series", "ice_light_transmission", "under_ice_algal_depth_m",
            "ice_fraction_threshold")
TOP_KEYS = ("name", "study", "mode", "period", "forcing", "segments", "driver", "combine",
            "parameter_sets", "thresholds", "readiness", "observations", "budget") + ICE_KEYS
PERIOD_KEYS = ("start", "years", "end")
FORCING_KEYS = ("method", "seed", "replicates", "years_file")
FORCING_METHODS = ("as_is", "repeat_last_year", "resample_years")
READINESS_KEYS = ("initial_state", "budget")
DRIVERS = ("P_load", "PO4_load", "N_load", "organic_load", "flow", "level", "parameter", "pulse", "remove")
#: what each driver takes (besides ``what``); the first is its swept value
DRIVER_KEYS = {
    "P_load": ("multiplier",), "PO4_load": ("multiplier",), "N_load": ("multiplier",),
    "organic_load": ("multiplier",),
    "flow": ("multiplier",), "level": ("offset",), "parameter": ("value", "key"),
    "pulse": ("loads", "start", "days"), "remove": ("organism", "date"),
}
PULSE_LOADS = ("P", "PO4", "N", "NH4", "NO3", "organic", "TSS")
#: the swept value's neutral setting: the identity run
NEUTRAL = {"P_load": 1.0, "PO4_load": 1.0, "N_load": 1.0, "organic_load": 1.0, "flow": 1.0, "level": 0.0}


def _unknown(keys, allowed, where: str) -> None:
    bad = [k for k in keys if k not in allowed]
    if bad:
        hints = []
        for k in bad:
            close = difflib.get_close_matches(k, allowed, n=1)
            hints.append(f"{k!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
        raise ScenarioError(f"{where}: unknown key {', '.join(hints)}; allowed: {', '.join(allowed)}")


def _as_datetime(v, where: str) -> datetime:
    if isinstance(v, datetime):
        return v.replace(tzinfo=None)
    if isinstance(v, date):
        return datetime(v.year, v.month, v.day)
    if isinstance(v, str):
        try:
            return datetime.fromisoformat(v)
        except ValueError:
            pass
    raise ScenarioError(f"{where}: {v!r} is not a date (write it as 2025-07-01)")


def _number(v, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ScenarioError(f"{where}: {v!r} is not a finite number")
    return float(v)


@dataclass
class Driver:
    what: str
    #: the swept values (one entry when not swept); for ``pulse`` [False, True]
    values: List[Any]
    options: Dict[str, Any] = field(default_factory=dict)
    index: int = 0

    @property
    def label(self) -> str:
        if self.what == "parameter":
            return f"parameter:{self.options['key']}"
        if self.what == "remove":
            return f"remove:{self.options['organism']}"
        return self.what if self.index == 0 else f"{self.what}#{self.index}"

    @property
    def swept(self) -> bool:
        return len(self.values) > 1

    def neutral(self) -> Any:
        """The value that changes nothing (None: the driver has none)."""
        if self.what == "pulse":
            return False
        return NEUTRAL.get(self.what)


@dataclass
class Scenario:
    path: Optional[Path]
    study: Path
    mode: str = _modes.AQUATOX
    name: str = ""
    start: Optional[datetime] = None
    years: Optional[int] = None
    end: Optional[datetime] = None
    forcing: str = "as_is"
    seed: int = 0
    replicates: int = 1
    years_file: Optional[Path] = None
    segments: Optional[List[str]] = None
    drivers: List[Driver] = field(default_factory=list)
    combine: str = "factorial"
    parameter_sets: Optional[Path] = None
    thresholds: Dict[str, Any] = field(default_factory=dict)
    initial_state: bool = True
    budget: bool = True
    observations: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    #: Packet W1: the ice settings (None = Windows' temperature rule), a
    #: linked study's per-segment ones, and the ice files (for run_key).
    ice: Optional[Any] = None
    ice_segments: Dict[str, Any] = field(default_factory=dict)
    ice_files: List[Path] = field(default_factory=list)

    def window(self, first_day: Optional[datetime] = None,
               last_day: Optional[datetime] = None) -> Tuple[datetime, datetime]:
        """The run's start and end; the study's own days fill what the file
        leaves out."""
        start = self.start or first_day
        if start is None:
            raise ScenarioError("no period.start and the study has no first day")
        if self.end is not None:
            end = self.end
        elif self.years is not None:
            end = add_years(start, self.years) - timedelta(days=1)
        else:
            end = last_day
        if end is None:
            raise ScenarioError("no period.end or period.years and the study has no last day")
        if end <= start:
            raise ScenarioError(f"period: end {end:%Y-%m-%d} is not after start {start:%Y-%m-%d}")
        return start, end

    def expand(self) -> List[Dict[str, Any]]:
        """Driver label -> value, one dict per combination."""
        if not self.drivers:
            return [{}]
        labels = [d.label for d in self.drivers]
        if self.combine == "zip":
            n = max(len(d.values) for d in self.drivers)
            for d in self.drivers:
                if len(d.values) not in (1, n):
                    raise ScenarioError(
                        f'combine = "zip": driver {d.label} has {len(d.values)} values, '
                        f"the longest sweep has {n}")
            return [{lab: (d.values[i] if d.swept else d.values[0])
                     for lab, d in zip(labels, self.drivers)} for i in range(n)]
        return [dict(zip(labels, combo)) for combo in itertools.product(*(d.values for d in self.drivers))]

    def reference_values(self) -> Dict[str, Any]:
        """Every driver at its neutral value: the paired reference run."""
        return {d.label: d.neutral() for d in self.drivers if d.neutral() is not None}

    def check_against(self, sim) -> None:
        """What only the study can tell: organisms, parameter keys,
        separable pulse loads, the volume method."""
        from . import evaluator as _ev
        for d in self.drivers:
            if d.what == "remove":
                if not _find_organisms(sim, d.options["organism"]):
                    names = sorted(_organism_names(sim))
                    close = difflib.get_close_matches(d.options["organism"], names, n=3)
                    raise ScenarioError(
                        f"driver remove: unknown organism {d.options['organism']!r}"
                        + (f" (did you mean {', '.join(map(repr, close))}?)" if close else "")
                        + f"; the study has {len(names)} organisms")
            elif d.what == "parameter":
                trial = copy.deepcopy(sim)
                try:
                    _ev.apply_vector({None: trial}, _ev.Vector({d.options["key"]: float(d.values[0])}))
                except (KeyError, ValueError) as exc:
                    raise ScenarioError(f"driver parameter: {exc}") from None
            elif d.what == "pulse":
                for k in d.options["loads"]:
                    if k in ("NH4", "NO3") and _total_n_slots(sim):
                        raise ScenarioError(
                            f"driver pulse: {k} cannot be pulsed alone in this study: its N loadings "
                            "are given as total N, split between ammonia and nitrate by the model; "
                            "pulse N instead")
            elif d.what in ("flow", "level") and sim.env.volume_method == "manning":
                raise ScenarioError(f"driver {d.what}: not available for a Manning-equation volume")


def add_years(t: datetime, n: int) -> datetime:
    try:
        return t.replace(year=t.year + n)
    except ValueError:              # 29 February
        return t.replace(year=t.year + n, day=28)


def _driver(raw: Mapping[str, Any], i: int, seen: Dict[str, int]) -> Driver:
    where = f"driver {i + 1}"
    if "what" not in raw:
        raise ScenarioError(f"{where}: missing 'what' (one of {', '.join(DRIVERS)})")
    what = raw["what"]
    if what not in DRIVERS:
        close = difflib.get_close_matches(str(what), DRIVERS, n=1)
        raise ScenarioError(f"{where}: unknown driver {what!r}"
                            + (f" (did you mean {close[0]!r}?)" if close else "")
                            + f"; one of {', '.join(DRIVERS)}")
    where = f"driver {i + 1} ({what})"
    allowed = DRIVER_KEYS[what]
    _unknown([k for k in raw if k != "what"], allowed, where)
    missing = [k for k in allowed if k not in raw]
    if missing:
        raise ScenarioError(f"{where}: missing {', '.join(missing)}")
    opts: Dict[str, Any] = {}
    if what == "pulse":
        loads = raw["loads"]
        if not isinstance(loads, Mapping) or not loads:
            raise ScenarioError(f"{where}: loads must be a table such as {{ P = 5.0 }}")
        _unknown(list(loads), PULSE_LOADS, f"{where} loads")
        opts["loads"] = {k: _number(v, f"{where} loads.{k}") for k, v in loads.items()}
        if any(v < 0 for v in opts["loads"].values()):
            raise ScenarioError(f"{where}: a load multiplier cannot be negative")
        opts["start"] = _as_datetime(raw["start"], f"{where} start")
        days = raw["days"]
        if isinstance(days, bool) or not isinstance(days, int) or days < 1:
            raise ScenarioError(f"{where}: days must be a whole number >= 1, not {days!r}")
        opts["days"] = days
        values: List[Any] = [False, True]
    elif what == "remove":
        if not isinstance(raw["organism"], str) or not raw["organism"].strip():
            raise ScenarioError(f"{where}: organism must be a name")
        opts["organism"] = raw["organism"].strip()
        opts["date"] = _as_datetime(raw["date"], f"{where} date")
        values = [True]
    else:
        key = allowed[0]
        v = raw[key]
        vals = v if isinstance(v, list) else [v]
        if not vals:
            raise ScenarioError(f"{where}: {key} is an empty list")
        values = [_number(x, f"{where} {key}") for x in vals]
        if what != "level" and what != "parameter" and any(x < 0 for x in values):
            raise ScenarioError(f"{where}: a multiplier cannot be negative")
        if len(set(values)) != len(values):
            raise ScenarioError(f"{where}: {key} repeats a value")
        if what == "parameter":
            if not isinstance(raw["key"], str) or raw["key"].count(":") < 1:
                raise ScenarioError(f"{where}: key must be a parameter key such as 'plant:Cryptomonas:kp'")
            opts["key"] = raw["key"]
    n = seen.get(what, 0)
    seen[what] = n + 1
    d = Driver(what, values, opts, index=n if what not in ("parameter", "remove") else 0)
    return d


def _parse_ice(data: Mapping[str, Any], sc: "Scenario", base: Path) -> None:
    """Packet W1: ``ice_dates`` / ``ice_series`` (/ ``ice_series_<segment>``)
    and the Corrected-mode under-ice options."""
    from . import ice as _ice
    per_seg = {k[len("ice_series_"):]: v for k, v in data.items() if k.startswith("ice_series_")}
    if not any(k in data for k in ICE_KEYS) and not per_seg:
        return
    if sc.mode != _modes.CORRECTED:
        raise ScenarioError(f"{', '.join(k for k in data if k.startswith('ice_') or k == 'under_ice_algal_depth_m')}: "
                            'ice options are Corrected mode only (mode = "corrected")')
    if sc.forcing != "as_is" and ("ice_dates" in data or "ice_series" in data or per_seg):
        raise ScenarioError(f"ice_dates/ice_series follow calendar days; forcing.method = {sc.forcing!r} "
                            "reorders the years. Use as_is, or leave the ice to the temperature rule")
    opts = dict(light_transmission=data.get("ice_light_transmission"),
                algal_depth=data.get("under_ice_algal_depth_m"),
                fraction_threshold=data.get("ice_fraction_threshold"), base=base)
    try:
        sc.ice = _ice.build(data.get("ice_dates"), data.get("ice_series"), **opts)
        for seg, p in per_seg.items():
            sc.ice_segments[seg] = _ice.build(None, p, **opts)
    except (ValueError, OSError) as exc:
        raise ScenarioError(f"ice: {exc}") from None
    sc.ice_files = [Path(x.path) for x in [sc.ice, *sc.ice_segments.values()] if x.path]


def parse(data: Mapping[str, Any], path: Optional[Path] = None) -> Scenario:
    """A scenario from the TOML's data (``path`` resolves relative files)."""
    base = path.parent if path is not None else Path.cwd()
    _unknown([k for k in data if not k.startswith("ice_series_")], TOP_KEYS, "scenario")
    if "study" not in data:
        raise ScenarioError("scenario: missing 'study' (the study file, relative to the scenario file)")
    study = Path(data["study"])
    study = study if study.is_absolute() else base / study
    if not study.exists():
        raise ScenarioError(f"study: file not found: {study}")
    try:
        mode = _modes.check(data.get("mode"))
    except ValueError as exc:
        raise ScenarioError(f"mode: {exc}") from None
    sc = Scenario(path=path, study=study, mode=mode, name=str(data.get("name") or (path.stem if path else "")),
                  raw=dict(data))
    period = data.get("period", {})
    if not isinstance(period, Mapping):
        raise ScenarioError("period must be a table such as { start = 2020-10-15, years = 30 }")
    _unknown(list(period), PERIOD_KEYS, "period")
    if "years" in period and "end" in period:
        raise ScenarioError("period: give years or end, not both")
    if "start" in period:
        sc.start = _as_datetime(period["start"], "period.start")
    if "years" in period:
        y = period["years"]
        if isinstance(y, bool) or not isinstance(y, int) or y < 1:
            raise ScenarioError(f"period.years must be a whole number >= 1, not {y!r}")
        sc.years = y
    if "end" in period:
        sc.end = _as_datetime(period["end"], "period.end")
    forcing = data.get("forcing", {})
    if not isinstance(forcing, Mapping):
        raise ScenarioError("forcing must be a table such as { method = \"as_is\" }")
    _unknown(list(forcing), FORCING_KEYS, "forcing")
    sc.forcing = forcing.get("method", "as_is")
    if sc.forcing not in FORCING_METHODS:
        raise ScenarioError(f"forcing.method: {sc.forcing!r} is not one of {', '.join(FORCING_METHODS)}")
    for k in ("seed", "replicates"):
        if k in forcing:
            v = forcing[k]
            if isinstance(v, bool) or not isinstance(v, int) or v < (1 if k == "replicates" else 0):
                raise ScenarioError(f"forcing.{k} must be a whole number{' >= 1' if k == 'replicates' else ''}")
            setattr(sc, k, v)
    if sc.replicates > 1 and sc.forcing != "resample_years":
        raise ScenarioError("forcing.replicates > 1 needs method = \"resample_years\" (the others are deterministic)")
    if "years_file" in forcing:
        if sc.forcing != "resample_years":
            raise ScenarioError("forcing.years_file is used only by method = \"resample_years\"")
        yf = Path(forcing["years_file"])
        sc.years_file = yf if yf.is_absolute() else base / yf
        if not sc.years_file.exists():
            raise ScenarioError(f"forcing.years_file: file not found: {sc.years_file}")
    _parse_ice(data, sc, base)
    if "segments" in data:
        seg = data["segments"]
        if not isinstance(seg, list) or not all(isinstance(s, str) for s in seg) or not seg:
            raise ScenarioError('segments must be a list of segment ids, or ["all"]')
        sc.segments = None if seg == ["all"] else seg
    sc.combine = data.get("combine", "factorial")
    if sc.combine not in ("factorial", "zip"):
        raise ScenarioError(f'combine must be "factorial" or "zip", not {sc.combine!r}')
    raw_drivers = data.get("driver", [])
    if not isinstance(raw_drivers, list):
        raise ScenarioError("driver must be an array of tables: write each as [[driver]]")
    seen: Dict[str, int] = {}
    sc.drivers = [_driver(d, i, seen) for i, d in enumerate(raw_drivers)]
    labels = [d.label for d in sc.drivers]
    dup = sorted({x for x in labels if labels.count(x) > 1})
    if dup:
        raise ScenarioError(f"driver: {', '.join(dup)} given twice")
    if sc.combine == "zip":
        sc.expand()                 # checks the sweep lengths
    if "parameter_sets" in data:
        ps = Path(data["parameter_sets"])
        sc.parameter_sets = ps if ps.is_absolute() else base / ps
        if not sc.parameter_sets.exists():
            raise ScenarioError(f"parameter_sets: file not found: {sc.parameter_sets}")
    th = data.get("thresholds", {})
    if not isinstance(th, Mapping):
        raise ScenarioError("[thresholds] must be a table")
    sc.thresholds = dict(th)
    rd = data.get("readiness", {})
    if not isinstance(rd, Mapping):
        raise ScenarioError("[readiness] must be a table")
    _unknown(list(rd), READINESS_KEYS, "readiness")
    for k in READINESS_KEYS:
        if k in rd:
            if not isinstance(rd[k], bool):
                raise ScenarioError(f"readiness.{k} must be true or false")
            setattr(sc, k, rd[k])
    if "budget" in data:
        raise ScenarioError("budget: write it as readiness.budget")
    if "observations" in data:
        obs = data["observations"]
        if obs != "embedded":
            p = Path(obs)
            p = p if p.is_absolute() else base / p
            if not p.exists():
                raise ScenarioError(f"observations: file not found: {p}")
            obs = str(p)
        sc.observations = obs
    return sc


def load(path) -> Scenario:
    path = Path(path)
    if not path.exists():
        raise ScenarioError(f"scenario file not found: {path}")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ScenarioError(f"{path.name}: not valid TOML: {exc}") from None
    sc = parse(data, path)
    if sc.thresholds:
        from . import readiness as _rd
        try:
            _rd.thresholds(sc.thresholds)       # an unknown name fails now, not after the runs
        except ValueError as exc:
            raise ScenarioError(str(exc)) from None
    return sc


# ---------------------------------------------------------------------------
# The drivers
# ---------------------------------------------------------------------------

def _organism_names(sim) -> List[str]:
    from .state import Animal, Plant
    out = []
    for sv in sim.state_vars:
        if isinstance(sv, (Plant, Animal)):
            out.append(sv.name)
            if sv.params is not None and sv.params.name:
                out.append(sv.params.name)
    return out


def _find_organisms(sim, name: str) -> list:
    from .state import Animal, Plant
    return [sv for sv in sim.state_vars if isinstance(sv, (Plant, Animal))
            and (sv.name == name or (sv.params is not None and sv.params.name == name))]


def _nutrient_sv(sim, kind: str):
    from .nutrient_cycling import _find
    return _find(sim.state_vars, kind)


def _total_n_slots(sim) -> bool:
    from . import classify as _classify
    no3 = _nutrient_sv(sim, _classify.KIND_NITRATE)
    flags = getattr(no3, "nutrient_flags", None) if no3 is not None else None
    return bool(flags and (flags.inflow or flags.point_source or flags.nonpoint_source))


def _scale_record(rec, factor: float) -> None:
    if rec is None:
        return
    for slot in rec.slots():
        slot.scale *= factor    # not MultLdg: a control run resets that (MW1)


def load_records(sim, what: str) -> List[Tuple[str, object]]:
    """(description, LoadingRecord) of what ``P_load``/``PO4_load``/
    ``N_load``/``organic_load``/a pulse key scales."""
    from . import classify as _classify
    from .state import Animal, Plant
    out: List[Tuple[str, object]] = []
    di = sim.env.detrital_input
    if what in ("P_load", "P"):
        po4 = _nutrient_sv(sim, _classify.KIND_PHOSPHORUS)
        if po4 is not None:
            out.append((po4.name, po4.loadings))
        if di is not None:
            out.append(("detrital input", di.load))
        out += [(sv.name, sv.loadings) for sv in sim.state_vars
                if isinstance(sv, (Plant, Animal)) and getattr(sv, "loadings", None) is not None]
    elif what in ("PO4_load", "PO4"):
        po4 = _nutrient_sv(sim, _classify.KIND_PHOSPHORUS)
        if po4 is not None:
            if getattr(po4, "use_total_p", False):
                raise ScenarioError(
                    f"{what}: the phosphate loading of this study carries total P (Total-P flags set), "
                    "so its dissolved part cannot be scaled alone; use P_load, or give the dissolved "
                    "phosphate load without the Total-P flags")
            out.append((po4.name, po4.loadings))
    elif what in ("N_load", "N", "NH4", "NO3"):
        kinds = {"N_load": ("nitrate", "ammonia"), "N": ("nitrate", "ammonia"),
                 "NH4": ("ammonia",), "NO3": ("nitrate",)}[what]
        for kind in kinds:
            sv = _nutrient_sv(sim, kind)
            if sv is not None:
                out.append((sv.name, sv.loadings))
    elif what in ("organic_load", "organic"):
        if di is not None:
            out.append(("detrital input", di.load))
    elif what == "TSS":
        out += [(sv.name, sv.loadings) for sv in sim.state_vars
                if getattr(getattr(sv, "structure", None), "kind", None)
                in (_classify.KIND_SOLIDS, _classify.KIND_SUSP_SEDIMENT)
                and getattr(sv, "loadings", None) is not None]
    return [(d, r) for d, r in out if r is not None]


def _scale_loads(sim, what: str, factor: float) -> str:
    recs = load_records(sim, what)
    for _, rec in recs:
        _scale_record(rec, factor)
    if not recs:
        raise ScenarioError(f"{what}: the study has no such loading")
    return f"{what} x{factor:g}: " + ", ".join(d for d, _ in recs)


def _series_at(env, series, t) -> float:
    return env._get_series_value(series, t)


def _days(start: datetime, end: datetime):
    t = start
    while t <= end:
        yield t
        t += timedelta(days=1)


def _volume_sv(sim):
    from .state import WaterVolume
    return next((sv for sv in sim.state_vars if isinstance(sv, WaterVolume)), None)


def volume_path(sim, start: datetime, end: datetime) -> Dict[datetime, float]:
    """The study's own daily water volume (m3) over the run, from its
    method: Known values as given, a constant volume, or the dynamic water
    balance of its inflow, discharge and evaporation (flows are constant
    within a day, so the daily balance is the integral)."""
    env = sim.env
    method = env.volume_method
    vol = _volume_sv(sim)
    v0 = vol.value if vol is not None else env.seg_volume()
    if method == "known_values" and env.known_volume_series:
        return {t: _series_at(env, env.known_volume_series, t) for t in _days(start, end)}
    if method == "constant":
        return {t: v0 for t in _days(start, end)}
    if method == "dynamic":
        out, v = {}, v0
        for t in _days(start, end):
            out[t] = v
            v += (_series_at(env, env.inflow_series, t) - _series_at(env, env.outflow_series, t)
                  - env.evaporation(t))
        return out
    raise ScenarioError(f"level: volume method {method!r} has no volume path")


def _apply_level(sim, offset: float, window) -> str:
    env = sim.env
    area = env.area or 0.0
    if area <= 0:
        raise ScenarioError("level: the study has no surface area")
    start, end = window
    base = volume_path(sim, start, end)
    shifted = {t: v + area * offset for t, v in base.items()}
    low = min(shifted.values())
    if low <= 0:
        raise ScenarioError(f"level {offset:+g} m: the volume would fall to {low:.3g} m3")
    was = env.volume_method
    env.volume_method = "known_values"
    env.known_volume_series = shifted
    vol = _volume_sv(sim)
    if vol is not None:
        vol.value = shifted[start] if start in shifted else vol.value + area * offset
        env.volume = vol.value          # the volume the first day's rates use
    note = f"level {offset:+g} m: volume + {area * offset:.4g} m3"
    if was != "known_values":
        note += f" (volume method switched from {was} to known values for this run)"
    return note


def _apply_flow(sim, factor: float) -> str:
    env = sim.env
    inflow = env.inflow_series or {}
    outflow = env.outflow_series or {}
    env.inflow_series = {t: v * factor for t, v in inflow.items()}
    if outflow:
        dates = sorted(set(inflow) | set(outflow))
        env.outflow_series = {t: _series_at(env, outflow, t) + (factor - 1.0) * _series_at(env, inflow, t)
                              for t in dates}
    return f"flow x{factor:g}: inflow x{factor:g}, discharge + {factor - 1:+g} x inflow (volume unchanged)"


def chain_on_day(sim, hook: Callable) -> None:
    """Add ``hook(sim, t)`` to the simulation's day hook, after any already
    there."""
    old = sim.on_day
    if old is None:
        sim.on_day = hook
    else:
        def both(s, t, _a=old, _b=hook):
            _a(s, t)
            _b(s, t)
        sim.on_day = both


class _Remove:
    def __init__(self, organism: str, when: datetime):
        self.organism, self.when, self.done = organism, when, False

    def __call__(self, sim, t) -> None:
        if t < self.when:
            return
        if not self.done:
            for sv in _find_organisms(sim, self.organism):
                _scale_record(getattr(sv, "loadings", None), 0.0)
            self.done = True
        for svs in (sim.state_vars, getattr(sim, "hypo_vars", None) or []):
            for sv in svs:
                if sv.name in {x.name for x in _find_organisms(sim, self.organism)}:
                    sv.value = 0.0


class _Pulse:
    """Multiplies the named loads by their factor on the days
    [start, start + days)."""

    def __init__(self, sim, loads: Mapping[str, float], start: datetime, days: int):
        self.start, self.end = start, start + timedelta(days=days)
        self.slots: List[Tuple[object, float, float]] = []      # slot, base scale, factor
        self.tss: Optional[Tuple[float, float]] = None
        for key, factor in loads.items():
            recs = load_records(sim, key)
            for _, rec in recs:
                for slot in rec.slots():
                    self.slots.append((slot, slot.scale, factor))
            if key == "TSS" and sim.env.tss_forcing_mode != "none":
                self.tss = (sim.env.driver_mult.get("TSS", 1.0), factor)
            elif not recs:
                raise ScenarioError(f"pulse: the study has no {key} loading")
        self.on = False

    def __call__(self, sim, t) -> None:
        on = self.start <= t < self.end
        if on == self.on:
            return
        self.on = on
        for slot, base, factor in self.slots:
            slot.scale = base * factor if on else base
        if self.tss is not None:
            base, factor = self.tss
            sim.env.driver_mult["TSS"] = base * factor if on else base


def apply_driver(sim, driver: Driver, value: Any, window) -> Optional[str]:
    """Change ``sim`` for one driver at one of its values; returns a note
    (None when the value changes nothing). ``window`` is the run's
    (start, end)."""
    what = driver.what
    if value == driver.neutral() and what != "remove":
        return None
    if what in ("P_load", "PO4_load", "N_load", "organic_load"):
        return _scale_loads(sim, what, value)
    if what == "flow":
        return _apply_flow(sim, value)
    if what == "level":
        return _apply_level(sim, value, window)
    if what == "parameter":
        from . import evaluator as _ev
        try:
            _ev.apply_vector({None: sim}, _ev.Vector({driver.options["key"]: float(value)}))
        except (KeyError, ValueError) as exc:
            raise ScenarioError(f"parameter: {exc}") from None
        return f"{driver.options['key']} = {value:g}"
    if what == "remove":
        if not _find_organisms(sim, driver.options["organism"]):
            raise ScenarioError(f"remove: unknown organism {driver.options['organism']!r}")
        chain_on_day(sim, _Remove(driver.options["organism"], driver.options["date"]))
        return f"{driver.options['organism']} removed from {driver.options['date']:%Y-%m-%d}"
    if what == "pulse":
        o = driver.options
        chain_on_day(sim, _Pulse(sim, o["loads"], o["start"], o["days"]))
        loads = ", ".join(f"{k} x{v:g}" for k, v in o["loads"].items())
        return f"pulse {loads} for {o['days']} d from {o['start']:%Y-%m-%d}"
    raise ScenarioError(f"unknown driver {what!r}")


def apply_drivers(sim, scenario: Scenario, values: Mapping[str, Any], window) -> List[str]:
    """Every driver at its value in ``values`` (label -> value); pulses
    last, so they multiply what the other drivers set."""
    notes = []
    order = sorted(scenario.drivers, key=lambda d: d.what == "pulse")
    for d in order:
        if d.label not in values:
            continue
        note = apply_driver(sim, d, values[d.label], window)
        if note:
            notes.append(note)
    return notes


# ---------------------------------------------------------------------------
# One run (R1.2-R1.3)
# ---------------------------------------------------------------------------

#: the initial-state variants of the readiness check: x this on sediment and biota
VARIANTS = {"main": None, "init_low": 0.5, "init_high": 2.0}


@dataclass
class RunSpec:
    """One run of a scenario: driver values, forcing replicate, parameter
    set (row of ``parameter_sets``) and initial-state variant."""
    values: Dict[str, Any]
    replicate: int = 0
    set_index: Optional[int] = None
    parameter_set: Optional[Dict[str, float]] = None
    variant: str = "main"
    budget: bool = False

    def describe(self) -> Dict[str, Any]:
        return {"values": {k: v for k, v in sorted(self.values.items())}, "replicate": self.replicate,
                "set_index": self.set_index, "parameter_set": self.parameter_set,
                "variant": self.variant, "budget": self.budget}


def scale_initial_state(sim, factor: float) -> int:
    """x ``factor`` on every organism and every sediment state (sedimented
    detritus, the diagenesis bed); returns how many were scaled."""
    from . import classify as _classify
    from .state import Animal, Detritus, Plant
    n = 0
    for sv in sim.state_vars:
        kind = getattr(getattr(sv, "structure", None), "kind", None)
        if (isinstance(sv, (Plant, Animal)) or (isinstance(sv, Detritus) and sv.layer != "water")
                or kind in (_classify.KIND_DIAGENESIS, _classify.KIND_SEDIMENT)):
            sv.value *= factor
            n += 1
    return n


def n_target_years(start: datetime, end: datetime) -> int:
    n = 1
    while add_years(start, n) <= end:
        n += 1
    return n


@dataclass
class Prepared:
    sim: Any
    window: Tuple[datetime, datetime]
    notes: List[str]
    sequence: Optional[List[str]]
    forcing_counts: Optional[Dict[str, int]]


def prepare(scenario: Scenario, spec: RunSpec, template=None) -> Prepared:
    """A simulation ready to run ``spec``: forcing years, then the parameter
    set, the initial-state variant and the drivers. ``template`` is the
    parsed (env, state_vars) to copy (parsed here if None)."""
    from . import evaluator as _ev
    from . import forcing as _fc
    from .core import Simulation

    env, svs = template if template is not None else Simulation.parse_scenario(str(scenario.study))
    sim = Simulation.from_parsed(env, svs).set_mode(scenario.mode)
    setup = sim.env.setup
    window = scenario.window(setup.first_day, setup.last_day)
    if scenario.ice is not None:            # packet W1
        from . import ice as _ice
        _ice.set_ice(sim, scenario.ice)
        scenario.ice.warn_uncovered(window[0].date(), window[1].date())
    if window[0] < setup.first_day and scenario.forcing == "as_is":
        raise ScenarioError(f"period.start {window[0]:%Y-%m-%d} is before the study's first day "
                            f"{setup.first_day:%Y-%m-%d}")
    notes: List[str] = []
    seq = counts = None
    if scenario.forcing != "as_is":
        study_years = _fc.source_years(setup.first_day, setup.last_day)
        if (window[0].month, window[0].day) != (setup.first_day.month, setup.first_day.day):
            raise ScenarioError(f"forcing {scenario.forcing}: period.start {window[0]:%Y-%m-%d} must fall on "
                                f"the study's start day ({setup.first_day:%m-%d}), where forcing years begin")
        pool = list(study_years)
        if scenario.years_file is not None:
            pool += _fc.read_years_file(scenario.years_file, setup.first_day)
            _fc.check_external(pool, sim)
        n = n_target_years(*window)
        years = _fc.sequence(scenario.forcing, pool, study_years, window[0], n,
                             scenario.seed, spec.replicate)
        counts = _fc.apply(sim, window[0], years, study_years)
        seq = [y.label for y in years]
    if spec.parameter_set:
        try:
            _ev.apply_vector({None: sim}, _ev.Vector(dict(spec.parameter_set)))
        except (KeyError, ValueError) as exc:
            raise ScenarioError(f"parameter set {spec.set_index}: {exc}") from None
        notes.append(f"parameter set {spec.set_index}")
    factor = VARIANTS.get(spec.variant)
    if factor is not None:
        k = scale_initial_state(sim, factor)
        notes.append(f"initial state x{factor:g} on {k} organism and sediment states")
    notes += apply_drivers(sim, scenario, spec.values, window)
    return Prepared(sim, window, notes, seq, counts)


# -- what a run writes ------------------------------------------------------

DAILY_COLUMNS = ("TP_mg_l", "TN_mg_l", "chla_ug_l", "O2_epi_mg_l", "O2_bottom_mg_l", "PO4_mg_l",
                 "NO3_mg_l", "NH4_mg_l", "secchi_m", "volume_m3", "outflow_m3_d", "sed_P_store_kg",
                 "dominant_alga", "dominant_share", "P_lim", "N_lim", "stratified")


class _Collector:
    """Reads, never writes: each day's starting state (the row the run
    records for that day) -> Secchi, the sediment P store, the phytoplankton
    nutrient limitation, the bottom-water O2, the total volume."""

    def __init__(self):
        self.rows: Dict[datetime, Dict[str, Any]] = {}

    def __call__(self, sim, t) -> None:
        from . import algae as _al
        from . import classify as _classify
        from . import p_ledger as _pl
        from .nutrient_cycling import _find
        from .photosynthesis import nutrient_limit, secchi_depth
        from .state import Detritus, Plant

        env, svs = sim.env, sim.state_vars
        corrected = _modes.is_corrected(env)
        row: Dict[str, Any] = {}
        try:
            row["secchi_m"] = secchi_depth(_al._water_column_extinction(None, t, env, svs))
        except Exception:                       # no light-climate inputs: no Secchi
            row["secchi_m"] = None
        store = 0.0
        for sv in svs:
            kind = getattr(getattr(sv, "structure", None), "kind", None)
            if (isinstance(sv, Detritus) and sv.layer != "water") or kind == _classify.KIND_DIAGENESIS:
                pv = _pl.p_content_and_volume(sv, env)
                if pv is not None:
                    store += pv[0] * sv.value * pv[1] * 1e-3
        row["sed_P_store_kg"] = store
        po4 = _find(svs, _classify.KIND_PHOSPHORUS)
        no3 = _find(svs, _classify.KIND_NITRATE)
        nh4 = _find(svs, _classify.KIND_AMMONIA)
        p = po4.value if po4 is not None else 0.0
        din = (no3.value if no3 is not None else 0.0) + (nh4.value if nh4 is not None else 0.0)
        phyto = [sv for sv in svs if isinstance(sv, Plant) and sv.params is not None
                 and sv.params.plant_type == "Phytoplankton"]
        total = sum(max(sv.value, 0.0) for sv in phyto)
        if total > 0:
            lead = max(phyto, key=lambda sv: sv.value)
            row["dominant_alga"], row["dominant_share"] = lead.name, lead.value / total
            pl = nl = 0.0
            for sv in phyto:
                w = max(sv.value, 0.0) / total
                pl += w * nutrient_limit(p, sv.params.kp or 0.0, corrected=corrected)
                nl += w * nutrient_limit(din, sv.params.kn or 0.0, corrected=corrected)
            row["P_lim"], row["N_lim"] = pl, nl
        else:
            row["dominant_alga"], row["dominant_share"], row["P_lim"], row["N_lim"] = "", None, None, None
        vol = _volume_sv(sim)
        row["volume_m3"] = vol.value if vol is not None else env.seg_volume()
        row["stratified"] = bool(getattr(env, "is_stratified", False))
        self.rows[t] = row


def _o2_name(sim) -> Optional[str]:
    from . import classify as _classify
    from .nutrient_cycling import _find
    sv = _find(sim.state_vars, _classify.KIND_OXYGEN)
    return sv.name if sv is not None else None


def daily_table(sim, series, collector: _Collector) -> List[Dict[str, Any]]:
    """One dict per day of the run, the ``DAILY_COLUMNS``."""
    from . import classify as _classify
    from .nutrient_cycling import _find
    s = series.series
    names = {k: (_find(sim.state_vars, kind).name if _find(sim.state_vars, kind) is not None else None)
             for k, kind in (("PO4_mg_l", _classify.KIND_PHOSPHORUS), ("NO3_mg_l", _classify.KIND_NITRATE),
                             ("NH4_mg_l", _classify.KIND_AMMONIA))}
    o2 = _o2_name(sim)
    hypo = {t: v for t, v in (getattr(sim, "hypo_outputs", None) or [])}
    out = []
    for t in sorted(s.get("phosphorus_total_mg_l", {})):
        extra = collector.rows.get(t, {})
        row = {"date": t,
               "TP_mg_l": s["phosphorus_total_mg_l"].get(t), "TN_mg_l": s["nitrogen_total_mg_l"].get(t),
               "chla_ug_l": s["chlorophyll_a_ug_l"].get(t), "O2_epi_mg_l": s["oxygen_mg_l"].get(t)}
        h = hypo.get(t)
        row["O2_bottom_mg_l"] = h.get(o2) if (h and o2 in h) else row["O2_epi_mg_l"]
        for col, name in names.items():
            row[col] = s.get(name, {}).get(t) if name else None
        row["outflow_m3_d"] = s.get("outflow_m3_per_day", {}).get(t)
        for col in ("secchi_m", "volume_m3", "sed_P_store_kg", "dominant_alga", "dominant_share",
                    "P_lim", "N_lim", "stratified"):
            row[col] = extra.get(col)
        out.append(row)
    return out


def organism_table(sim, series) -> Dict[str, Dict[datetime, float]]:
    from .state import Animal, Plant
    return {sv.name: series.series.get(sv.name, {}) for sv in sim.state_vars
            if isinstance(sv, (Plant, Animal)) and sv.name in series.series}


def code_version() -> str:
    """``git describe --tags`` of the port (``evaluator.code_version``: the
    tree's diff hash appended when it is dirty)."""
    from . import evaluator as _ev
    return _ev.code_version()


def _sha256(path) -> str:
    from . import evaluator as _ev
    return _ev.file_sha256(path)


@dataclass
class RunOutput:
    spec: RunSpec
    daily: List[Dict[str, Any]]
    organisms: Dict[str, Dict[datetime, float]]
    provenance: Dict[str, Any]
    budget: Optional[Dict[str, Any]] = None
    series: Any = None


def execute(scenario: Scenario, spec: RunSpec, template=None, keep_series: bool = False) -> RunOutput:
    """Prepare and run one ``spec`` (a single, unlinked study)."""
    import time
    from .regression import run_model_on_simulation

    t0 = time.perf_counter()
    prep = prepare(scenario, spec, template)
    sim = prep.sim
    collector = _Collector()
    chain_on_day(sim, collector)
    audit = None
    if spec.budget:
        from . import budget as _bd
        audit = _bd.start()
    try:
        series = run_model_on_simulation(sim, start=prep.window[0], end=prep.window[1])
    finally:
        if audit is not None:
            from . import budget as _bd
            _bd.stop()
    budget = audit.summary()["budget"] if audit is not None else None
    prov = {
        "version": code_version(), "mode": scenario.mode,
        "study": str(scenario.study), "study_sha256": _sha256(scenario.study),
        "scenario": str(scenario.path) if scenario.path else None,
        "scenario_sha256": _sha256(scenario.path) if scenario.path else None,
        "window": [prep.window[0].isoformat(), prep.window[1].isoformat()],
        "forcing": scenario.forcing, "seed": scenario.seed, "replicate": spec.replicate,
        "sequence": prep.sequence, "forcing_series_rebuilt": prep.forcing_counts,
        "run": spec.describe(), "notes": prep.notes,
        "wall_seconds": time.perf_counter() - t0,
    }
    return RunOutput(spec, daily_table(sim, series, collector), organism_table(sim, series), prov, budget,
                     series if keep_series else None)


def is_linked(scenario: Scenario) -> bool:
    from .linked import is_linked_text
    with open(scenario.study, encoding="latin-1") as fh:
        return is_linked_text(fh.read(4000))


def execute_linked(scenario: Scenario, spec: RunSpec) -> Dict[str, RunOutput]:
    """A linked study: forcing and drivers on every segment that runs (and
    on the links' flows), one output per wanted segment. No budget: the P
    audit follows one segment at a time."""
    import time
    from . import forcing as _fc
    from .linked import LinkedRun, load_linked_study
    from .regression import run_model_on_simulation

    t0 = time.perf_counter()
    linked = load_linked_study(scenario.study)
    linked.model_mode = scenario.mode
    linked.ice, linked.ice_segments = scenario.ice, dict(scenario.ice_segments)   # packet W1
    run = LinkedRun(linked)
    wanted = scenario.segments
    if wanted is None:
        cascade, feedback = linked.cascade_order(), bool(linked.feedback_set())
        wanted = list(cascade) + (linked.feedback_set() if feedback else [])
    else:
        unknown = [s for s in wanted if s not in linked.segments]
        if unknown:
            raise ScenarioError(f"segments: no segment {', '.join(map(repr, unknown))}; "
                                f"the study has {', '.join(linked.segments)}")
        cascade, feedback = linked.needed_for(list(wanted))
    seg_ids = list(cascade) + (linked.feedback_set() if feedback else [])
    sims = {s: run.simulation(s) for s in seg_ids}
    setup = next(iter(sims.values())).env.setup
    window = scenario.window(setup.first_day, setup.last_day)
    seq = None
    if scenario.forcing != "as_is":
        study_years = _fc.source_years(setup.first_day, setup.last_day)
        years = _fc.sequence(scenario.forcing, study_years, study_years, window[0],
                             n_target_years(*window), scenario.seed, spec.replicate)
        seq = [y.label for y in years]
        for i, sim in enumerate(sims.values()):
            _fc.apply(sim, window[0], years, study_years, links=linked.links if i == 0 else ())
    notes: List[str] = []
    collectors = {}
    for s, sim in sims.items():
        if spec.parameter_set:
            from . import evaluator as _ev
            _ev.apply_vector({s: sim}, _ev.Vector(dict(spec.parameter_set)))
        factor = VARIANTS.get(spec.variant)
        if factor is not None:
            scale_initial_state(sim, factor)
        notes += [f"[{s}] {n}" for n in apply_drivers(sim, scenario, spec.values, window)]
        sim.env.setup.first_day, sim.env.setup.last_day = window
        collectors[s] = _Collector()
        chain_on_day(sim, collectors[s])
    run.run(list(wanted) if scenario.segments is not None else None)
    out = {}
    for s in wanted:
        sim = sims[s]
        series = run_model_on_simulation(sim, start=window[0], end=window[1], already_run=True)
        prov = {"version": code_version(), "mode": scenario.mode, "study": str(scenario.study),
                "study_sha256": _sha256(scenario.study), "segment": s,
                "scenario": str(scenario.path) if scenario.path else None,
                "scenario_sha256": _sha256(scenario.path) if scenario.path else None,
                "window": [window[0].isoformat(), window[1].isoformat()], "forcing": scenario.forcing,
                "seed": scenario.seed, "replicate": spec.replicate, "sequence": seq,
                "run": spec.describe(), "notes": notes, "wall_seconds": time.perf_counter() - t0}
        out[s] = RunOutput(spec, daily_table(sim, series, collectors[s]), organism_table(sim, series), prov)
    return out


# ---------------------------------------------------------------------------
# The runner (R1.3)
# ---------------------------------------------------------------------------

def read_parameter_sets(path) -> List[Dict[str, float]]:
    """One dict per row; the columns are evaluator vector keys. A row may
    leave a cell empty (that key keeps the file's value); a column named
    ``set`` (or ``id``) only labels the row."""
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = _csv.DictReader(fh)
        if not reader.fieldnames:
            raise ScenarioError(f"parameter_sets: {Path(path).name} has no header row")
        for i, r in enumerate(reader, start=1):
            row = {}
            for k, v in r.items():
                if k in ("set", "id") or v is None or not str(v).strip():
                    continue
                try:
                    row[k.strip()] = float(v)
                except ValueError:
                    raise ScenarioError(f"parameter_sets row {i}: {k} = {v!r} is not a number") from None
            rows.append(row)
    if not rows:
        raise ScenarioError(f"parameter_sets: {Path(path).name} has no rows")
    return rows


@dataclass
class PlannedRun:
    spec: RunSpec
    key: str
    role: str           # scenario | reference | init_low | init_high


def _canon(x):
    if isinstance(x, float):
        return float(x).hex()
    if isinstance(x, datetime):
        return x.isoformat()
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    return x


def run_key(scenario: Scenario, spec: RunSpec) -> str:
    """Content hash of everything a run's result depends on: the study and
    years file's bytes, the mode, period, forcing, the drivers' definitions
    and values, the replicate, parameter set, variant and the code."""
    drivers = {d.label: {"what": d.what, "options": d.options} for d in scenario.drivers}
    spec_d = {
        "study": _sha256(scenario.study), "mode": scenario.mode,
        "period": [scenario.start, scenario.years, scenario.end], "forcing": scenario.forcing,
        "seed": scenario.seed if scenario.forcing == "resample_years" else None,
        "years_file": _sha256(scenario.years_file) if scenario.years_file else None,
        "segments": scenario.segments, "drivers": drivers, "run": spec.describe(),
        "code": code_version(),
    }
    if scenario.ice is not None:            # packet W1; only when set: older keys stay valid
        spec_d["ice"] = {"settings": scenario.ice.describe(), "files": [_sha256(p) for p in scenario.ice_files],
                         "segments": sorted(scenario.ice_segments)}
    blob = _json.dumps(_canon(spec_d), sort_keys=True)
    return _hashlib.sha256(blob.encode()).hexdigest()[:20]


def plan(scenario: Scenario) -> List[PlannedRun]:
    """Every run of the scenario: sweeps x replicates x parameter sets, the
    paired reference (all drivers neutral) when the sweep lacks it, and the
    two initial-state runs per parameter set (replicate 0)."""
    sets: List[Optional[Dict[str, float]]] = [None]
    if scenario.parameter_sets is not None:
        sets = read_parameter_sets(scenario.parameter_sets)
    combos = scenario.expand()
    ref = scenario.reference_values()
    removes = any(d.what == "remove" for d in scenario.drivers)     # no neutral value: never the reference

    def is_ref(c) -> bool:
        return not removes and all(c.get(k) == v for k, v in ref.items())

    has_ref = any(is_ref(c) for c in combos)
    out: List[PlannedRun] = []
    for si, ps in enumerate(sets):
        idx = si if scenario.parameter_sets is not None else None
        for rep in range(scenario.replicates):
            for c in combos:
                spec = RunSpec(dict(c), rep, idx, ps, "main", budget=scenario.budget and is_ref(c))
                out.append(PlannedRun(spec, run_key(scenario, spec), "reference" if is_ref(c) else "scenario"))
            if not has_ref:
                spec = RunSpec(dict(ref), rep, idx, ps, "main", budget=scenario.budget)
                out.append(PlannedRun(spec, run_key(scenario, spec), "reference"))
        if scenario.initial_state:
            for variant in ("init_low", "init_high"):
                spec = RunSpec(dict(ref), 0, idx, ps, variant)
                out.append(PlannedRun(spec, run_key(scenario, spec), variant))
    return out


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d")
    return str(v)


def _write_csv(path: Path, header: Sequence[str], rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = _csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([_fmt(x) for x in r])


NUMERIC = tuple(c for c in DAILY_COLUMNS if c not in ("dominant_alga", "stratified"))


def year_summaries(daily: List[Dict[str, Any]], start: datetime) -> List[Dict[str, Any]]:
    """Per run year (from the start day): annual and June-August means of
    the numeric daily columns, the summer minimum of the bottom O2, and
    whether the year (and its summer) is complete."""
    out = []
    i = 0
    by_year: Dict[int, List[Dict[str, Any]]] = {}
    for r in daily:
        while r["date"] >= add_years(start, i + 1):
            i += 1
        by_year.setdefault(i, []).append(r)
    for i, rows in sorted(by_year.items()):
        ys = add_years(start, i)
        n_days = (add_years(start, i + 1) - ys).days

        def mean(rs, c):
            xs = [r[c] for r in rs if isinstance(r.get(c), (int, float)) and not isinstance(r.get(c), bool)
                  and math.isfinite(r[c])]
            return sum(xs) / len(xs) if xs else None
        summer = [r for r in rows if r["date"].month in (6, 7, 8)]
        o2 = [r["O2_bottom_mg_l"] for r in summer if isinstance(r.get("O2_bottom_mg_l"), (int, float))]
        out.append({
            "year": i, "start": ys.strftime("%Y-%m-%d"), "days": len(rows), "complete": len(rows) >= n_days - 1,
            "summer_days": len(summer), "summer_complete": len(summer) >= 92,
            "annual": {c: mean(rows, c) for c in NUMERIC},
            "summer": {c: mean(summer, c) for c in NUMERIC},
            "summer_min_O2_bottom": min(o2) if o2 else None,
        })
    return out


def _save(run_dir: Path, outputs: Dict[Optional[str], RunOutput], window_start: datetime) -> None:
    """Write a finished run; ``provenance.json`` last, atomically, marks it
    done (a run without it is redone on resume)."""
    tmp = run_dir.with_name(run_dir.name + ".tmp")
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    provs = {}
    for seg, o in outputs.items():
        sfx = f"_{seg}" if seg is not None else ""
        _write_csv(tmp / f"daily{sfx}.csv", ("date",) + DAILY_COLUMNS,
                   ([r["date"]] + [r.get(c) for c in DAILY_COLUMNS] for r in o.daily))
        names = list(o.organisms)
        dates = sorted({t for s in o.organisms.values() for t in s})
        _write_csv(tmp / f"organisms{sfx}.csv", ["date"] + names,
                   ([t] + [o.organisms[n].get(t) for n in names] for t in dates))
        with open(tmp / f"summary{sfx}.json", "w") as fh:
            _json.dump(year_summaries(o.daily, window_start), fh, indent=1)
        if o.budget is not None:
            with open(tmp / f"budget{sfx}.json", "w") as fh:
                _json.dump(o.budget, fh, indent=1, default=str)
        provs[seg or ""] = o.provenance
    with open(tmp / "provenance.json", "w") as fh:
        _json.dump(provs if len(provs) > 1 or "" not in provs else provs[""], fh, indent=1, default=str)
    if run_dir.exists():
        import shutil
        shutil.rmtree(run_dir)
    _os.replace(tmp, run_dir)


def _worker(args) -> Tuple[str, Optional[str], float]:
    """Run one planned run in a worker process; (key, error or None, seconds)."""
    import time
    import traceback
    scenario_path, overrides, key, spec_d, out_dir = args
    t0 = time.perf_counter()
    try:
        scenario = load(scenario_path)
        for k, v in overrides.items():
            setattr(scenario, k, v)
        spec = RunSpec(**spec_d)
        if is_linked(scenario):
            outputs: Dict[Optional[str], RunOutput] = dict(execute_linked(scenario, spec))
        else:
            outputs = {None: execute(scenario, spec, _template(scenario))}
        start = datetime.fromisoformat(next(iter(outputs.values())).provenance["window"][0])
        _save(Path(out_dir) / "runs" / key, outputs, start)
        return key, None, time.perf_counter() - t0
    except Exception as exc:
        err = Path(out_dir) / "runs" / f"{key}.error.txt"
        err.parent.mkdir(parents=True, exist_ok=True)
        err.write_text(traceback.format_exc())
        return key, f"{type(exc).__name__}: {exc}", time.perf_counter() - t0


_TEMPLATES: Dict[str, Any] = {}


def _template(scenario: Scenario):
    """The parsed study, once per process (``from_parsed`` copies it)."""
    from .core import Simulation
    key = _sha256(scenario.study)
    if key not in _TEMPLATES:
        _TEMPLATES[key] = Simulation.parse_scenario(str(scenario.study))
    return _TEMPLATES[key]


def default_workers() -> int:
    return max(1, min(16, _os.cpu_count() or 1))


def run(scenario_path, out_dir=None, workers: Optional[int] = None, log=print,
        overrides: Optional[Dict[str, Any]] = None) -> Path:
    """Run every planned run of a scenario not already in ``out_dir``
    (resuming an interrupted set), in a process pool. Returns ``out_dir``."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp

    scenario_path = Path(scenario_path).resolve()
    scenario = load(scenario_path)
    overrides = dict(overrides or {})
    for k, v in overrides.items():
        setattr(scenario, k, v)
    if not is_linked(scenario):
        from .core import Simulation
        scenario.check_against(Simulation.from_parsed(*_template(scenario)))
    out = Path(out_dir) if out_dir else scenario_path.with_name(scenario_path.stem + "_runs")
    (out / "runs").mkdir(parents=True, exist_ok=True)
    runs = plan(scenario)
    index = [{"key": r.key, "role": r.role, **r.spec.describe()} for r in runs]
    meta = {"scenario": str(scenario_path), "scenario_sha256": _sha256(scenario_path),
            "study": str(scenario.study), "mode": scenario.mode, "forcing": scenario.forcing,
            "seed": scenario.seed, "replicates": scenario.replicates, "version": code_version(),
            "overrides": overrides, "runs": index}
    with open(out / "plan.json", "w") as fh:
        _json.dump(meta, fh, indent=1, default=str)
    todo = [r for r in runs if not (out / "runs" / r.key / "provenance.json").exists()]
    log(f"{len(runs)} runs, {len(runs) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return out
    n = min(workers or default_workers(), 16, len(todo))
    jobs = [(str(scenario_path), overrides, r.key, r.spec.describe(), str(out)) for r in todo]
    failed = []
    if n == 1:
        results = (_worker(j) for j in jobs)
        for i, (key, err, secs) in enumerate(results, 1):
            log(f"[{i}/{len(jobs)}] {key} {'FAILED: ' + err if err else 'done'} ({secs:.0f} s)")
            if err:
                failed.append(key)
    else:
        # fork where there is one: spawn re-imports the caller's __main__, which
        # fails from a notebook, stdin or an unguarded script
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with ProcessPoolExecutor(max_workers=n, mp_context=ctx) as pool:
            futs = [pool.submit(_worker, j) for j in jobs]
            try:
                for i, f in enumerate(as_completed(futs), 1):
                    key, err, secs = f.result()
                    log(f"[{i}/{len(jobs)}] {key} {'FAILED: ' + err if err else 'done'} ({secs:.0f} s)")
                    if err:
                        failed.append(key)
            except KeyboardInterrupt:
                pool.shutdown(cancel_futures=True)
                raise
    if failed:
        log(f"{len(failed)} run(s) failed; see runs/<key>.error.txt; run again to retry them")
    return out


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="python -m aquatox.scenarios",
                                description="Run a scenario set (R1) and write its readiness report.")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run every scenario of a TOML file (resumes)")
    r.add_argument("scenario")
    r.add_argument("--workers", type=int, default=None,
                   help=f"parallel runs (default min(16, cores) = {default_workers()}; at most 16)")
    r.add_argument("--out", default=None, help="output directory (default: <scenario>_runs next to it)")
    r.add_argument("--report", action="store_true", help="write the readiness report when done")
    rep = sub.add_parser("report", help="write readiness_report.md for a run directory")
    rep.add_argument("dir")
    a = p.parse_args(argv)
    try:
        if a.command == "run":
            if a.workers is not None and not 1 <= a.workers <= 16:
                p.error("--workers must be between 1 and 16 (the machine is shared)")
            out = run(a.scenario, a.out, a.workers)
            print(f"results in {out}")
            if a.report:
                from . import readiness as _rd
                print(f"report: {_rd.write_report(out)}")
        else:
            from . import readiness as _rd
            print(f"report: {_rd.write_report(a.dir)}")
    except (ScenarioError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
