# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Packet R2 A3.4: the campaign spec, its JSON Schema and the guards.

A spec is TOML or JSON (``docs/calibration.md`` documents
every field; ``SCHEMA`` is its JSON Schema, also written to
``docs/calibration/campaign_spec.schema.json``)::

    lake = "lake_a"                      # evaluation database family
    label = "morris-1"                    # optional, short
    study = "my_lake.txt"        # copied into the campaign at submit
    mode = "aquatox"
    observations = "observations.csv"   # HERTTA format, or "embedded"

    [model]                               # optional (packet R4)
    layer1_solver = "exponential"         # dynamic diagenesis layer 1: "explicit" (default) or "exponential"
    vertical_dispersion = 1.0             # packet VD1, Corrected only: "aquatox" (default), "temperature" or m2/d

    [fit]
    start = "2011-01-01"
    end = "2018-12-31"
    [validation]                          # required; must not overlap the fit
    start = "2019-01-01"
    end = "2022-12-31"

    [targets]
    names = ["TP", "TN", "Chl-a", "O2"]
    layers = "surface"                    # or "surface_and_hypolimnion"

    [[parameter]]
    name = "algal_pmax"
    keys = ["group:phytoplankton.*:p_max"]   # port keys; * and ? match
    lower = 0.7
    upper = 1.4

    [algorithm]
    name = "morris"                       # morris | lhs | nsga2 | de | lm
    evaluations = 60                      # the budget, baseline included
    seed = 1
    r = 4

    [constraints]
    created_p_max = 0.01                  # created P <= 1 % of the P load
    viability_chla_min = 1.0              # ug/L, fit-window surface mean

    [[constraint]]                        # packet R3.2, repeatable
    name = "no_single_taxon"
    kind = "share_max"
    group = "phytoplankton"
    season = "growing"
    value = 0.90
    mode = "hard"                         # hard = infeasible; soft = reported

    workers = 32

**Parameters.** Each ``[[parameter]]`` is one dimension of the search (one
Morris factor): every key in it gets the same value. ``scale`` is
``multiplier`` (the value multiplies the file's; always so for ``group:``
and ``init:`` keys) or ``absolute`` (the value replaces the file's; one key
only). ``sampling`` is ``log`` (default when lower > 0) or ``linear``.
``prior`` (optional: ``{type = "uniform"|"normal"|"lognormal", ...}``) is
recorded with the campaign; the samplers draw uniformly within the bounds
unless ``[algorithm] sample_from_prior = true`` (packet R3.3: LHS and the
NSGA-II/DE initial population from each prior, truncated to the bounds;
Morris stays uniform).

**Ecological constraints** (packet R3.2, ``[[constraint]]``, ``CONSTRAINT_KINDS``):
checked on every run; a broken ``hard`` one makes the run infeasible, a
``soft`` one is reported (and with ``objective = true`` is an extra NSGA-II
objective). ``group`` and ``taxon`` are patterns as in parameter keys,
matched against the organisms' groups (``phytoplankton`` also matches
``phytoplankton.*``) and names; a pattern that matches nothing is refused.

**Guards** (``check``): no validation window, or one overlapping the fit;
a window outside the study's FirstDay..LastDay (its forcing years); an
unknown parameter key (or a pattern that matches nothing); bounds that are
not lower < upper, a multiplier bound <= 0, or a value outside the hard
bounds where they exist (``HARD_BOUNDS``: field-level physical limits,
``aquatox/data/hard_bounds.csv``, and TOpt < TMax); more than 32 workers; a budget too small
for the algorithm. The baseline's created-P check needs a run: the runner
does it first and refuses the campaign when it fails (curation first).
"""
from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import MAX_WORKERS

#: How a linked study's segment errors are pooled.
POOLINGS = ("normalised", "plain")

#: Packet W1: the ice options of ``[model]``.
ICE_OPTIONS = ("ice_dates", "ice_series", "ice_light_transmission", "under_ice_algal_depth_m",
               "ice_fraction_threshold")
ALGORITHMS = ("morris", "lhs", "nsga2", "de", "lm")
#: Packet LM1: the most parameters a local least-squares refinement takes
#: (screen with Morris first).
LM_MAX_PARAMETERS = 40
TARGETS = ("TP", "TN", "Chl-a", "O2")
LAYERS = ("surface", "surface_and_hypolimnion")
SEASONS = ("full", "growing")
SCALES = ("multiplier", "absolute")
SAMPLINGS = ("log", "linear")
PRIORS = ("uniform", "normal", "lognormal")
#: Packet R3.2: kind -> the fields it needs (besides name, kind, value).
CONSTRAINT_KINDS = {
    "share_max": ("group",), "share_min": ("group", "taxon"),
    "biomass_min": (), "biomass_max": (),
    "o2_hypo_days_below": ("threshold",), "o2_hypo_min_max": (),
    "chla_peak_month": ("months",),
    "created_p_max": (), "viability_chla_min": (),
}
CONSTRAINT_SEASONS = {"all": None, "growing": (5, 6, 7, 8, 9, 10), "winter": (12, 1, 2, 3)}
CONSTRAINT_WINDOWS = ("both", "fit", "validation")
DEFAULT_CREATED_P_MAX = 0.01
DEFAULT_VIABILITY_CHLA = 1.0
DEFAULT_TIME_LIMIT_HOURS = 24.0
LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")
LAKE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")

TABLE1 = Path(__file__).resolve().parents[1] / "data" / "hard_bounds.csv"


class SpecError(ValueError):
    """Everything wrong with a spec, one problem per line."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("\n".join(f"- {p}" for p in self.problems))


# ---------------------------------------------------------------------------
# JSON Schema
# ---------------------------------------------------------------------------

_DATE = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}
_WINDOW = {"type": "object", "required": ["start", "end"], "additionalProperties": False,
           "properties": {"start": _DATE, "end": _DATE}}

SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://github.com/MikkoUEF/aquatox-py/docs/calibration/campaign_spec.schema.json",
    "title": "AQUATOX calibration campaign (aquatox-calibrate, packet R2)",
    "type": "object",
    "required": ["lake", "study", "observations", "fit", "validation", "targets", "parameter", "algorithm"],
    "additionalProperties": False,
    "properties": {
        "lake": {"type": "string", "pattern": LAKE_RE.pattern,
                 "description": "Lake family: the evaluation database evaldb/<lake>.sqlite."},
        "label": {"type": "string", "pattern": LABEL_RE.pattern,
                  "description": "A short name, part of the campaign id."},
        "study": {"type": "string", "description": "Study file (.txt); copied into the campaign at submit."},
        "mode": {"enum": ["aquatox", "corrected"], "default": "aquatox"},
        "model": {
            "type": "object", "additionalProperties": False,
            "description": "Numerical settings of the model (packet R4).",
            "properties": {
                "layer1_solver": {
                    "enum": ["explicit", "exponential"], "default": "explicit",
                    "description": "How a dynamic (unsteady) diagenesis layer 1 is integrated: explicit "
                                   "(with the Runge-Kutta step, as Windows) or exponential (exact for the "
                                   "step's coefficients, mass-conserving, ~100x faster for lake A). "
                                   "No effect when the study's layer 1 is steady."},
                # packet W1: ice cover, Corrected mode only (aquatox.ice)
                "ice_dates": {"type": "string",
                              "description": "Ice dates CSV (ice_on;ice_off, dd.mm.yyyy per winter): every ice "
                                             "gate uses these dates instead of the 3 deg C rule. Corrected mode "
                                             "only; copied into the campaign at submit."},
                "ice_series": {"type": "string",
                               "description": "Daily ice CSV (date;ice[;ice_thickness_m;snow_thickness_m;"
                                              "light_transmission]). Corrected mode only; not with ice_dates."},
                "ice_light_transmission": {"type": "number", "minimum": 0, "maximum": 1,
                                           "description": "Light fraction under ice (default 0.15 = Windows)."},
                "under_ice_algal_depth_m": {"type": ["number", "string"],
                                            "description": "Phytoplankton layer under ice, m (default 2 = "
                                                           "Windows), or \"none\" for no confinement."},
                "ice_fraction_threshold": {"type": "number", "exclusiveMinimum": 0, "maximum": 1,
                                           "description": "An ice_series fraction is ice at or above this "
                                                          "(default 0.5)."},
                "allow_unvalidated": {
                    "type": "array", "uniqueItems": True, "items": {"type": "string"}, "default": [],
                    "description": "A linked study only (packet TL1.1): features implemented from the AQUATOX "
                                   "source but not validated against a Windows run that the runs may use, by "
                                   "name (aquatox.linked.LinkedRun.IMPLEMENTED: \"stratified segment\", "
                                   "\"diffusion over feedback link\", \"migration of\"). Default none: such "
                                   "a study is refused. Stated in summary.md and result.json."},
                # packet VD1: Corrected mode only (aquatox.modes.check_vertical_dispersion)
                "vertical_dispersion": {
                    "type": ["number", "string"], "default": "aquatox",
                    "description": "Epilimnion-hypolimnion dispersion of a dynamically stratified single "
                                   "segment: \"aquatox\" (as Windows: the retention-time formula up to "
                                   "180 d, else eq. 19), \"temperature\" (eq. 19 always) or a positive "
                                   "constant, m2/d, while stratified. Corrected mode only when not "
                                   "\"aquatox\"; single segments only (not a linked study). Choose a "
                                   "constant from measured deep oxygen, never from chlorophyll."},
                "spinup_years": {"type": "number", "minimum": 0, "default": 0,
                                 "description": "Spin-up (aquatox.spinup): each run first runs its own "
                                                "window's forcing this many years and starts from the end "
                                                "state. Default 0 (none)."},
            },
        },
        "segments": {
            "type": "object", "additionalProperties": False, "required": ["sites"],
            "description": "A linked study only: which observation sites belong to which segment, and "
                           "how the segments' errors make the campaign's objectives.",
            "properties": {
                "sites": {"type": ["string", "object"],
                          "description": "CSV with columns segment,site (one row per site; copied into the "
                                         "campaign at submit), or a table {segment = [site, ...]}."},
                "pooling": {"enum": list(POOLINGS), "default": "normalised",
                            "description": "normalised: per target the n-weighted mean of the segments' "
                                           "errors, TN and O2 RMSE over the segment's observed mean, TP and "
                                           "chl-a log RMSE as is; plain: the RMSE over all segments' pairs."},
                "objectives": {"enum": ["pooled", "per_segment"], "default": "pooled",
                               "description": "nsga2: one objective per target (pooled) or per segment and "
                                              "target."},
            },
        },
        "observations": {"type": "string",
                         "description": "HERTTA-format CSV (as observations.csv), or 'embedded' "
                                        "for the series the study file carries."},
        "step": {"enum": ["file", "fixed"], "default": "file",
                 "description": "The study's own step setting (file) or its FixStepSize forced (fixed)."},
        "time_limit_hours": {"type": "number", "exclusiveMinimum": 0, "default": DEFAULT_TIME_LIMIT_HOURS,
                             "description": "Wall-clock limit of one model run."},
        "fit": {**_WINDOW, "description": "Fit (in-sample) window, inside the study period."},
        "validation": {**_WINDOW, "description": "Validation window; must not overlap the fit window."},
        "targets": {
            "type": "object", "required": ["names"], "additionalProperties": False,
            "properties": {
                "names": {"type": "array", "minItems": 1, "uniqueItems": True, "items": {"enum": list(TARGETS)}},
                "layers": {"enum": list(LAYERS), "default": "surface"},
                "season": {"enum": list(SEASONS), "default": "full",
                           "description": "growing = May-October observations only."},
            },
        },
        "parameter": {
            "type": "array", "minItems": 1,
            "items": {
                "type": "object", "required": ["name", "keys", "lower", "upper"], "additionalProperties": False,
                "properties": {
                    "name": {"type": "string", "pattern": r"^[A-Za-z0-9_.-]{1,60}$"},
                    "keys": {"type": "array", "minItems": 1, "items": {"type": "string"},
                             "description": "Port vector keys (aquatox.evaluator); * and ? match."},
                    "lower": {"type": "number"},
                    "upper": {"type": "number"},
                    "scale": {"enum": list(SCALES)},
                    "sampling": {"enum": list(SAMPLINGS)},
                    "prior": {"type": "object", "required": ["type"],
                              "properties": {"type": {"enum": list(PRIORS)}, "mean": {"type": "number"},
                                             "sd": {"type": "number"}, "note": {"type": "string"}}},
                    "note": {"type": "string", "description": "Why these bounds (for the assumptions log)."},
                },
            },
        },
        "algorithm": {
            "type": "object", "required": ["name", "evaluations"], "additionalProperties": False,
            "properties": {
                "name": {"enum": list(ALGORITHMS)},
                "evaluations": {"type": "integer", "minimum": 2,
                                "description": "Evaluation budget, the baseline run included."},
                "seed": {"type": "integer", "default": 1},
                "r": {"type": "integer", "minimum": 2, "description": "morris: trajectories."},
                "levels": {"type": "integer", "minimum": 2, "default": 4, "description": "morris: grid levels."},
                "n": {"type": "integer", "minimum": 1, "description": "lhs: sample size."},
                "pop_size": {"type": "integer", "minimum": 4, "description": "nsga2/de: population."},
                "generations": {"type": "integer", "minimum": 1, "description": "nsga2/de."},
                "F": {"type": "number", "default": 0.5, "description": "de: differential weight."},
                "CR": {"type": "number", "default": 0.7, "description": "de: crossover rate."},
                "sample_from_prior": {"type": "boolean", "default": False,
                                      "description": "lhs/nsga2/de: draw the design or initial population "
                                                     "from each parameter's prior, truncated to the bounds "
                                                     "(morris stays uniform)."},
                # packet LM1: local regularised Levenberg-Marquardt (aquatox.calibration.lm)
                "start": {"type": "string", "default": "file",
                          "description": "lm: the start (and prior centre): \"file\" (the study's values), a "
                                         "vector file (JSON: {\"parameters\": {name: value}} or a written "
                                         "solution's .json) or a solution id \"<campaign id>:S<k>\"."},
                "mu": {"type": "number", "minimum": 0, "default": 0.1,
                       "description": "lm: Tikhonov weight of sqrt(mu)(theta - theta0)/s."},
                "fd_step": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 0.1,
                            "description": "lm: finite-difference step, a fraction of the prior width (large "
                                           "on purpose: solver noise)."},
                "central": {"type": "boolean", "default": False,
                            "description": "lm: central differences (2n runs per Jacobian instead of n)."},
                "lambdas": {"type": "array", "minItems": 1, "maxItems": 64,
                            "items": {"type": "number", "exclusiveMinimum": 0},
                            "description": "lm: the lambda ladder evaluated in one round (default 13 values "
                                           "1e-3..1e3)."},
                "max_iterations": {"type": "integer", "minimum": 1, "default": 20},
                "ftol": {"type": "number", "minimum": 0, "default": 1e-3,
                         "description": "lm: stop when ||r||^2 falls less than this (relative) twice."},
                "xtol": {"type": "number", "minimum": 0, "default": 1e-4,
                         "description": "lm: stop when the step is shorter than this (theta units)."},
                "weights": {"type": "object", "additionalProperties": {"type": "number", "exclusiveMinimum": 0},
                            "description": "lm: optional weight per target (default 1 each), e.g. for starts "
                                           "from different Pareto points."},
            },
        },
        "constraint": {
            "type": "array",
            "description": "Ecological constraints (packet R3.2), checked on every run.",
            "items": {
                "type": "object", "required": ["name", "kind"], "additionalProperties": False,
                "properties": {
                    "name": {"type": "string", "pattern": r"^[A-Za-z0-9_.-]{1,60}$"},
                    "kind": {"enum": list(CONSTRAINT_KINDS)},
                    "group": {"type": "string", "description": "Organism group pattern (phytoplankton, "
                                                               "benthic_*, ...)."},
                    "taxon": {"type": "string", "description": "Organism (state variable) name or group "
                                                               "pattern."},
                    "season": {"enum": list(CONSTRAINT_SEASONS), "default": "all",
                               "description": "growing = May-October, winter = December-March."},
                    "window": {"enum": list(CONSTRAINT_WINDOWS), "default": "both",
                               "description": "The days checked: fit, validation or both windows."},
                    "value": {"type": "number"},
                    "threshold": {"type": "number", "description": "o2_hypo_days_below: mg/L."},
                    "years": {"enum": ["all", "observed"], "default": "all",
                              "description": "o2_*: every year, or the years observations show depletion."},
                    "months": {"type": "array", "minItems": 1, "items": {"type": "integer", "minimum": 1,
                                                                         "maximum": 12}},
                    "mode": {"enum": ["hard", "soft"], "default": "hard"},
                    "objective": {"type": "boolean", "default": False,
                                  "description": "soft, nsga2: the violation is an extra objective."},
                    "note": {"type": "string"},
                },
            },
        },
        "constraints": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "created_p_max": {"type": ["number", "boolean"], "default": DEFAULT_CREATED_P_MAX,
                                  "description": "Created P over the run <= this fraction of the external P "
                                                 "load (false: off, stated in the summary)."},
                "viability_chla_min": {"type": ["number", "boolean"], "default": DEFAULT_VIABILITY_CHLA,
                                       "description": "Fit-window surface chl-a model mean (ug/L) below "
                                                      "which a run is a collapsed lake (infeasible)."},
            },
        },
        "workers": {"type": "integer", "minimum": 1, "maximum": MAX_WORKERS, "default": MAX_WORKERS},
    },
}


def write_schema(path: str | Path) -> None:
    Path(path).write_text(json.dumps(SCHEMA, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load(path: str | Path) -> dict:
    """A spec file (``.toml`` or ``.json``) as a dict."""
    p = Path(path)
    raw = p.read_bytes()
    try:
        if p.suffix.lower() == ".json":
            return json.loads(raw.decode("utf-8"))
        try:
            import tomllib
        except ModuleNotFoundError:     # Python 3.10
            import tomli as tomllib
        return tomllib.loads(raw.decode("utf-8"))
    except Exception as exc:          # tomllib.TOMLDecodeError, json.JSONDecodeError, UnicodeError
        raise SpecError([f"{p.name}: not valid {'JSON' if p.suffix.lower() == '.json' else 'TOML'}: {exc}"])


def sha256_of(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


def _schema_problems(spec: dict, schema: Optional[dict] = None) -> List[str]:
    """A small JSON Schema check for this schema's keywords (no jsonschema
    package on the server): required, additionalProperties, enum, type,
    pattern, minimum/maximum, minItems, uniqueItems."""
    out: List[str] = []

    def typ_ok(v, t):
        ts = t if isinstance(t, list) else [t]
        for t in ts:
            if t == "object" and isinstance(v, dict):
                return True
            if t == "array" and isinstance(v, list):
                return True
            if t == "string" and isinstance(v, str):
                return True
            if t == "boolean" and isinstance(v, bool):
                return True
            if t == "integer" and isinstance(v, int) and not isinstance(v, bool):
                return True
            if t == "number" and isinstance(v, (int, float)) and not isinstance(v, bool):
                return True
        return False

    def walk(v, s, where):
        if "enum" in s and v not in s["enum"]:
            out.append(f"{where}: {v!r} is not one of {', '.join(map(str, s['enum']))}")
            return
        if "type" in s and not typ_ok(v, s["type"]):
            out.append(f"{where}: expected {s['type']}, got {type(v).__name__}")
            return
        if isinstance(v, dict):
            for r in s.get("required", []):
                if r not in v:
                    out.append(f"{where + '.' if where else ''}{r}: required")
            props = s.get("properties", {})
            if s.get("additionalProperties") is False:
                for k in v:
                    if k not in props:
                        import difflib
                        close = difflib.get_close_matches(k, list(props), n=1)
                        hint = f" (did you mean {close[0]!r}?)" if close else ""
                        out.append(f"{where + '.' if where else ''}{k}: unknown field{hint}")
            for k, sub in props.items():
                if k in v:
                    walk(v[k], sub, f"{where + '.' if where else ''}{k}")
        if isinstance(v, list):
            if len(v) < s.get("minItems", 0):
                out.append(f"{where}: needs at least {s['minItems']} item(s)")
            if s.get("uniqueItems") and len({json.dumps(x, sort_keys=True) for x in v}) != len(v):
                out.append(f"{where}: items repeat")
            if "items" in s:
                for i, x in enumerate(v):
                    walk(x, s["items"], f"{where}[{i}]")
        if isinstance(v, str) and "pattern" in s and not re.match(s["pattern"], v):
            out.append(f"{where}: {v!r} does not match {s['pattern']}")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if "minimum" in s and v < s["minimum"]:
                out.append(f"{where}: {v} is below {s['minimum']}")
            if "maximum" in s and v > s["maximum"]:
                out.append(f"{where}: {v} is above {s['maximum']}")
            if "exclusiveMinimum" in s and v <= s["exclusiveMinimum"]:
                out.append(f"{where}: must be above {s['exclusiveMinimum']}")

    walk(spec, schema or SCHEMA, "")
    return out


# ---------------------------------------------------------------------------
# Hard bounds
# ---------------------------------------------------------------------------

def hard_bounds(path: Path = TABLE1) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
    """``<family>:<field>`` -> (hard_min, hard_max): field-level limits that
    follow from the AQUATOX 3.2 Technical Documentation (no negative rate,
    a fraction at most 1); each row of the table cites its source."""
    out: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    if not path.is_file():
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            parts = r["port_key"].split(":")
            key = f"{parts[0]}:{parts[-1]}"
            lo = float(r["hard_min"]) if r["hard_min"].strip() else None
            hi = float(r["hard_max"]) if r["hard_max"].strip() else None
            if key in out:
                olo, ohi = out[key]
                lo = None if lo is None or olo is None else min(lo, olo)
                hi = None if hi is None or ohi is None else max(hi, ohi)
            out[key] = (lo, hi)
    return out


# ---------------------------------------------------------------------------
# The checked spec
# ---------------------------------------------------------------------------

@dataclass
class Parameter:
    name: str
    keys: List[str]              # expanded, in study order
    lower: float
    upper: float
    scale: str
    sampling: str
    baseline: float              # the file's value in parameter space (1 for a multiplier)
    prior: Optional[dict] = None
    note: str = ""

    def value(self, u: float) -> float:
        """Unit-cube coordinate -> parameter value."""
        u = min(max(u, 0.0), 1.0)
        if self.sampling == "log":
            return self.lower * (self.upper / self.lower) ** u
        return self.lower + (self.upper - self.lower) * u

    def unit(self, x: float) -> float:
        """Parameter value -> unit-cube coordinate (clipped)."""
        if self.sampling == "log":
            u = math.log(x / self.lower) / math.log(self.upper / self.lower) if x > 0 else 0.0
        else:
            u = (x - self.lower) / (self.upper - self.lower)
        return min(max(u, 0.0), 1.0)

    def record(self) -> dict:
        return {"name": self.name, "keys": self.keys, "lower": self.lower, "upper": self.upper,
                "scale": self.scale, "sampling": self.sampling, "baseline": self.baseline,
                "prior": self.prior, "note": self.note}

    @property
    def log_theta(self) -> bool:
        """Packet LM1: LM works in log(value) when the bounds are positive."""
        return self.lower > 0

    def theta(self, x: float) -> float:
        """Parameter value -> LM coordinate."""
        return math.log(x) if self.log_theta else float(x)

    def from_theta(self, t: float) -> float:
        """LM coordinate -> parameter value (inside the bounds)."""
        x = math.exp(t) if self.log_theta else float(t)
        return min(max(x, self.lower), self.upper)

    def prior_unit(self, q: float) -> float:
        """A quantile ``q`` in (0, 1) of the prior truncated to the bounds ->
        unit-cube coordinate (packet R3.3). ``normal``: ``mean`` and ``sd``
        of the value; ``lognormal``: ``mean`` is the median of the value and
        ``sd`` the standard deviation of its natural log. No prior, or
        ``uniform``: the unit cube itself (log or linear as ``sampling``)."""
        from statistics import NormalDist
        kind = (self.prior or {}).get("type", "uniform")
        if kind == "uniform":
            return min(max(q, 0.0), 1.0)
        mean, sd = float(self.prior["mean"]), float(self.prior["sd"])
        lo, hi = self.lower, self.upper
        if kind == "lognormal":
            dist, lo, hi = NormalDist(math.log(mean), sd), math.log(lo), math.log(hi)
        else:
            dist = NormalDist(mean, sd)
        a, b = dist.cdf(lo), dist.cdf(hi)
        p = a + min(max(q, 1e-12), 1.0 - 1e-12) * (b - a)
        x = dist.inv_cdf(min(max(p, 1e-15), 1.0 - 1e-15))
        x = min(max(x, lo), hi)
        return self.unit(math.exp(x) if kind == "lognormal" else x)


@dataclass
class Constraint:
    """One ecological constraint (packet R3.2), resolved against the study:
    ``members`` the organisms the group/taxon matched, ``group_members``
    the share's denominator."""

    name: str
    kind: str
    mode: str = "hard"
    value: Optional[float] = None
    group: Optional[str] = None
    taxon: Optional[str] = None
    season: str = "all"
    window: str = "both"
    threshold: Optional[float] = None
    years: str = "all"
    months: Tuple[int, ...] = ()
    objective: bool = False
    note: str = ""
    members: List[str] = field(default_factory=list)
    group_members: List[str] = field(default_factory=list)
    unit: str = ""

    @property
    def hard(self) -> bool:
        return self.mode == "hard"

    def record(self) -> dict:
        return {k: getattr(self, k) for k in ("name", "kind", "mode", "value", "group", "taxon", "season",
                                              "window", "threshold", "years", "months", "objective", "note",
                                              "members", "group_members", "unit")}

    def describe(self) -> str:
        """One line for the summary and ``validate``."""
        k, v = self.kind, self.value
        what = {
            "share_max": f"share of {'the largest taxon' if not self.taxon else self.taxon} in {self.group} <= {v:g}",
            "share_min": f"share of {self.taxon} in {self.group} >= {v:g}",
            "biomass_min": f"annual mean biomass of {self.group or self.taxon} >= {v:g} {self.unit}",
            "biomass_max": f"annual mean biomass of {self.group or self.taxon} <= {v:g} {self.unit}",
            "o2_hypo_days_below": f">= {v:g} days/yr with hypolimnion O2 < {self.threshold:g} mg/L "
                                  f"({self.years} years)" if self.threshold is not None else "",
            "o2_hypo_min_max": f"yearly hypolimnion O2 minimum <= {v:g} mg/L ({self.years} years)",
            "chla_peak_month": f"growing-season surface chl-a peak in month(s) {', '.join(map(str, self.months))}",
            "created_p_max": f"created P <= {100 * (v or 0):g} % of the P load",
            "viability_chla_min": f"fit surface chl-a mean >= {v:g} ug/L",
        }[k]
        season = f", {self.season}" if self.season != "all" and k.startswith(("share", "biomass")) else ""
        return f"{self.name} ({self.mode}): {what}{season}"


def organisms(sim) -> Dict[str, Tuple[str, str]]:
    """Organism name -> (group, unit), plants and animals (``evaluator.groups``)."""
    from .. import evaluator as ev
    out: Dict[str, Tuple[str, str]] = {}
    for g, members in ev.groups(sim.state_vars).items():
        for sv in members:
            out[sv.name] = (g, getattr(sv, "units", "") or "")
    return out


def match_organisms(pattern: str, orgs: Dict[str, Tuple[str, str]]) -> List[str]:
    """Organisms whose group matches ``pattern`` (``phytoplankton`` also
    matches ``phytoplankton.*``) or whose own name does."""
    return [n for n, (g, _) in orgs.items()
            if fnmatch.fnmatchcase(g, pattern) or fnmatch.fnmatchcase(g, pattern + ".*")
            or fnmatch.fnmatchcase(n, pattern)]


@dataclass
class Campaign:
    """A checked spec, resolved against its study."""

    raw: dict
    lake: str
    label: str
    study: Path
    observations: str
    mode: str
    step: str
    time_limit: float                 # seconds
    fit: Tuple[datetime, datetime]
    validation: Tuple[datetime, datetime]
    run_window: Tuple[datetime, datetime]
    targets: List[str]
    layers: str
    season: str
    parameters: List[Parameter]
    algorithm: dict
    created_p_max: Optional[float]
    viability_chla_min: Optional[float]
    workers: int
    baselines: Dict[str, float] = field(default_factory=dict)   # key -> file value
    warnings: List[str] = field(default_factory=list)
    #: Packet R3.2: the ``[[constraint]]`` entries other than created P and
    #: viability (those two stay in ``created_p_max`` / ``viability_chla_min``).
    constraints: List["Constraint"] = field(default_factory=list)
    #: Packet R4: ``[model] layer1_solver``.
    layer1_solver: str = "explicit"
    #: Packet VD1: ``[model] vertical_dispersion`` ("aquatox", "temperature" or m2/d).
    vertical_dispersion: object = "aquatox"
    #: Packet W1: ``[model] ice_*`` options (paths resolved), {} = Windows' rule.
    ice: Dict[str, object] = field(default_factory=dict)
    #: ``[model] spinup_years`` (aquatox.spinup).
    spinup_years: float = 0.0
    #: Packet TL1.1: ``[model] allow_unvalidated`` (LinkedRun.IMPLEMENTED names).
    allow_unvalidated: List[str] = field(default_factory=list)
    #: Packet TL1.2: segment -> "epi" | "hypo" for the sides of a linked
    #: stratified pair (linked_strat.setup_stratification).
    pair_layers: Dict[str, str] = field(default_factory=dict)
    #: A linked study (``[segments]``): segment -> its observation sites,
    #: how the segments pool, and per-segment NSGA-II objectives.
    linked: bool = False
    segment_sites: Dict[str, List[str]] = field(default_factory=dict)
    pooling: str = "normalised"
    segment_objectives: bool = False
    #: the CSV of ``[segments] sites`` (resolved), when given as a file
    segment_sites_file: Optional[str] = None
    #: Packet LM1: the start in parameter space and where it came from.
    lm_start: Optional[List[float]] = None
    lm_start_source: str = ""

    @property
    def sample_from_prior(self) -> bool:
        return bool(self.algorithm.get("sample_from_prior")) and self.algorithm["name"] != "morris"

    def soft_objectives(self) -> List["Constraint"]:
        """The soft constraints that are extra NSGA-II objectives."""
        if self.algorithm["name"] != "nsga2":
            return []
        return [c for c in self.constraints if not c.hard and c.objective]

    def constraint_window(self, c: "Constraint") -> Tuple[datetime, datetime]:
        if c.window == "fit":
            return self.fit
        if c.window == "validation":
            return self.validation
        return (min(self.fit[0], self.validation[0]), max(self.fit[1], self.validation[1]))

    def vector(self, values: Sequence[float]) -> Dict[str, float]:
        """Parameter values -> evaluator vector."""
        out: Dict[str, float] = {}
        for p, v in zip(self.parameters, values):
            for k in p.keys:
                if _is_multiplier_key(k) or p.scale == "absolute":
                    out[k] = v
                else:
                    out[k] = self.baselines[k] * v
        return out

    def baseline_values(self) -> List[float]:
        return [p.baseline for p in self.parameters]

    def evaluations_planned(self) -> int:
        a = self.algorithm
        k = len(self.parameters)
        if a["name"] == "morris":
            return 1 + a["r"] * (k + 1)
        if a["name"] == "lhs":
            return 1 + a["n"]
        if a["name"] == "lm":
            return a["evaluations"]       # a cap: LM stops earlier when it converges
        return 1 + a["pop_size"] * a["generations"]


def _is_multiplier_key(key: str) -> bool:
    return key.split(":", 1)[0] in ("group", "init")


def _date(s: str, where: str, problems: List[str]) -> Optional[datetime]:
    try:
        return datetime.strptime(s, "%Y-%m-%d")
    except (TypeError, ValueError):
        problems.append(f"{where}: {s!r} is not a date (YYYY-MM-DD)")
        return None


def lake_wide_pattern(key: str) -> str:
    """A linked study's shorthand for "every segment": a site,
    remineralisation, diagenesis or initial-value key without a segment
    (``site:<field>``, ``remin:site:<field>``, ``diagenesis:<symbol>``,
    ``init:<aggregate>``) as the pattern over its per-segment keys
    (``site:*/<field>``, ``remin:*:<field>``, ...). Other keys unchanged."""
    fam, _, rest = key.partition(":")
    if fam in ("site", "diagenesis", "init") and rest and "/" not in rest:
        return f"{fam}:*/{rest}"
    if fam == "remin" and rest.startswith("site:"):
        return f"remin:*:{rest[5:]}"
    return key


def segment_key(key: str) -> Tuple[Optional[str], str]:
    """(segment, the key as a single segment writes it) of a linked study's
    per-segment key; (None, key) for a lake-wide one."""
    fam, _, rest = key.partition(":")
    if fam in ("site", "diagenesis", "init") and "/" in rest:
        seg, name = rest.split("/", 1)
        return seg, f"{fam}:{name}"
    if fam == "remin":
        inst, _, name = rest.partition(":")
        if inst != "site":
            return inst, f"remin:site:{name}"
    return None, key


def _segment_sites(value, here, problems: List[str]) -> Dict[str, List[str]]:
    """``[segments] sites``: a CSV (segment,site; ',' or ';') or a table."""
    out: Dict[str, List[str]] = {}
    if isinstance(value, dict):
        for seg, sites in value.items():
            out[str(seg)] = [str(x) for x in (sites if isinstance(sites, list) else [sites])]
        return out
    path = here(value)
    if not Path(path).is_file():
        problems.append(f"segments.sites: {path} not found")
        return out
    text = Path(path).read_text(encoding="utf-8-sig")
    delim = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
    rows = list(csv.DictReader(text.splitlines(), delimiter=delim))
    if not rows or not {"segment", "site"} <= set(rows[0]):
        problems.append(f"segments.sites: {Path(path).name} needs the columns segment and site")
        return out
    for r in rows:
        if r["segment"].strip() and r["site"].strip():
            out.setdefault(r["segment"].strip(), []).append(r["site"].strip())
    return out


def _available_keys(study_path, segments: Optional[List[str]] = None) -> List[str]:
    """Every vector key the study offers: ``evaluator.default_vector``'s
    (all five classes) and the shared keys of ``parameter_vector``; a
    linked study's for each of ``segments``."""
    from .. import evaluator as ev
    from .. import parameter_vector as pv
    if segments:
        keys: List[str] = []
        seen = set()
        for seg in segments:
            for e in ev.default_vector(str(study_path), segment=seg):
                if e.key not in seen:
                    seen.add(e.key)
                    keys.append(e.key)
        for k in pv.list_available_keys(ev.load_study(str(study_path)).template(segments[0])):
            # a linked study's remineralisation keys name their segment (default_vector's)
            if k not in seen and not k.startswith("remin:site:"):
                keys.append(k)
        return keys
    keys = [e.key for e in ev.default_vector(str(study_path))]
    for k in pv.list_available_keys(ev.load_study(str(study_path)).template()):
        if k not in keys:
            keys.append(k)
    return keys


def input_files(camp: "Campaign") -> Dict[str, str]:
    """The files a campaign reads besides its study and observations, by the
    name they get in a submission: {name: (spec path to rewrite, source)}
    flattened as {name: source}; ``rewrite_inputs`` puts the names in."""
    out: Dict[str, str] = {}
    for k in ("ice_dates", "ice_series"):          # packet W1
        if camp.ice.get(k):
            out[f"{k}.csv"] = str(camp.ice[k])
    if camp.segment_sites_file:                    # a linked study
        out["segment_sites.csv"] = camp.segment_sites_file
    return out


def rewrite_inputs(raw: dict, camp: "Campaign") -> dict:
    """``raw`` with the paths of ``input_files`` replaced by their names."""
    copy = dict(raw)
    for k in ("ice_dates", "ice_series"):
        if camp.ice.get(k):
            copy["model"] = dict(copy.get("model") or {}, **{k: f"{k}.csv"})
    if camp.segment_sites_file:
        copy["segments"] = dict(copy["segments"], sites="segment_sites.csv")
    return copy


def check(raw: dict, *, study: Optional[str | Path] = None, observations: Optional[str | Path] = None,
          base_dir: Optional[Path] = None, max_workers: int = MAX_WORKERS) -> Campaign:
    """The spec checked against the schema, its study and the guards.
    ``study`` / ``observations`` override the spec's paths (the copies in a
    submission); relative paths are read from ``base_dir``. ``max_workers``
    is the service's 32 unless a batch runner on a whole node (packet RO1,
    ``aquatox.calibration.batch``) raises it. Raises ``SpecError`` listing
    every problem found."""
    schema = SCHEMA
    if max_workers != MAX_WORKERS:
        import copy
        schema = copy.deepcopy(SCHEMA)
        w = schema["properties"]["workers"]
        w["maximum"], w["default"] = max_workers, max_workers
    problems = _schema_problems(raw, schema)
    if problems:
        raise SpecError(problems)
    base = Path(base_dir or ".")

    def here(p):
        p = Path(p)
        return p if p.is_absolute() else base / p

    study_path = here(study or raw["study"])
    obs = str(observations or raw["observations"])
    if obs != "embedded":
        obs = str(here(obs))
    a = dict(raw["algorithm"])
    a.setdefault("seed", 1)
    cons = raw.get("constraints", {})
    cp = cons.get("created_p_max", DEFAULT_CREATED_P_MAX)
    vc = cons.get("viability_chla_min", DEFAULT_VIABILITY_CHLA)
    if cp is True:
        cp = DEFAULT_CREATED_P_MAX
    if vc is True:
        vc = DEFAULT_VIABILITY_CHLA
    camp = Campaign(
        raw=raw, lake=raw["lake"], label=raw.get("label", ""), study=study_path, observations=obs,
        mode=raw.get("mode", "aquatox"), step=raw.get("step", "file"),
        time_limit=3600.0 * raw.get("time_limit_hours", DEFAULT_TIME_LIMIT_HOURS),
        fit=(None, None), validation=(None, None), run_window=(None, None),
        targets=list(raw["targets"]["names"]), layers=raw["targets"].get("layers", "surface"),
        season=raw["targets"].get("season", "full"), parameters=[], algorithm=a,
        created_p_max=None if cp is False else float(cp), viability_chla_min=None if vc is False else float(vc),
        workers=int(raw.get("workers", max_workers)),
        layer1_solver=(raw.get("model") or {}).get("layer1_solver", "explicit"))
    model = raw.get("model") or {}
    camp.spinup_years = float(model.get("spinup_years", 0) or 0)
    if "vertical_dispersion" in model:                      # packet VD1
        from .. import modes as _modes
        try:
            vd = _modes.check_vertical_dispersion(model["vertical_dispersion"])
        except ValueError as exc:
            problems.append(f"model.vertical_dispersion: {exc}")
        else:
            if vd != _modes.VD_AQUATOX and camp.mode != "corrected":
                problems.append(f"model.vertical_dispersion = {_modes.vertical_dispersion_text(vd)!r} is "
                                "Corrected mode only (mode = \"corrected\")")
            else:
                camp.vertical_dispersion = vd
    from ..linked import LinkedRun
    allow = list(model.get("allow_unvalidated") or [])
    bad = [x for x in allow if x not in LinkedRun.IMPLEMENTED]
    if bad:
        problems.append(f"model.allow_unvalidated: unknown {', '.join(map(repr, bad))}; one of "
                        f"{', '.join(map(repr, LinkedRun.IMPLEMENTED))}")
    else:
        camp.allow_unvalidated = allow
    ice = {k: model[k] for k in ICE_OPTIONS if k in model}
    for k in ("ice_dates", "ice_series"):
        if k in ice:
            ice[k] = str(here(ice[k]))
    if ice:
        if camp.mode != "corrected":
            problems.append(f"model.{', model.'.join(ice)}: ice options are Corrected mode only (mode = \"corrected\")")
        else:
            from ..evaluator import ice_settings
            try:
                ice_settings(ice)
                camp.ice = ice
            except (ValueError, OSError) as exc:
                problems.append(f"model ice: {exc}")
    if camp.created_p_max is None:
        camp.warnings.append("created-P constraint OFF: runs that create P are not refused (say so in any report)")

    # windows
    fit = (_date(raw["fit"]["start"], "fit.start", problems), _date(raw["fit"]["end"], "fit.end", problems))
    val = (_date(raw["validation"]["start"], "validation.start", problems),
           _date(raw["validation"]["end"], "validation.end", problems))
    for name, w in (("fit", fit), ("validation", val)):
        if None not in w and w[0] > w[1]:
            problems.append(f"{name}: start {w[0]:%Y-%m-%d} is after end {w[1]:%Y-%m-%d}")
    if None not in fit + val and fit[0] <= val[1] and val[0] <= fit[1]:
        problems.append(f"fit {fit[0]:%Y-%m-%d}..{fit[1]:%Y-%m-%d} and validation "
                        f"{val[0]:%Y-%m-%d}..{val[1]:%Y-%m-%d} overlap: the validation window must be separate")
    camp.fit, camp.validation = fit, val

    # algorithm settings
    name, budget = a["name"], a["evaluations"]
    k = len(raw["parameter"])
    if name == "morris":
        a.setdefault("levels", 4)
        if "r" not in a:
            a["r"] = max(2, (budget - 1) // (k + 1))
        need = 1 + a["r"] * (k + 1)
        if need > budget:
            problems.append(f"algorithm: morris with r = {a['r']} and {k} parameters needs {need} evaluations "
                            f"(baseline + r x (k + 1)); the budget is {budget}")
    elif name == "lm":
        from .lm import DEFAULT_LAMBDAS
        for key, default in (("start", "file"), ("mu", 0.1), ("fd_step", 0.1), ("central", False),
                             ("max_iterations", 20), ("ftol", 1e-3), ("xtol", 1e-4)):
            a.setdefault(key, default)
        a.setdefault("lambdas", list(DEFAULT_LAMBDAS))
        a.setdefault("weights", {})
        if k > LM_MAX_PARAMETERS:
            problems.append(f"algorithm: lm takes at most {LM_MAX_PARAMETERS} parameters ({k} given); screen "
                            "with morris first and refine the ones that matter")
        # one iteration (start + Jacobian + the lambda ladder) and the
        # identifiability report (central differences: 2 runs a parameter)
        need = 1 + k * (2 if a["central"] else 1) + len(a["lambdas"]) + 2 * k
        if need > budget:
            problems.append(f"algorithm: lm with {k} parameters and {len(a['lambdas'])} lambdas needs {need} "
                            f"evaluations for one iteration and the identifiability report (start + Jacobian + "
                            f"lambda round + 2 x parameters); the budget is {budget}")
        bad = [t for t in a["weights"] if t not in raw["targets"]["names"]]
        if bad:
            problems.append(f"algorithm.weights: {', '.join(bad)} not a target of this campaign")
    elif name == "lhs":
        a.setdefault("n", budget - 1)
        if 1 + a["n"] > budget:
            problems.append(f"algorithm: lhs n = {a['n']} needs {1 + a['n']} evaluations; the budget is {budget}")
    else:
        if "pop_size" not in a:
            a["pop_size"] = max(4, min(camp.workers, budget - 1))
        if "generations" not in a:
            a["generations"] = max(1, (budget - 1) // a["pop_size"])
        need = 1 + a["pop_size"] * a["generations"]
        if need > budget:
            problems.append(f"algorithm: {name} with pop_size {a['pop_size']} x {a['generations']} generations "
                            f"needs {need} evaluations; the budget is {budget}")
        if name == "de":
            a.setdefault("F", 0.5)
            a.setdefault("CR", 0.7)
    if camp.workers > max_workers:
        problems.append(f"workers: {camp.workers} is above the runner's {max_workers}")

    # the study
    if not study_path.is_file():
        problems.append(f"study: {study_path} not found")
        raise SpecError(problems)
    from ..core import Simulation
    seg_sims: Dict[str, object] = {}
    try:
        from .. import evaluator as _ev
        st = _ev.load_study(str(study_path))
        camp.linked = bool(st.linked)
        if camp.linked and camp.vertical_dispersion != "aquatox":
            problems.append("model.vertical_dispersion: a single segment only (packet VD1); a linked "
                            "study's stratified pairs exchange through their link data")
        if camp.linked:
            ls = st.linked_study()
            for sid in ls.feedback_set() + ls.cascade_order():
                seg_sims[sid] = st.template(sid)
            sim = next(iter(seg_sims.values()))
        else:
            sim = Simulation.from_parsed(*Simulation.parse_scenario(str(study_path)))
    except Exception as exc:
        problems.append(f"study: {study_path.name} could not be read: {type(exc).__name__}: {exc}")
        raise SpecError(problems)
    seg_raw = raw.get("segments")
    if camp.linked:
        if not seg_raw:
            problems.append("segments: a linked study needs [segments] sites = (a CSV segment,site or a table "
                            "{segment = [site, ...]}): which observations belong to which segment")
        else:
            camp.segment_sites = _segment_sites(seg_raw["sites"], here, problems)
            if isinstance(seg_raw["sites"], str):
                camp.segment_sites_file = str(here(seg_raw["sites"]))
            unknown = [g for g in camp.segment_sites if g not in seg_sims]
            if unknown:
                problems.append(f"segments.sites: {', '.join(unknown)} not a segment of the study "
                                f"({', '.join(seg_sims)})")
            # packet TL1: the study must run with what the spec allows (LinkedRun's own refusal)
            from ..linked import LinkedStudyNotSupported
            from ..linked_strat import StratificationSetupError
            try:
                run = LinkedRun(ls, allow_unvalidated=tuple(camp.allow_unvalidated))
                camp.pair_layers = {sid: info.vseg for sid, info in run.pairs.items()}
            except (LinkedStudyNotSupported, StratificationSetupError) as exc:
                problems.append(f"study: {exc}" + ("" if camp.allow_unvalidated else
                                                   " (allow it with [model] allow_unvalidated)"))
            used = [f for f in camp.allow_unvalidated
                    if not any(u.startswith(f) for u in ls.unvalidated_features())]
            if used:
                camp.warnings.append(f"model.allow_unvalidated: {', '.join(used)}: the study does not use it")
            hypo_seen = [sid for sid in camp.segment_sites if camp.pair_layers.get(sid) == "hypo"]
            if hypo_seen and camp.layers == "surface":
                camp.warnings.append(f"segments.sites: {', '.join(hypo_seen)} is a pair's hypolimnion; with "
                                     f"targets.layers = \"surface\" no observation is matched to it")
            camp.pooling = seg_raw.get("pooling", "normalised")
            camp.segment_objectives = seg_raw.get("objectives", "pooled") == "per_segment"
            if camp.segment_objectives and a["name"] != "nsga2":
                camp.warnings.append("segments.objectives = per_segment applies to nsga2 only; ignored")
                camp.segment_objectives = False
    elif seg_raw:
        problems.append("segments: only for a linked study")
    if camp.allow_unvalidated and not camp.linked:
        problems.append("model.allow_unvalidated: only for a linked study")
    setup = sim.env.setup
    first, last = setup.first_day, setup.last_day
    for name_w, w in (("fit", fit), ("validation", val)):
        if None in w:
            continue
        if w[0] < first or w[1] > last:
            problems.append(f"{name_w} {w[0]:%Y-%m-%d}..{w[1]:%Y-%m-%d} is outside the study's period "
                            f"{first:%Y-%m-%d}..{last:%Y-%m-%d} (its forcing years)")
    if None not in fit + val:
        camp.run_window = (first, max(fit[1], val[1]))
        if min(fit[0], val[0]) > first:
            camp.warnings.append(f"each run starts at the study's first day {first:%Y-%m-%d} (its initial state); "
                                 f"{(min(fit[0], val[0]) - first).days} days before the first window are spin-up")

    # ecological constraints (packet R3.2)
    orgs = organisms(sim)
    cnames = set()
    for i, c in enumerate(raw.get("constraint", [])):
        where = f"constraint[{i}] {c['name']!r}"
        if c["name"] in cnames:
            problems.append(f"{where}: the name repeats")
        cnames.add(c["name"])
        kind = c["kind"]
        need = ("value",) + CONSTRAINT_KINDS[kind] if kind != "chla_peak_month" else CONSTRAINT_KINDS[kind]
        missing = [f for f in need if f not in c]
        if kind in ("biomass_min", "biomass_max") and "group" not in c and "taxon" not in c:
            missing.append("group or taxon")
        if missing:
            problems.append(f"{where}: kind {kind} needs {', '.join(missing)}")
            continue
        con = Constraint(name=c["name"], kind=kind, mode=c.get("mode", "hard"), value=c.get("value"),
                         group=c.get("group"), taxon=c.get("taxon"), season=c.get("season", "all"),
                         window=c.get("window", "both"), threshold=c.get("threshold"), years=c.get("years", "all"),
                         months=tuple(c.get("months", ())), objective=bool(c.get("objective", False)),
                         note=c.get("note", ""))
        if kind in ("created_p_max", "viability_chla_min"):
            if kind in cons:
                problems.append(f"{where}: {kind} is also set in [constraints]; set it in one place")
            elif con.mode != "hard":
                problems.append(f"{where}: {kind} is always hard (a run that breaks it is infeasible)")
            else:
                setattr(camp, kind, float(con.value))
                if kind == "created_p_max":
                    camp.warnings = [w for w in camp.warnings if not w.startswith("created-P constraint OFF")]
            continue
        if con.value is not None and con.kind.startswith("share") and not (0.0 <= con.value <= 1.0):
            problems.append(f"{where}: a share is between 0 and 1 (got {con.value:g})")
        if con.value is not None and con.kind != "o2_hypo_min_max" and con.value < 0:
            problems.append(f"{where}: value must not be negative")
        if con.kind == "share_max" and con.value is not None and con.value <= 0:
            problems.append(f"{where}: share_max needs value > 0")
        for fld in ("group", "taxon"):
            pat = getattr(con, fld)
            if pat is None:
                continue
            hits = match_organisms(pat, orgs)
            if not hits:
                import difflib
                cands = sorted({g for g, _ in orgs.values()} | set(orgs))
                close = difflib.get_close_matches(pat, cands, n=3, cutoff=0.5)
                problems.append(f"{where}: {fld} {pat!r} matches no organism of the study"
                                + (f"; close: {', '.join(close)}" if close else "")
                                + f" (groups: {', '.join(sorted({g for g, _ in orgs.values()}))})")
            if fld == "group":
                con.group_members = hits
            else:
                con.members = hits
        if con.kind.startswith("share") and con.taxon and con.group_members:
            outside = [m for m in con.members if m not in con.group_members]
            if outside:
                problems.append(f"{where}: taxon {con.taxon!r} matches organisms outside group {con.group!r}: "
                                f"{', '.join(outside)}")
        if con.kind.startswith("biomass"):
            con.members = con.members if con.taxon else con.group_members
            units = sorted({orgs[m][1] for m in con.members})
            if len(units) > 1:
                problems.append(f"{where}: the matched organisms have different units ({', '.join(units)}); "
                                "a biomass sum needs one (e.g. benthic g/m2 or planktonic mg/L)")
            con.unit = units[0] if units else ""
        if con.kind.startswith("share"):
            units = sorted({orgs[m][1] for m in con.group_members})
            if len(units) > 1:
                problems.append(f"{where}: group {con.group!r} mixes units ({', '.join(units)}); a share needs one")
        if con.objective and (con.hard or a["name"] != "nsga2"):
            camp.warnings.append(f"{where}: objective = true applies to soft constraints under nsga2 only; ignored")
            con.objective = False
        camp.constraints.append(con)

    # priors (packet R3.3)
    if a.get("sample_from_prior"):
        if a["name"] == "morris":
            camp.warnings.append("sample_from_prior: morris stays uniform (its elementary effects need the grid)")
        for i, p in enumerate(raw["parameter"]):
            pr = p.get("prior")
            if not pr or pr["type"] == "uniform":
                continue
            where = f"parameter[{i}] {p['name']!r}: prior"
            if "mean" not in pr or "sd" not in pr:
                problems.append(f"{where}: {pr['type']} needs mean and sd")
            elif pr["sd"] <= 0:
                problems.append(f"{where}: sd must be above 0")
            elif pr["type"] == "lognormal" and pr["mean"] <= 0:
                problems.append(f"{where}: lognormal needs mean (the median) above 0")
            elif pr["type"] == "lognormal" and float(p["lower"]) <= 0:
                problems.append(f"{where}: lognormal needs lower > 0")

    # parameters
    try:
        available = _available_keys(study_path, list(seg_sims) if camp.linked else None)
    except Exception as exc:              # pragma: no cover - a study the evaluator cannot read
        problems.append(f"study: its parameter keys could not be listed: {exc}")
        raise SpecError(problems)
    from .. import evaluator as ev
    from .. import parameter_vector as pv
    hb = hard_bounds()
    names = set()
    for i, p in enumerate(raw["parameter"]):
        where = f"parameter[{i}] {p['name']!r}"
        if p["name"] in names:
            problems.append(f"{where}: the name repeats")
        names.add(p["name"])
        keys: List[str] = []
        lake_wide = False
        for pat in p["keys"]:
            if camp.linked:
                wide = lake_wide_pattern(pat)
                if wide != pat:
                    pat, lake_wide = wide, True
            hits = [k for k in available if fnmatch.fnmatchcase(k, pat)] if any(c in pat for c in "*?[") \
                else ([pat] if pat in available else [])
            if not hits:
                import difflib
                close = difflib.get_close_matches(pat, available, n=3, cutoff=0.6)
                problems.append(f"{where}: unknown key {pat!r}" + (f"; close: {', '.join(close)}" if close else "")
                                + " (aquatox-calibrate keys <study> lists them)")
            for h in hits:
                if h not in keys:
                    keys.append(h)
        lo, hi = float(p["lower"]), float(p["upper"])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            problems.append(f"{where}: needs lower < upper, both finite (got {lo}, {hi})")
            continue
        mult_keys = [k for k in keys if _is_multiplier_key(k)]
        scale = p.get("scale") or ("multiplier" if mult_keys or lake_wide or (camp.linked and len(keys) > 1)
                                   else "absolute")
        if mult_keys and scale == "absolute":
            problems.append(f"{where}: group:/init: keys are multipliers; scale = 'absolute' does not apply")
        if scale == "absolute" and len(keys) > 1:
            problems.append(f"{where}: an absolute value can set one key only ({len(keys)} matched); "
                            "use scale = 'multiplier' to move several keys together")
        if scale == "multiplier" and lo <= 0:
            problems.append(f"{where}: a multiplier must stay above 0 (lower = {lo})")
        sampling = p.get("sampling") or ("log" if lo > 0 else "linear")
        if sampling == "log" and lo <= 0:
            problems.append(f"{where}: log sampling needs lower > 0")
        baseline = 1.0
        for k in keys:
            if _is_multiplier_key(k):
                continue
            try:
                seg, local = segment_key(k) if camp.linked else (None, k)
                camp.baselines[k] = float(_baseline_of(seg_sims[seg] if seg is not None else sim, local))
            except Exception as exc:
                problems.append(f"{where}: {k}: cannot read its file value ({exc})")
        if scale == "absolute" and keys and keys[0] in camp.baselines:
            baseline = camp.baselines[keys[0]]
        # hard bounds: the values each key would take at the bounds
        for k in keys:
            for v, val_lo, val_hi, member in _values_at_bounds(sim, k, scale, lo, hi, camp.baselines):
                fam_field = f"{k.split(':')[0] if not k.startswith('group:') else member[0]}:{member[1]}"
                hmin, hmax = hb.get(fam_field, (None, None))
                if val_lo < 0 and (hmin is None or hmin >= 0):
                    hmin = 0.0 if hmin is None else hmin
                if hmin is not None and val_lo < hmin - 1e-12:
                    problems.append(f"{where}: {member[2]} {member[1]} would go to {val_lo:.4g}, below its hard "
                                    f"minimum {hmin:g}")
                if hmax is not None and val_hi > hmax + 1e-12:
                    problems.append(f"{where}: {member[2]} {member[1]} would go to {val_hi:.4g}, above its hard "
                                    f"maximum {hmax:g}")
                if member[1] == "t_opt" and member[3] is not None and val_hi >= member[3]:
                    problems.append(f"{where}: {member[2]} TOpt would reach {val_hi:.4g}, not below its TMax "
                                    f"{member[3]:g} (TOpt < TMax, CLAUDE.md 5.106)")
        camp.parameters.append(Parameter(p["name"], keys, lo, hi, scale, sampling, baseline,
                                         p.get("prior"), p.get("note", "")))
        if not (lo <= baseline <= hi):
            camp.warnings.append(f"{where}: the file's value ({baseline:.4g}) is outside [{lo:g}, {hi:g}]; the "
                                 "baseline run still uses it")
    if a["name"] == "lm" and camp.linked:
        problems.append("algorithm: lm does not run on a linked study yet (its residuals are per segment); "
                        "use nsga2 or de")
    if a["name"] == "lm" and not problems:
        _lm_start(camp, a["start"], here, problems)
    # every key once
    seen: Dict[str, str] = {}
    for p in camp.parameters:
        for k in p.keys:
            if k in seen:
                problems.append(f"parameter {p.name!r}: key {k} is already in {seen[k]!r}")
            seen[k] = p.name
    # a vector the evaluator accepts
    if not problems:
        try:
            sims = ({sid: st.template(sid) for sid in seg_sims} if camp.linked
                    else {None: Simulation.from_parsed(*Simulation.parse_scenario(str(study_path)))})
            ev.apply_vector(sims, ev.Vector(camp.vector(camp.baseline_values())))
        except ev.VectorError as exc:
            problems.append(f"parameters: the evaluator refuses the vector: {exc}")
    # the observations
    if obs != "embedded" and not Path(obs).is_file():
        problems.append(f"observations: {obs} not found")
    elif not problems:
        try:
            observations_ = read_observations(obs, study_path)
        except Exception as exc:
            problems.append(f"observations: cannot read {Path(obs).name} as HERTTA format: {exc}")
            observations_ = []
        if camp.linked:
            sites = {x for v in camp.segment_sites.values() for x in v}
            present = {o.site for o in observations_}
            for seg, ss in camp.segment_sites.items():
                missing = [x for x in ss if x not in present]
                if missing:
                    camp.warnings.append(f"segments.sites: {seg}: no observation from {', '.join(missing)}")
            from .engine import segment_obs
            observations_ = segment_obs(observations_, sites)
        for t in camp.targets:
            for wname, w in (("fit", camp.fit), ("validation", camp.validation)):
                n = sum(1 for o in observations_ if o.target == t and o.usable and w[0] <= o.date <= w[1])
                if n == 0:
                    problems.append(f"observations: no usable {t} observation in the {wname} window")
                elif n < 5:
                    camp.warnings.append(f"observations: only {n} {t} observations in the {wname} window")
    if problems:
        raise SpecError(problems)
    return camp


def _lm_start(camp: "Campaign", start: str, here, problems: List[str]) -> None:
    """Packet LM1: ``camp.lm_start`` from ``start`` -- "file", a vector file
    or "<campaign id>:S<k>" -- and the guard that every parameter's bounds
    straddle it."""
    if start == "file":
        values = camp.baseline_values()
        camp.lm_start_source = "the study's values"
    else:
        path = None
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*):(S\d+)$", start)
        if m and not here(start).exists():
            from . import root
            hits = sorted((root() / "results").glob(f"*/{m.group(1)}/solutions/*_{m.group(1)}_{m.group(2)}.json"))
            if not hits:
                problems.append(f"algorithm.start: solution {start} not found under {root() / 'results'}")
                return
            path = hits[0]
        else:
            path = here(start)
        if not path.is_file():
            problems.append(f"algorithm.start: {path} not found (\"file\", a vector file or \"<campaign id>:S<k>\")")
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"algorithm.start: {path.name}: not JSON ({exc})")
            return
        values = []
        params = data.get("parameters") if isinstance(data, dict) else None
        vector = data.get("vector") if isinstance(data, dict) else None
        for p in camp.parameters:
            if isinstance(params, dict) and p.name in params:
                values.append(float(params[p.name]))
            elif isinstance(vector, dict) and p.keys and p.keys[0] in vector:
                k = p.keys[0]
                v = float(vector[k])
                values.append(v if (_is_multiplier_key(k) or p.scale == "absolute") else v / camp.baselines[k])
            elif isinstance(data, dict) and p.name in data and isinstance(data[p.name], (int, float)):
                values.append(float(data[p.name]))
            else:
                problems.append(f"algorithm.start: {path.name} has no value for parameter {p.name!r}")
                return
        camp.lm_start_source = str(path)
        if isinstance(data, dict) and isinstance(data.get("source"), str):     # batch.prepare's copy
            camp.lm_start_source += f" (from {data['source']})"
    for p, v in zip(camp.parameters, values):
        if not (p.lower <= v <= p.upper):
            problems.append(f"parameter {p.name!r}: the bounds [{p.lower:g}, {p.upper:g}] do not straddle the lm "
                            f"start {v:.4g}: the start must lie inside them")
        elif p.log_theta and v <= 0:
            problems.append(f"parameter {p.name!r}: the lm start {v:g} must be above 0 (log coordinates)")
    camp.lm_start = [float(v) for v in values]


def _baseline_of(sim, key: str) -> float:
    from .. import parameter_vector as pv
    fam = key.split(":", 1)[0]
    if fam in ("plant", "animal", "chemical", "chemical_params"):
        return pv.get_values(sim, [key])[0]
    if fam == "remin":
        return pv.get_values(sim, [f"remin:{pv.REMIN_INSTANCE}:{key.split(':')[2]}"])[0]
    if fam == "site":
        return float(getattr(sim.env, key.split(":", 1)[1]))
    if fam == "diagenesis":
        return float(sim.env.diagenesis.params[key.split(":", 1)[1]])
    if fam == "structural":
        _, what, name = key.split(":", 2)
        if what == "fishing":
            return pv.get_values(sim, [f"animal:{name}:fishing_frac"])[0]
        return 1.0 if sim.env.setup.flags[name] else 0.0
    raise KeyError(key)


def _values_at_bounds(sim, key, scale, lo, hi, baselines):
    """(value, min, max, (family, field, organism, tmax)) per member the key
    moves, for the hard-bound check."""
    from .. import evaluator as ev
    fam = key.split(":", 1)[0]
    out = []
    if fam == "group":
        _, g, fld = key.split(":")
        from ..state import Plant
        for sv in ev.groups(sim.state_vars).get(g, []):
            v = getattr(sv.params, fld, None)
            if isinstance(v, (int, float)):
                family = "plant" if isinstance(sv, Plant) else "animal"
                tmax = getattr(sv.params, "t_max", None)
                out.append((v, min(v * lo, v * hi), max(v * lo, v * hi), (family, fld, sv.params.name, tmax)))
        return out
    if fam in ("plant", "animal"):
        org, fld = key[len(fam) + 1:].rsplit(":", 1)      # a PName may hold a colon
        v = baselines.get(key, 0.0)
        a, b = (v * lo, v * hi) if scale == "multiplier" else (lo, hi)
        tmax = None
        if fld == "t_opt":
            from .. import parameter_vector as pv
            try:
                tmax = pv.get_values(sim, [f"{fam}:{org}:t_max"])[0]
            except KeyError:
                tmax = None
        return [(v, min(a, b), max(a, b), (fam, fld, org, tmax))]
    if fam == "init":
        return []
    v = baselines.get(key, 0.0)
    a, b = (v * lo, v * hi) if scale == "multiplier" else (lo, hi)
    return [(v, min(a, b), max(a, b), (fam, key.rsplit(":", 1)[-1].split("/")[-1], key, None))]


def read_observations(obs: str, study_path: Path):
    from .. import objectives as ob
    if obs == "embedded":
        return ob.read_embedded_observations(study_path)
    return ob.read_hertta(obs)
