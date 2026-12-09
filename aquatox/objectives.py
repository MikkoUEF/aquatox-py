# aquatox/objectives.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Phase J, J2: observations and the four calibration objectives.

**Observations** are one tidy table of ``Observation`` rows (site, segment,
target, layer, depth, date, value, usable), from two loaders:

(a) ``read_embedded_observations``: the observation series a study file
    carries itself (``NumRecs`` / ``ObsDates[i]`` / ``ObsVals[i]`` /
    ``NameStr`` / ``VSeg`` / ``UnitStr``; every lake B file has them),
    per segment of a linked study. Target, layer and depth come from the
    series name ("Obs TP epi", "TN hypo, D = 20m"); ``apply_flags`` then
    takes the duplicate and usability flags worked out in
    ``observations.csv``.
(b) ``read_hertta``: a HERTTA table like ``observations.csv``,
    analyte codes PTOT, NTOT, O2D and CP, the value converted from its own
    unit (TP and TN from ug/l to mg/L).

**Matching** (``match``): an observation meets the model row of the same
day. While the segment is mixed every sample meets the whole column; while
stratified a sample above the thermocline (MaxEpiThick of that day) or
labelled surface/epilimnion meets the epilimnion, one below it or labelled
hypolimnion/deep meets the hypolimnion. A segment that is one side of a
linked stratified pair (``SegmentOutput.pair_layer``, packet TL1.2) takes,
every day of the year, only its side's samples: the surface ones (layer
epi/surface, or depth <= 2 m) the epilimnion segment, the deep ones the
hypolimnion segment (when the pair is mixed the two are nearly equal, so
this holds then too). Concentrations are the layer's own
(``Result.segments[..].series`` holds the epilimnion's while stratified,
``.hypolimnion`` the hypolimnion's); nothing is recomputed from reported
mass and volume, since the reported volume is the epilimnion's while
stratified (CLAUDE.md 5.34).

**Objectives** (``objectives``): TN, TP, O2 and chlorophyll a, each its
own number, no weights across targets: the RMSE of log values for TP and
chlorophyll a, of plain values for TN and O2. Options, all in
``ObjectiveConfig``: ``season`` full | growing | per_season,
``point_weighting`` per_point | per_variable_mean, ``layers`` surface |
surface_and_hypolimnion. A target can be excluded per study with a reason
kept in the result. No vacuous scores (the G1/H2 rule): no matched
observation, or a model that contributes no signal (its own RMS below 1 %
of the observations', so the score would be the observations' own RMS),
is ``NOT_COMPARED``, never a number.

**Scalarisation** (``scalarise``), for the local step and the final choice
only: the concentrated Gaussian likelihood, each target's residuals scaled
by the residual sigma estimated at the same vector (sigma^2 = mean squared
residual), which gives ``sum_k n_k ln(sigma_k^2)``.
"""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: Observation target -> model output column.
TARGET_COLUMNS: Dict[str, str] = {
    "TN": "nitrogen_total_mg_l",
    "TP": "phosphorus_total_mg_l",
    "O2": "oxygen_mg_l",
    "Chl-a": "chlorophyll_a_ug_l",
}
TARGETS: Tuple[str, ...] = ("TN", "TP", "O2", "Chl-a")
#: The unit each target is compared in (the model's).
TARGET_UNITS = {"TN": "mg/L", "TP": "mg/L", "O2": "mg/L", "Chl-a": "ug/L"}
#: Targets scored on log values.
LOG_TARGETS = frozenset({"TP", "Chl-a"})

NOT_COMPARED = "NOT_COMPARED"
EXCLUDED = "EXCLUDED"
SCORED = "SCORED"

#: The G1/H2 rule, as in aquatox.regression: a model whose own RMS is below
#: this fraction of the observations' contributes no signal.
ZERO_SIGNAL_REL_TOL = 0.01

SEASONS = {"winter": (12, 1, 2), "spring": (3, 4, 5), "summer": (6, 7, 8), "autumn": (9, 10, 11)}


@dataclass(frozen=True)
class Observation:
    """One measured value, in the model's unit for its target."""

    site: str
    segment: Optional[str]
    target: str
    layer: str                 # "epi" | "hypo" | "surface" | "mid" | "deep"
    depth: Optional[float]     # m, when the source gives it
    date: datetime             # the day (time of day dropped)
    value: float
    usable: bool = True
    source: str = ""
    series: str = ""           # the source's own series name or site/depth
    note: str = ""
    raw_value: Optional[float] = None   # the source's own number, before unit conversion


FIELDS = ("site", "segment", "target", "layer", "depth", "date", "value", "usable",
          "source", "series", "note", "raw_value")


def write_table(observations: Iterable[Observation], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for o in observations:
            w.writerow([o.site, o.segment or "", o.target, o.layer,
                        "" if o.depth is None else repr(o.depth),
                        o.date.strftime("%Y-%m-%d"), repr(o.value), o.usable,
                        o.source, o.series, o.note,
                        "" if o.raw_value is None else repr(o.raw_value)])


def _day(d: datetime) -> datetime:
    return datetime(d.year, d.month, d.day)


# ---------------------------------------------------------------------------
# (a) Observations embedded in a study file
# ---------------------------------------------------------------------------

_PASCAL_EPOCH = datetime(1899, 12, 30)
_OBS_SERIES = re.compile(
    r'"NumRecs":\s*(\d+)\s*\n(?P<body>.*?)"NameStr":\s*"(?P<name>[^"]*)"\s*\n\s*'
    r'"VSeg":\s*(?P<vseg>-?\d+)\s*\n\s*"Comment":\s*"[^"]*"\s*\n\s*"UnitStr":\s*"(?P<unit>[^"]*)"',
    re.S,
)
_NUM = r"([-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)"


def target_of_series(name: str) -> Tuple[Optional[str], str, Optional[float]]:
    """(target, layer, depth) from an observation series' own name, e.g.
    "Obs TP epi" -> ("TP", "epi", None), "O2 hypo, D =35m" ->
    ("O2", "hypo", 35.0). A name naming no known quantity gives target None."""
    n = name.lower()
    if re.search(r"\bchl", n):
        target = "Chl-a"
    elif re.search(r"\btn\b", n):
        target = "TN"
    elif re.search(r"\btp\b", n):
        target = "TP"
    elif re.search(r"\bo2\b", n):
        target = "O2"
    elif "secchi" in n:
        target = "Secchi"
    elif "tss" in n:
        target = "TSS"
    else:
        target = None
    layer = "hypo" if "hypo" in n else "epi"
    m = re.search(r"d\s*=\s*" + _NUM + r"\s*m", n)
    return target, layer, float(m.group(1)) if m else None


_UNIT_FACTORS = {
    # (target, unit as written, lower case) -> factor to the model's unit
    ("TN", "mg/l"): 1.0, ("TN", "ug/l"): 1e-3, ("TN", "µg/l"): 1e-3,
    ("TP", "mg/l"): 1.0, ("TP", "ug/l"): 1e-3, ("TP", "µg/l"): 1e-3,
    ("O2", "mg/l"): 1.0,
    ("Chl-a", "ug/l"): 1.0, ("Chl-a", "µg/l"): 1.0, ("Chl-a", "mg/m3"): 1.0,
}


def unit_factor(target: str, unit: str) -> Optional[float]:
    """The factor from ``unit`` to the model's unit of ``target``; None when
    the pair is not known (never guessed)."""
    return _UNIT_FACTORS.get((target, unit.strip().lower()))


def _segments_of(text: str, path: Path) -> List[Tuple[Optional[str], str, str]]:
    """(segment id, file-segment name, block text) per segment: one block
    for a single-segment study, the template and every segment of a linked
    one (the template's id is None)."""
    from .linked import block_spans, is_linked_text

    if not is_linked_text(text[:200]):
        return [(None, path.stem, text)]
    template, segments, _ = block_spans(text)
    out = []
    for seg, (a, b) in [(None, template)] + list(segments.items()):
        block = text[a:b]
        fname = re.search(r'"FileName":\s*"([^"]*)"', block)
        name = Path(fname.group(1)).stem if fname else path.stem
        out.append((seg, name, block))
    return out


def read_embedded_observations(path: str | Path) -> List[Observation]:
    """Every observation series a study file carries (targets and the rest,
    e.g. Secchi depth and TSS), usable by default until ``apply_flags``.
    ``series`` holds "<file segment>|<series name>" so the flags can be
    joined back."""
    path = Path(path)
    text = path.read_text(encoding="latin-1")
    out: List[Observation] = []
    for seg, seg_name, block in _segments_of(text, path):
        site = re.search(r'"SiteName":\s*"([^"]*)"', block)
        site = site.group(1) if site else seg_name
        for m in _OBS_SERIES.finditer(block):
            n = int(m.group(1))
            body = m.group("body")
            dates = [float(x) for x in re.findall(r'"ObsDates\[i\]":\s*' + _NUM, body)]
            vals = [float(x) for x in re.findall(r'"ObsVals\[i\]":\s*' + _NUM, body)]
            if len(dates) != n or len(vals) != n:
                raise ValueError(f"{path.name}: series {m.group('name')!r} declares {n} "
                                 f"records, holds {len(dates)} dates and {len(vals)} values")
            name, unit = m.group("name"), m.group("unit")
            target, layer, depth = target_of_series(name)
            factor = unit_factor(target, unit) if target in TARGET_COLUMNS else 1.0
            note = ""
            if target in TARGET_COLUMNS and factor is None:
                note = f"unit {unit!r} not known for {target}"
            for d, v in zip(dates, vals):
                when = _day(_PASCAL_EPOCH + timedelta(days=d))
                out.append(Observation(
                    site=site, segment=seg, target=target or name, layer=layer, depth=depth,
                    date=when, value=v * (factor or 1.0), usable=factor is not None,
                    source=path.name, series=f"{seg_name}|{name}", note=note, raw_value=v,
                ))
    return out


def apply_flags(observations: Sequence[Observation], flags_csv: str | Path) -> List[Observation]:
    """The usability flags of ``observations.csv`` (duplicates
    across and within files, outside the simulation window, daily model
    series such as "TSS Com" -- not observations) joined to embedded
    observations by source file, file segment, series, date and value. An
    observation the table does not list keeps usable=False with a note."""
    rows: Dict[tuple, List[dict]] = {}
    with open(flags_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["source"], r["segment"], r["series"], r["date"], float(r["value"]))
            rows.setdefault(key, []).append(r)
    out = []
    for o in observations:
        seg_name, series = o.series.split("|", 1)
        raw = o.value if o.raw_value is None else o.raw_value
        hit = rows.get((o.source, seg_name, series, o.date.strftime("%Y-%m-%d"), raw))
        if not hit:
            out.append(replace(o, usable=False, note=(o.note + "; " if o.note else "") + "not in the flags table"))
            continue
        r = hit.pop(0)
        reasons = [k for k in ("dup_cross_file", "dup_within_file", "is_daily_series") if r[k] == "True"]
        if r["in_sim_window"] != "True":
            reasons.append("outside the simulation window")
        usable = r["usable"] == "True" and o.usable
        out.append(replace(o, usable=usable,
                           note="; ".join(filter(None, [o.note] + reasons))))
    return out


# ---------------------------------------------------------------------------
# (b) A HERTTA table
# ---------------------------------------------------------------------------

HERTTA_CODES = {"PTOT": "TP", "NTOT": "TN", "O2D": "O2", "CP": "Chl-a"}


def _hertta_layer(depth: Optional[float]) -> str:
    if depth is None or depth <= 2.0:
        return "surface"
    return "mid" if depth <= 8.0 else "deep"


def read_hertta(path: str | Path, segment: Optional[str] = None) -> List[Observation]:
    """A HERTTA export in the format of ``observations.csv``: the
    analyte code picks the target, the value is converted from its own
    ``Unit`` (TP and TN are ug/l there, the model's mg/L), a sample without
    depth (chlorophyll a, and the TN and TP taken with it: the composite
    sample) is a surface sample. A flagged value
    (HERTTA ``Flag``, e.g. L below the limit of quantification) is kept but
    not usable."""
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            target = HERTTA_CODES.get(r["AnalyteCode"])
            if target is None:
                continue
            factor = unit_factor(target, r["Unit"])
            depth = float(r["depth"]) if r["depth"].strip() else None
            note, usable = "", True
            if factor is None:
                note, usable, factor = f"unit {r['Unit']!r} not known for {target}", False, 1.0
            if r.get("Flag", "").strip():
                note, usable = f"HERTTA flag {r['Flag'].strip()}", False
            out.append(Observation(
                site=r["Site"], segment=segment, target=target, layer=_hertta_layer(depth),
                depth=depth, date=_day(datetime.strptime(r["date"], "%Y-%m-%d")),
                value=float(r["Value"]) * factor, usable=usable, source=Path(path).name,
                series=f"{r['Site']}|{'' if depth is None else depth}", note=note,
                raw_value=float(r["Value"]),
            ))
    return out


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

@dataclass
class Match:
    """One observation and the model value it met."""

    obs: Observation
    model: float
    model_layer: str           # "column" (mixed) | "epi" | "hypo"


def _layer_for(o: Observation, stratified: bool, thermocline: Optional[float]) -> Optional[str]:
    if not stratified:
        return "column"
    if o.depth is not None and thermocline is not None:
        return "epi" if o.depth <= thermocline else "hypo"
    if o.layer in ("epi", "surface"):
        return "epi"
    if o.layer in ("hypo", "deep"):
        return "hypo"
    return None          # a mid-depth sample of unknown depth, stratified


def match(observations: Sequence[Observation], output, *, layers: str = "surface",
          segment: Optional[str] = None) -> Tuple[List[Match], List[Tuple[Observation, str]]]:
    """Pair usable target observations (of ``segment``) with the model row
    of the same day in ``output`` (an ``evaluator.SegmentOutput``). Returns
    the matches and the observations left out, each with the reason."""
    if layers not in ("surface", "surface_and_hypolimnion"):
        raise ValueError(f"layers must be 'surface' or 'surface_and_hypolimnion', not {layers!r}")
    matches: List[Match] = []
    left: List[Tuple[Observation, str]] = []
    for o in observations:
        if o.target not in TARGET_COLUMNS or o.segment != segment:
            continue
        if not o.usable:
            left.append((o, "not usable"))
            continue
        surface_sample = o.layer in ("epi", "surface") or (o.depth is not None and o.depth <= 2.0)
        if layers == "surface" and not surface_sample:
            left.append((o, "not a surface sample (layers=surface)"))
            continue
        col = TARGET_COLUMNS[o.target]
        pair = getattr(output, "pair_layer", None)
        if pair is not None:
            # one side of a linked stratified pair: its own series, its side's samples
            if (pair == "hypo") == surface_sample:
                left.append((o, "a surface sample: the pair's epilimnion segment's" if surface_sample
                             else "a deep sample: the pair's hypolimnion segment's"))
                continue
            where, series = pair, output.series.get(col, {})
        else:
            stratified = o.date in output.thermocline
            where = _layer_for(o, stratified, output.thermocline.get(o.date))
            if where is None:
                left.append((o, "depth unknown while stratified"))
                continue
            series = output.hypolimnion.get(col, {}) if where == "hypo" else output.series.get(col, {})
        if o.date not in series:
            left.append((o, f"no model row on {o.date:%Y-%m-%d}"))
            continue
        matches.append(Match(o, series[o.date], where))
    return matches, left


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------

@dataclass
class ObjectiveConfig:
    """Every choice the objectives make, explicit. ``growing_months`` is the
    growing season of ``season="growing"``; ``log_floor`` the value (in the
    target's unit) below which a log target's model value is held, since a
    collapsed model value of 0 has no logarithm -- by default half the
    smallest positive usable observation of that target."""

    season: str = "full"                        # full | growing | per_season
    point_weighting: str = "per_point"          # per_point | per_variable_mean
    layers: str = "surface"                     # surface | surface_and_hypolimnion
    growing_months: Tuple[int, ...] = (5, 6, 7, 8, 9, 10)
    exclude: Dict[str, str] = field(default_factory=dict)   # target -> reason
    log_floor: Dict[str, float] = field(default_factory=dict)
    zero_signal_rel_tol: float = ZERO_SIGNAL_REL_TOL

    def __post_init__(self):
        if self.season not in ("full", "growing", "per_season"):
            raise ValueError(f"season must be full, growing or per_season, not {self.season!r}")
        if self.point_weighting not in ("per_point", "per_variable_mean"):
            raise ValueError(f"point_weighting must be per_point or per_variable_mean, "
                             f"not {self.point_weighting!r}")
        if self.layers not in ("surface", "surface_and_hypolimnion"):
            raise ValueError(f"layers must be surface or surface_and_hypolimnion, not {self.layers!r}")
        unknown = set(self.exclude) - set(TARGETS)
        if unknown:
            raise ValueError(f"cannot exclude unknown targets {sorted(unknown)}")


@dataclass
class TargetScore:
    """One target's objective (or one season's, with per_season)."""

    target: str
    status: str                 # SCORED | NOT_COMPARED | EXCLUDED
    value: Optional[float] = None
    n: int = 0
    reason: str = ""
    #: model - observation, on the scored scale (log for LOG_TARGETS)
    residuals: List[float] = field(default_factory=list)
    weights: List[float] = field(default_factory=list)
    #: packet LM1: one key per residual naming its observation (target,
    #: day, site, series, layer, depth; ``#k`` for a same-key repeat), so
    #: residual vectors of different runs line up
    keys: List[str] = field(default_factory=list)
    seasons: Dict[str, "TargetScore"] = field(default_factory=dict)

    @property
    def score(self):
        """The number, or the status when there is none: never a vacuous 0."""
        return self.value if self.status == SCORED else self.status


@dataclass
class ObjectiveResult:
    config: ObjectiveConfig
    targets: Dict[str, TargetScore] = field(default_factory=dict)
    excluded: Dict[str, str] = field(default_factory=dict)
    left_out: List[Tuple[Observation, str]] = field(default_factory=list)

    def vector(self) -> Dict[str, object]:
        """Target -> score (or status): what a multi-objective search reads."""
        return {t: s.score for t, s in self.targets.items()}


def _in_season(d: datetime, cfg: ObjectiveConfig, season: Optional[str]) -> bool:
    if season is not None:
        return d.month in SEASONS[season]
    if cfg.season == "growing":
        return d.month in cfg.growing_months
    return True


def _score(target: str, matches: List[Match], cfg: ObjectiveConfig, floor: float) -> TargetScore:
    ts = TargetScore(target=target, status=NOT_COMPARED)
    if not matches:
        ts.reason = "no observation matched"
        return ts
    obs = [m.obs.value for m in matches]
    mod = [m.model for m in matches]
    rms_obs = math.sqrt(sum(v * v for v in obs) / len(obs))
    rms_mod = math.sqrt(sum(v * v for v in mod) / len(mod))
    if rms_obs > 0 and rms_mod < cfg.zero_signal_rel_tol * rms_obs:
        ts.n = len(matches)
        ts.reason = (f"model rms {rms_mod:.4g} below {cfg.zero_signal_rel_tol:.0%} of the "
                     f"observations' {rms_obs:.4g}: the model contributes no signal")
        return ts
    if target in LOG_TARGETS:
        bad = [m for m in matches if m.obs.value <= 0]
        if bad:
            ts.reason = f"{len(bad)} non-positive observations of a log target"
            return ts
        res = [math.log(max(m.model, floor)) - math.log(m.obs.value) for m in matches]
    else:
        res = [m.model - m.obs.value for m in matches]
    if cfg.point_weighting == "per_point":
        w = [1.0] * len(res)
    else:
        # each observed variable (site, series, layer, depth) weighs the same
        groups: Dict[tuple, int] = {}
        for m in matches:
            k = (m.obs.site, m.obs.series, m.obs.layer, m.obs.depth)
            groups[k] = groups.get(k, 0) + 1
        w = [1.0 / groups[(m.obs.site, m.obs.series, m.obs.layer, m.obs.depth)] for m in matches]
    total = sum(w)
    value = math.sqrt(sum(wi * r * r for wi, r in zip(w, res)) / total)
    if target not in LOG_TARGETS and rms_obs > 0 and abs(value - rms_obs) <= 1e-12 * rms_obs:
        ts.n = len(matches)
        ts.reason = "score equals the observations' own RMS"
        return ts
    ts.status, ts.value, ts.n = SCORED, value, len(matches)
    ts.residuals, ts.weights = res, [wi * len(w) / total for wi in w]
    ts.keys = observation_keys(target, matches)
    return ts


def observation_keys(target: str, matches: Sequence[Match]) -> List[str]:
    """Packet LM1: a key per match that names the observation, not the model
    layer it met (which can move with the thermocline)."""
    seen: Dict[str, int] = {}
    out = []
    for m in matches:
        o = m.obs
        k = f"{target}|{o.date:%Y-%m-%d}|{o.site}|{o.series}|{o.layer}|{'' if o.depth is None else o.depth}"
        seen[k] = seen.get(k, 0) + 1
        out.append(k if seen[k] == 1 else f"{k}#{seen[k]}")
    return out


def default_log_floor(observations: Sequence[Observation], target: str) -> float:
    pos = [o.value for o in observations if o.target == target and o.usable and o.value > 0]
    if not pos:
        return 0.0
    return 0.5 * min(pos)


def objectives(observations: Sequence[Observation], output, config: Optional[ObjectiveConfig] = None,
               *, segment: Optional[str] = None) -> ObjectiveResult:
    """The four objectives for one segment's output (an
    ``evaluator.SegmentOutput``)."""
    cfg = config or ObjectiveConfig()
    matches, left = match(observations, output, layers=cfg.layers, segment=segment)
    result = ObjectiveResult(config=cfg, excluded=dict(cfg.exclude), left_out=left)
    for target in TARGETS:
        if target in cfg.exclude:
            result.targets[target] = TargetScore(target, EXCLUDED, reason=cfg.exclude[target])
            continue
        floor = cfg.log_floor.get(target, default_log_floor(observations, target))
        mine = [m for m in matches if m.obs.target == target]
        if cfg.season == "per_season":
            ts = _score(target, mine, cfg, floor)
            for season in SEASONS:
                ts.seasons[season] = _score(
                    target, [m for m in mine if _in_season(m.obs.date, cfg, season)], cfg, floor)
            result.targets[target] = ts
        else:
            result.targets[target] = _score(
                target, [m for m in mine if _in_season(m.obs.date, cfg, None)], cfg, floor)
    return result


def scalarise(result: ObjectiveResult) -> float:
    """The concentrated Gaussian likelihood over the scored targets:
    ``sum_k n_k ln(sigma_k^2)``, sigma_k^2 the (weighted) mean squared
    residual of target k at this vector -- each target's residuals divided
    by its own sigma, no cross-target weight chosen by hand. For the local
    step and the final choice only. Raises when no target is scored."""
    total, used = 0.0, 0
    for ts in result.targets.values():
        if ts.status != SCORED:
            continue
        sigma2 = ts.value ** 2
        if sigma2 <= 0.0:
            raise ValueError(f"{ts.target}: zero residual, the likelihood is unbounded")
        total += ts.n * math.log(sigma2)
        used += 1
    if not used:
        raise ValueError("no target is scored; nothing to scalarise")
    return total


def normalised_residuals(result: ObjectiveResult) -> List[float]:
    """Every scored residual divided by its target's sigma (and weighted by
    sqrt of its point weight): the vector a least-squares step reads; its
    sum of squares is the number of points by construction."""
    out = []
    for ts in result.targets.values():
        if ts.status == SCORED:
            for r, w in zip(ts.residuals, ts.weights):
                out.append(math.sqrt(w) * r / ts.value)
    return out


# ---------------------------------------------------------------------------
# Performance indicators (packet R3.1)
# ---------------------------------------------------------------------------

#: Indicator seasons: May-October and December-March.
INDICATOR_SEASONS: Dict[str, Tuple[int, ...]] = {"growing": (5, 6, 7, 8, 9, 10), "winter": (12, 1, 2, 3)}
#: The fewest observations a seasonal indicator is computed from.
MIN_SEASON_N = 3


def indicators(obs: Sequence[float], mod: Sequence[float], *, log: bool = False,
               floor: float = 0.0) -> Dict[str, float]:
    """NSE, KGE (Gupta et al. 2009), Pearson r, percent bias, MAE, RMSE and
    bias of paired values. ``log``: NSE, KGE, r and RMSE on log values (the
    model held at ``floor`` as in ``_score``); pbias, MAE and bias always on
    plain values. An undefined number (no spread in the observations or the
    model) is NaN."""
    nan = float("nan")
    n = len(obs)
    out = {"n": n}
    if n == 0:
        return {**out, **{k: nan for k in ("nse", "kge", "r", "pbias", "mae", "rmse", "bias")}}
    out["bias"] = sum(m - o for o, m in zip(obs, mod)) / n
    out["mae"] = sum(abs(m - o) for o, m in zip(obs, mod)) / n
    s_obs = sum(obs)
    out["pbias"] = 100.0 * sum(m - o for o, m in zip(obs, mod)) / s_obs if s_obs else nan
    if log:
        if any(o <= 0 for o in obs):
            return {**out, "nse": nan, "kge": nan, "r": nan, "rmse": nan}
        o_ = [math.log(o) for o in obs]
        m_ = [math.log(max(m, floor)) if max(m, floor) > 0 else -math.inf for m in mod]
        if not all(math.isfinite(v) for v in m_):
            return {**out, "nse": nan, "kge": nan, "r": nan, "rmse": nan}
    else:
        o_, m_ = list(obs), list(mod)
    out["rmse"] = math.sqrt(sum((m - o) ** 2 for o, m in zip(o_, m_)) / n)
    o_mean, m_mean = sum(o_) / n, sum(m_) / n
    ss_obs = sum((o - o_mean) ** 2 for o in o_)
    ss_mod = sum((m - m_mean) ** 2 for m in m_)
    out["nse"] = 1.0 - sum((m - o) ** 2 for o, m in zip(o_, m_)) / ss_obs if ss_obs > 0 else nan
    if ss_obs > 0 and ss_mod > 0:
        r = sum((o - o_mean) * (m - m_mean) for o, m in zip(o_, m_)) / math.sqrt(ss_obs * ss_mod)
        out["r"] = r
        alpha = math.sqrt(ss_mod / ss_obs)
        beta = m_mean / o_mean if o_mean != 0 else nan
        out["kge"] = 1.0 - math.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    else:
        out["r"] = out["kge"] = nan
    return out


#: The keys ``agreement_indicators`` returns (packet PP1), in report order:
#: IA first (the main operational measure), then the RMSE components.
AGREEMENT_KEYS = ("n", "ia", "rmse", "rmses", "rmseu", "pse", "r2", "bias", "mae",
                  "a", "b", "obs_mean", "mod_mean")
#: Fewer pairs than this: no agreement indicators ("n < 3").
MIN_AGREEMENT_N = 3


def agreement_indicators(obs: Sequence[float], mod: Sequence[float], *, log: bool = False,
                         floor: float = 0.0) -> Dict[str, float]:
    """Willmott's (1981, 1982) agreement indicators of paired observed (O)
    and predicted (P) values (packet PP1).

    The ordinary least-squares line P^ = a + b O gives the error
    decomposition RMSE^2 = RMSEs^2 + RMSEu^2 (systematic: P^ - O;
    unsystematic: P - P^; exact, since the OLS residuals are orthogonal to
    1 and O) and PSE = RMSEs^2 / RMSE^2. IA is Willmott's d =
    1 - sum (P - O)^2 / sum (|P - Obar| + |O - Obar|)^2. ``r2`` is the
    squared Pearson correlation r^2 (the user's decision 27.11.2026; not the
    variance ratio sum (P - Obar)^2 / sum (O - Obar)^2). Bias = mean (P - O),
    MAE = mean |P - O|; ``obs_mean`` and ``mod_mean`` the means of O and P.

    ``log``: every number on log10 values (the model held at ``floor`` as
    the objectives hold it; a non-positive observation makes the set
    undefined). With fewer than ``MIN_AGREEMENT_N`` pairs every indicator is
    NaN (shown as "n < 3"). An undefined quantity (no spread in O) is NaN.

    Note (packet PP1, addition 3): regressing P on noisy O attenuates b, so
    even a perfect model has PSE > 0 against noisy observations; RMSEu also
    holds timing errors. Read PSE comparatively, not as an absolute grade."""
    nan = float("nan")
    n = len(obs)
    if n != len(mod):
        raise ValueError(f"{n} observations but {len(mod)} model values")
    out: Dict[str, float] = {"n": n}
    if n < MIN_AGREEMENT_N:
        return {k: out.get(k, nan) for k in AGREEMENT_KEYS}
    if log:
        held = [max(m, floor) for m in mod]
        if any(o <= 0 for o in obs) or any(h <= 0 for h in held):
            return {k: out.get(k, nan) for k in AGREEMENT_KEYS}
        o_ = [math.log10(o) for o in obs]
        p_ = [math.log10(h) for h in held]
    else:
        o_, p_ = [float(o) for o in obs], [float(m) for m in mod]
    o_mean, p_mean = sum(o_) / n, sum(p_) / n
    out["obs_mean"], out["mod_mean"] = o_mean, p_mean
    d = [p - o for o, p in zip(o_, p_)]
    sse = sum(x * x for x in d)
    out["bias"] = sum(d) / n
    out["mae"] = sum(abs(x) for x in d) / n
    out["rmse"] = math.sqrt(sse / n)
    potential = sum((abs(p - o_mean) + abs(o - o_mean)) ** 2 for o, p in zip(o_, p_))
    out["ia"] = 1.0 - sse / potential if potential > 0 else (1.0 if sse == 0 else nan)
    s_oo = sum((o - o_mean) ** 2 for o in o_)
    s_pp = sum((p - p_mean) ** 2 for p in p_)
    s_op = sum((o - o_mean) * (p - p_mean) for o, p in zip(o_, p_))
    if s_oo > 0:
        b = s_op / s_oo
        a = p_mean - b * o_mean
        fit = [a + b * o for o in o_]
        mses = sum((f - o) ** 2 for f, o in zip(fit, o_)) / n
        mseu = sum((p - f) ** 2 for p, f in zip(p_, fit)) / n
        out.update(a=a, b=b, rmses=math.sqrt(mses), rmseu=math.sqrt(mseu),
                   pse=mses / (sse / n) if sse > 0 else 0.0,
                   r2=s_op * s_op / (s_oo * s_pp) if s_pp > 0 else nan)
    return {k: out.get(k, nan) for k in AGREEMENT_KEYS}


def target_indicators(observations: Sequence[Observation], output, config: Optional[ObjectiveConfig] = None,
                      *, segment: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    """Per target, ``indicators`` on the pairs the objectives score (same
    matching, layers, season and log floor), plus ``growing_*`` and
    ``winter_*`` rmse, bias and nse from the same pairs without the season
    filter, when a season has at least ``MIN_SEASON_N`` of them."""
    cfg = config or ObjectiveConfig()
    matches, _ = match(observations, output, layers=cfg.layers, segment=segment)
    out: Dict[str, Dict[str, float]] = {}
    for target in TARGETS:
        if target in cfg.exclude:
            continue
        log = target in LOG_TARGETS
        floor = cfg.log_floor.get(target, default_log_floor(observations, target))
        mine = [m for m in matches if m.obs.target == target]
        used = [m for m in mine if _in_season(m.obs.date, cfg, None)]
        ind = indicators([m.obs.value for m in used], [m.model for m in used], log=log, floor=floor)
        for season, months in INDICATOR_SEASONS.items():
            ms = [m for m in mine if m.obs.date.month in months]
            if len(ms) >= MIN_SEASON_N:
                s = indicators([m.obs.value for m in ms], [m.model for m in ms], log=log, floor=floor)
                for k in ("rmse", "bias", "nse"):
                    ind[f"{season}_{k}"] = s[k]
        out[target] = ind
    return out


# ---------------------------------------------------------------------------
# A plain comparison table (packet R2 A1, main.py --compare-observations)
# ---------------------------------------------------------------------------

#: Season name -> months (None: the whole year). "summer" is June-August.
COMPARE_SEASONS: Dict[str, Optional[Tuple[int, ...]]] = {
    "all": None, "summer": (6, 7, 8), "jja": (6, 7, 8), "mjjaso": (5, 6, 7, 8, 9, 10),
}
COMPARE_COLUMNS = ("season", "target", "layer", "unit", "n", "obs_mean", "model_mean", "bias", "rmse",
                   "mae", "pbias", "nse", "kge", "r", "nse_kge_scale", "first", "last")


def compare_table(observations: Sequence[Observation], output, seasons: Sequence[str] = ("all", "jja", "mjjaso"),
                  *, segment: Optional[str] = None, window: Optional[Tuple[datetime, datetime]] = None
                  ) -> Tuple[List[Dict[str, object]], List[Tuple[Observation, str]]]:
    """Per season x target x layer: n, observed and model means, bias
    (model - observed), RMSE, MAE and percent bias in the target's own unit
    (no logs: a table to read, not an objective), and NSE, KGE and Pearson r
    on the scale the objectives use (log for TP and chl-a, named in
    ``nse_kge_scale``; packet R3.1). Layers: ``surface`` (the column while mixed,
    the epilimnion while stratified) and ``hypolimnion``; matching as
    ``match`` with ``layers="surface_and_hypolimnion"``. ``window`` keeps
    the observations of that period only. Returns the rows and the
    observations left out with the reason."""
    for s in seasons:
        if s not in COMPARE_SEASONS:
            raise ValueError(f"season {s!r}: use one of {', '.join(COMPARE_SEASONS)}")
    obs = [o for o in observations
           if window is None or window[0] <= o.date <= window[1]]
    matches, left = match(obs, output, layers="surface_and_hypolimnion", segment=segment)
    rows: List[Dict[str, object]] = []
    for season in seasons:
        months = COMPARE_SEASONS[season]
        for target in TARGETS:
            for layer in ("surface", "hypolimnion"):
                ms = [m for m in matches if m.obs.target == target
                      and (m.model_layer == "hypo") == (layer == "hypolimnion")
                      and (months is None or m.obs.date.month in months)]
                if not ms:
                    continue
                n = len(ms)
                o_mean = sum(m.obs.value for m in ms) / n
                m_mean = sum(m.model for m in ms) / n
                log = target in LOG_TARGETS
                ind = indicators([m.obs.value for m in ms], [m.model for m in ms], log=log,
                                 floor=default_log_floor(obs, target))
                rows.append({
                    "season": season, "target": target, "layer": layer, "unit": TARGET_UNITS[target], "n": n,
                    "obs_mean": o_mean, "model_mean": m_mean, "bias": m_mean - o_mean,
                    "rmse": math.sqrt(sum((m.model - m.obs.value) ** 2 for m in ms) / n),
                    "mae": ind["mae"], "pbias": ind["pbias"], "nse": ind["nse"], "kge": ind["kge"], "r": ind["r"],
                    "nse_kge_scale": "log" if log else "plain",
                    "first": min(m.obs.date for m in ms).strftime("%Y-%m-%d"),
                    "last": max(m.obs.date for m in ms).strftime("%Y-%m-%d"),
                })
    return rows, left
