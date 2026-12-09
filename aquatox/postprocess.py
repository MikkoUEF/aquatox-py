# aquatox/postprocess.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Packet PP1: predicted vs observed, with the agreement indicators in every
figure.

After any run, ``compare`` pairs one or more *predicted* sources with one
*observed* source per target x segment x layer, computes Willmott's
indicators (``objectives.agreement_indicators``: IA, RMSE, RMSEs, RMSEu,
PSE, R^2 = r^2, bias, MAE, the LS line a + b O) separately for the fit and
validation periods, and draws a time series and a scatter plot per group
with the indicator table under the axes. The same rows go to a CSV and a
JSON file.

**Sources are interchangeable** (each becomes ``evaluator.SegmentOutput``s
by segment, so ``objectives.match`` pairs them all alike):

* the port: a study ``.txt`` run here (``from_study``: the only source with
  the hypolimnion and the day's thermocline, so the only one that matches
  hypolimnion samples of a stratified single-segment study), a run CSV
  (``from_csv``: ``main.py``'s ``<study>_series.csv`` or a linked segment's
  ``<prefix>_<seg>.csv``) or all of a linked run's CSVs (``from_linked_csvs``);
* Windows AQUATOX results stored in a study export (``from_windows``, the
  existing decoder; the control or the perturbed run, chosen by the slot
  Windows stored it in, not by position: span 0 is often the perturbed
  run, packet MW1);
* observations: embedded in a study (``objectives.read_embedded_observations``),
  a HERTTA table (``objectives.read_hertta``), the lake library's table
  (``read_library_table``), or any model source taken as "observed"
  (``observations_from_source``: port vs Windows).

**Periods**: from a calibration spec (``[fit]``, ``[validation]``), or given;
none: one period, "whole period".

**Reference model** (packet PP1, addition 2): the observed mean seasonal
cycle of the *fit-period* observations of the same target x segment x layer
(monthly means at mid-month, linearly interpolated to the day; a month with
no data takes the nearest months' values and is flagged). Its IA is shown
beside the model's, with the skill score SS = 1 - MSE_model / MSE_clim
(> 0: better than the climatology).

**Uncertainty** (addition 1): a 90 % percentile bootstrap interval of IA and
RMSE from 2000 resamples of the matched pairs (fixed seed). Daily pairs
(e.g. a model taken as observed; ``is_daily``: at least 90 distinct days,
one day apart on median, same-day duplicates not counted) are strongly
autocorrelated: they are resampled in moving blocks of 30 pairs instead of
one by one. Fewer than 10 pairs: the interval is printed with a warning
sign.

**PSE** (addition 3): regressing P on noisy O attenuates the slope, so even
a perfect model has PSE > 0 against noisy observations, and RMSEu holds
timing errors as well as noise. Compare PSE between models, periods or
versions on the same data; do not grade it on its own.

**IA scale** (the user's own estimate, not a literature value): < 0.4 worse
than random, > 0.6 possible to interpret, > 0.7 useful, > 0.8 good, > 0.9
very good. Figures colour the IA cell by it.

**Leave-one-year-out** (``loyo_rows``): the indicators of each year's pairs,
the climatology from the other years; running the folds' calibrations is
the calibration service's job, not this module's.

Figures need matplotlib (extra ``[plots]``); everything else is standard
library.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from . import objectives as ob
from .evaluator import SegmentOutput

LAYERS = ("surface", "hypolimnion")
#: Bootstrap settings (addition 1).
N_BOOT = 2000
BOOT_SEED = 20261127
BOOT_LEVEL = 0.90
BLOCK_DAYS = 30
FEW_PAIRS = 10
#: IA scale (a verbal scale for the index of agreement, as used in teaching the evaluation of
#: regression models; not from the AQUATOX documentation): lower bound, label.
IA_SCALE = ((0.9, "very good"), (0.8, "good"), (0.7, "useful"), (0.6, "interpretable"),
            (0.4, "weak"), (-math.inf, "worse than random"))

ROW_FIELDS = ("predicted", "observed", "target", "unit", "segment", "layer", "period", "start", "end",
              "scale") + ob.AGREEMENT_KEYS + (
              "ia_lo", "ia_hi", "rmse_lo", "rmse_hi", "bootstrap", "clim_ia", "clim_rmse", "ss",
              "clim_filled_months", "note")


def ia_label(ia: float) -> str:
    if ia is None or not math.isfinite(ia):
        return ""
    return next(lbl for lo, lbl in IA_SCALE if ia > lo or lo == -math.inf)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

@dataclass
class Source:
    """A predicted (or observed) source: SegmentOutputs by segment id (None
    for a single-segment study)."""

    label: str
    outputs: Dict[Optional[str], SegmentOutput]
    kind: str = ""               # port-run | port-csv | windows
    path: str = ""
    #: a port run: whether it was the control run (packet MW1)
    control_run: bool = False
    #: Windows results: the stored run read (``regression.StoredRun``),
    #: "control", "perturbed" or None, the file's warnings, and the
    #: "Reference run: ..." line
    stored_run: Optional[object] = None
    run_kind: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    description: str = ""


def canonical_target(name: str) -> str:
    key = name.strip().lower().replace("_", "-")
    aliases = {"tp": "TP", "tn": "TN", "o2": "O2", "oxygen": "O2", "do": "O2",
               "chl-a": "Chl-a", "chla": "Chl-a", "chl": "Chl-a", "chlorophyll": "Chl-a"}
    if key not in aliases:
        raise ValueError(f"unknown target {name!r}: use TP, TN, O2 or Chl-a")
    return aliases[key]


def _from_seriesset(ss) -> SegmentOutput:
    """The target columns of a ``regression.SeriesSet``, by the port's own
    column names or the reference aliases (``REFERENCE_NAME_ALIASES``)."""
    from .regression import REFERENCE_NAME_ALIASES, normalize_name
    out = SegmentOutput()
    wanted = set(ob.TARGET_COLUMNS.values())
    for name, series in ss.series.items():
        col = name if name in wanted else REFERENCE_NAME_ALIASES.get(normalize_name(name))
        if col in wanted and col not in out.series:
            out.series[col] = {datetime(t.year, t.month, t.day): float(v) for t, v in series.items()
                               if v is not None and math.isfinite(float(v))}
            out.units[col] = ss.units.get(name, "")
    return out


def from_study(path, *, mode: Optional[str] = None, segments: Optional[Sequence[str]] = None,
               label: Optional[str] = None, step: str = "file", spinup_years: float = 0,
               cache: Optional[str] = None, control_run: bool = False) -> Source:
    """Run a study with the port (``evaluator.evaluate``, daily rows, the
    study's own step setting) and keep the four targets, the hypolimnion
    and the thermocline of every segment. ``cache``: an
    ``evaluator.Cache`` directory, so a rerun (e.g. new figures) is not
    another model run. ``control_run``: Windows' control run of the study
    (``aquatox.control_run``, packet MW1)."""
    from .evaluator import evaluate
    res = evaluate(path, None, mode=mode, segments=segments, step=step, spinup_years=spinup_years, cache=cache,
                   control_run=control_run)
    if res.status != "ok":
        raise RuntimeError(f"the port's run of {path} failed: {res.reason}")
    outputs = {(seg or None): out for seg, out in res.segments.items()}
    run = ", control run" if control_run else ""
    return Source(label or f"port ({res.model_mode}{run})", outputs, "port-run", str(path),
                  control_run=bool(control_run))


def from_csv(path, *, segment: Optional[str] = None, label: Optional[str] = None) -> Source:
    """One run CSV (the surface / whole-column rows only: the CSV holds no
    hypolimnion or thermocline)."""
    from .regression import read_reference_csv
    ss = read_reference_csv(path)
    return Source(label or Path(path).stem, {segment: _from_seriesset(ss)}, "port-csv", str(path))


def from_linked_csvs(prefix, *, segments: Optional[Sequence[str]] = None, label: Optional[str] = None) -> Source:
    """A linked run's per-segment CSVs ``<prefix>_<segment>.csv``
    (``aquatox.linked_run``, ``regression_cli --linked``)."""
    prefix = Path(prefix)
    outputs: Dict[Optional[str], SegmentOutput] = {}
    for p in sorted(prefix.parent.glob(prefix.name + "_*.csv")):
        seg = p.stem[len(prefix.name) + 1:]
        if segments and seg not in segments:
            continue
        outputs[seg] = from_csv(p, segment=seg).outputs[seg]
    if not outputs:
        raise FileNotFoundError(f"no {prefix.name}_<segment>.csv next to {prefix}")
    return Source(label or prefix.name, outputs, "port-csv", str(prefix))


def mark_pair(src: Source, epi: str, hypo: str) -> Source:
    """Packet TL1.2: mark two segments of ``src`` as a linked stratified
    pair (``SegmentOutput.pair_layer``), so ``pair`` matches the surface
    samples to ``epi`` and the deep ones to ``hypo``. A port run of the
    study (``from_study``) knows its pairs; a CSV does not."""
    for seg, side in ((epi, "epi"), (hypo, "hypo")):
        if seg not in src.outputs:
            raise KeyError(f"--pair: {src.label} has no segment {seg!r} ({', '.join(map(str, src.outputs))})")
        src.outputs[seg].pair_layer = side
    return src


def from_windows(path, *, span="default", segments: Optional[Sequence[str]] = None,
                 label: Optional[str] = None) -> Source:
    """Windows AQUATOX results stored in a study export. ``span``:
    "control" or "perturbed" (by the slot Windows stored the run in),
    "default" (control if stored, else perturbed), or "first", "last" or an
    index (``regression.select_reference_run``; packet MW1: span 0 is not
    the control run in most files). ``Source.stored_run``/``.run_kind`` say
    which run was read; ``.warnings`` the file's several runs of one
    period."""
    from .linked import is_linked_text, load_linked_study
    from .regression import read_reference_aquatox_text
    text = Path(path).read_text(encoding="latin-1", errors="replace")
    outputs: Dict[Optional[str], SegmentOutput] = {}
    refs = []
    if is_linked_text(text[:200]):
        st = load_linked_study(path)
        for seg in st.segments:
            if segments and seg not in segments:
                continue
            ref = read_reference_aquatox_text(st.segment_text(seg), f"{seg}.txt", span=span)
            refs.append(ref)
            outputs[seg] = _from_seriesset(ref)
    else:
        ref = read_reference_aquatox_text(text, Path(path).name, span=span)
        refs.append(ref)
        outputs[None] = _from_seriesset(ref)
    first = refs[0] if refs else None
    kind = getattr(first, "reference_kind", None)
    run = getattr(first, "reference_run", None)
    period = f", {run.first:%d.%m.%Y}..{run.last:%d.%m.%Y}" if run is not None and run.first else ""
    what = kind or f"span {run.index if run is not None else span}"
    src = Source(label or f"Windows AQUATOX ({what}{period})",
                 outputs, "windows", str(path), stored_run=run, run_kind=kind)
    src.warnings = sorted({w for r in refs for w in getattr(r, "warnings", [])})
    src.description = next((n for n in getattr(first, "notes", []) if n.startswith("Reference run:")), "")
    return src


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------

def read_library_table(path, *, source: Optional[str] = None, file_segment: Optional[str] = None,
                       segment: Optional[str] = None, usable_only: bool = False) -> List[ob.Observation]:
    """The lake library's observation table (e.g.
    ``observations_with_flags.csv``:
    source, segment, site, series, target, layer, unit, vseg, date, value,
    ..., usable), filtered to one study file (``source``) and one file
    segment, and given the port's ``segment`` id. Values are converted to
    the model's unit; an unknown unit makes the row unusable."""
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if source and r["source"] != source:
                continue
            if file_segment and r["segment"] != file_segment:
                continue
            target = r["target"]
            if target not in ob.TARGET_COLUMNS:
                continue
            factor = ob.unit_factor(target, r["unit"])
            usable = r.get("usable", "True") == "True" and factor is not None
            if usable_only and not usable:
                continue
            _, layer, depth = ob.target_of_series(r["series"])
            raw = float(r["value"])
            out.append(ob.Observation(
                site=r["site"], segment=segment, target=target, layer=r.get("layer") or layer, depth=depth,
                date=datetime.strptime(r["date"], "%Y-%m-%d"), value=raw * (factor or 1.0), usable=usable,
                source=r["source"], series=f"{r['segment']}|{r['series']}",
                note="" if factor is not None else f"unit {r['unit']!r} not known", raw_value=raw))
    return out


def read_observations(path, *, segment: Optional[str] = None, flags: Optional[str] = None,
                      library_source: Optional[str] = None,
                      library_segment: Optional[str] = None) -> List[ob.Observation]:
    """Observations from a study ``.txt`` (embedded; ``flags`` applies the
    library's usability flags), a HERTTA table or the library table
    (recognised by the header)."""
    p = Path(path)
    if p.suffix.lower() == ".txt":
        obs = ob.read_embedded_observations(p)
        return ob.apply_flags(obs, flags) if flags else obs
    with open(p, encoding="utf-8") as f:
        header = f.readline()
    if "AnalyteCode" in header:
        return ob.read_hertta(p, segment=segment)
    if "in_sim_window" in header and "target" in header:
        return read_library_table(p, source=library_source, file_segment=library_segment, segment=segment)
    raise ValueError(f"{p.name}: not a study, a HERTTA table or the library table (header {header.strip()!r})")


#: A series whose median falls outside these bounds (in the model's unit) is
#: taken as mislabelled and made unusable -- never converted. The bounds are
#: wide on purpose [assumption]: lake TN 0.01-20 mg/L, TP 0.0005-2 mg/L,
#: O2 0-25 mg/L, chlorophyll a 0-500 ug/L. Example: the optional Finnish study's "Obs TN epi"
#: says mg/L and holds 320-800, which are ug/L values.
PLAUSIBLE_MEDIAN = {"TN": (0.01, 20.0), "TP": (0.0005, 2.0), "O2": (0.0, 25.0), "Chl-a": (0.0, 500.0)}


def check_plausibility(observations: Sequence[ob.Observation]) -> Tuple[List[ob.Observation], List[str]]:
    """Observations with every series whose median is implausible for its
    target's unit made unusable (with a note), and one warning per such
    series."""
    from dataclasses import replace
    by: Dict[tuple, List[float]] = {}
    for o in observations:
        if o.target in PLAUSIBLE_MEDIAN and o.usable:
            by.setdefault((o.source, o.series, o.target), []).append(o.value)
    bad: Dict[tuple, str] = {}
    for key, vals in by.items():
        vals = sorted(vals)
        med = vals[len(vals) // 2]
        lo, hi = PLAUSIBLE_MEDIAN[key[2]]
        if not lo <= med <= hi:
            bad[key] = (f"median {med:g} outside the plausible {lo:g}-{hi:g} {ob.TARGET_UNITS[key[2]]}: "
                        "unit mislabelled? series not used")
    out = [replace(o, usable=False, note="; ".join(filter(None, [o.note, bad[(o.source, o.series, o.target)]])))
           if (o.source, o.series, o.target) in bad else o for o in observations]
    return out, [f"{k[1]} ({k[0]}): {why}" for k, why in bad.items()]


def select_series(observations: Sequence[ob.Observation], pattern: Optional[str]) -> List[ob.Observation]:
    """Only the observations whose series name (after the file segment)
    matches the regular expression ``pattern`` (e.g. to drop duplicate
    representations of the same samples)."""
    if not pattern:
        return list(observations)
    import re
    rx = re.compile(pattern)
    return [o for o in observations if rx.search(o.series.split("|", 1)[-1])]


def observations_from_source(src: Source, targets: Sequence[str] = ob.TARGETS) -> List[ob.Observation]:
    """A model source taken as "observed" (port vs Windows): every day of
    every target, surface rows as ``epi``, hypolimnion rows as ``hypo``."""
    out = []
    for seg, so in src.outputs.items():
        for t in targets:
            col = ob.TARGET_COLUMNS[t]
            for layer, part in (("epi", so.series), ("hypo", so.hypolimnion)):
                for d, v in sorted(part.get(col, {}).items()):
                    out.append(ob.Observation(site=src.label, segment=seg, target=t, layer=layer, depth=None,
                                              date=d, value=v, source=src.label, series=f"{src.label}|{layer}"))
    return out


# ---------------------------------------------------------------------------
# Pairs, periods, climatology, bootstrap
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Period:
    name: str
    start: datetime
    end: datetime

    def contains(self, d: datetime) -> bool:
        return self.start <= d <= self.end


@dataclass
class Pairs:
    """The matched pairs of one predicted source in one target x segment x
    layer, in date order."""

    predicted: str
    target: str
    segment: Optional[str]
    layer: str
    dates: List[datetime] = field(default_factory=list)
    obs: List[float] = field(default_factory=list)
    mod: List[float] = field(default_factory=list)
    #: The matched observations themselves (for ``compare``'s common set).
    matched: List[ob.Observation] = field(default_factory=list, repr=False)

    def keep_only(self, wanted: set) -> int:
        """Keep the pairs whose observation (by identity) is in ``wanted``;
        returns how many were dropped."""
        idx = [i for i, o in enumerate(self.matched) if id(o) in wanted]
        dropped = len(self.matched) - len(idx)
        for name in ("dates", "obs", "mod", "matched"):
            setattr(self, name, [getattr(self, name)[i] for i in idx])
        return dropped

    def within(self, period: Optional[Period] = None, keep: Optional[Callable[[datetime], bool]] = None
               ) -> Tuple[List[datetime], List[float], List[float]]:
        idx = [i for i, d in enumerate(self.dates)
               if (period is None or period.contains(d)) and (keep is None or keep(d))]
        return [self.dates[i] for i in idx], [self.obs[i] for i in idx], [self.mod[i] for i in idx]


def pair(observations: Sequence[ob.Observation], src: Source, targets: Sequence[str] = ob.TARGETS,
         *, layers: str = "surface", segments: Optional[Sequence[str]] = None
         ) -> Tuple[List[Pairs], List[Tuple[ob.Observation, str]]]:
    """``objectives.match`` per segment of ``src``: the pairs by target x
    segment x layer ("surface" = the column while mixed, the epilimnion
    while stratified; "hypolimnion"), and the observations left out."""
    mode = "surface_and_hypolimnion" if layers in ("both", "surface_and_hypolimnion") else "surface"
    groups: Dict[tuple, Pairs] = {}
    left: List[Tuple[ob.Observation, str]] = []
    for seg, so in src.outputs.items():
        if segments and seg not in segments:
            continue
        mine = [o for o in observations if o.segment == seg and o.target in targets]
        if seg is None and src.kind != "port-run" and not so.thermocline:
            # A CSV or a Windows export holds no hypolimnion and no
            # thermocline: a deep sample would meet the surface series as if
            # the lake were mixed every day. (A linked segment is its own
            # layer, so its samples stay.)
            deep = [o for o in mine if o.layer in ("hypo", "deep") or (o.depth is not None and o.depth > 2.0)]
            left += [(o, "deep sample: this source has no hypolimnion or thermocline") for o in deep]
            gone = {id(o) for o in deep}
            mine = [o for o in mine if id(o) not in gone]
        matches, lo = ob.match(mine, so, layers=mode, segment=seg)
        left += lo
        for m in sorted(matches, key=lambda m: m.obs.date):
            layer = "hypolimnion" if m.model_layer == "hypo" else "surface"
            key = (m.obs.target, seg, layer)
            g = groups.setdefault(key, Pairs(src.label, m.obs.target, seg, layer))
            g.dates.append(m.obs.date)
            g.obs.append(m.obs.value)
            g.mod.append(m.model)
            g.matched.append(m.obs)
    return [groups[k] for k in sorted(groups, key=lambda k: (ob.TARGETS.index(k[0]), str(k[1]), LAYERS.index(k[2])))], left


def _mid_month(year: int, month: int) -> datetime:
    return datetime(year, month, 15)


def climatology(dates: Sequence[datetime], values: Sequence[float], *, log: bool = False
                ) -> Tuple[Optional[Callable[[datetime], float]], List[int]]:
    """The observed mean seasonal cycle of ``values``: monthly means (of
    log10 values with ``log``, i.e. geometric means) anchored at mid-month,
    linear between anchors around the year; a month without data takes the
    mean of its nearest months with data and is listed as filled. None when
    there is no data."""
    by_month: Dict[int, List[float]] = {}
    for d, v in zip(dates, values):
        if log and v <= 0:
            continue
        by_month.setdefault(d.month, []).append(math.log10(v) if log else v)
    if not by_month:
        return None, []
    mean = {m: sum(v) / len(v) for m, v in by_month.items()}
    filled = []
    for m in range(1, 13):
        if m in mean:
            continue
        for k in range(1, 7):
            near = [((m - 1 + s) % 12) + 1 for s in (-k, k)]
            have = [mean[x] for x in near if x in by_month]
            if have:
                mean[m] = sum(have) / len(have)
                filled.append(m)
                break

    def at(d: datetime) -> float:
        anchor = _mid_month(d.year, d.month)
        if d >= anchor:
            nxt = (anchor.replace(day=1) + timedelta(days=32)).replace(day=15)
            a, b, ma, mb = anchor, nxt, d.month, nxt.month
        else:
            prev = (anchor.replace(day=1) - timedelta(days=1)).replace(day=15)
            a, b, ma, mb = prev, anchor, prev.month, d.month
        w = (d - a).total_seconds() / (b - a).total_seconds()
        v = (1 - w) * mean[ma] + w * mean[mb]
        return 10 ** v if log else v

    return at, sorted(filled)


def _ia_rmse(o: Sequence[float], p: Sequence[float]) -> Tuple[float, float]:
    n = len(o)
    om = sum(o) / n
    sse = sum((b - a) ** 2 for a, b in zip(o, p))
    pot = sum((abs(b - om) + abs(a - om)) ** 2 for a, b in zip(o, p))
    ia = 1.0 - sse / pot if pot > 0 else (1.0 if sse == 0 else float("nan"))
    return ia, math.sqrt(sse / n)


def is_daily(dates: Sequence[datetime]) -> bool:
    """A daily series (e.g. a model taken as observed): at least
    3 x ``BLOCK_DAYS`` distinct days, one day apart on median. Same-day
    duplicate samples do not make a sparse set daily."""
    days = sorted(set(dates))
    if len(days) < 3 * BLOCK_DAYS:
        return False
    gaps = sorted((b - a).days for a, b in zip(days, days[1:]))
    return gaps[len(gaps) // 2] <= 1


def bootstrap(dates: Sequence[datetime], obs: Sequence[float], mod: Sequence[float], *, log: bool = False,
              floor: float = 0.0, n_boot: int = N_BOOT, seed: int = BOOT_SEED, level: float = BOOT_LEVEL,
              block: Optional[int] = None) -> Dict[str, object]:
    """Percentile bootstrap intervals of IA and RMSE (addition 1). ``block``
    None picks the method: pairs closer than two days apart on median are
    resampled in moving blocks of ``BLOCK_DAYS`` pairs, others one by one."""
    n = len(obs)
    nan = float("nan")
    if n < ob.MIN_AGREEMENT_N:
        return {"ia": (nan, nan), "rmse": (nan, nan), "method": ""}
    if log:
        o = [math.log10(v) for v in obs]
        p = [math.log10(max(v, floor)) for v in mod]
    else:
        o, p = list(obs), list(mod)
    if block is None:
        block = BLOCK_DAYS if is_daily(dates) else 1
    block = max(1, min(block, n))
    rng = random.Random(seed)
    ias, rmses = [], []
    for _ in range(n_boot):
        idx: List[int] = []
        while len(idx) < n:
            s = rng.randrange(0, n - block + 1)
            idx.extend(range(s, s + block))
        idx = idx[:n]
        ia, rmse = _ia_rmse([o[i] for i in idx], [p[i] for i in idx])
        if math.isfinite(ia):
            ias.append(ia)
        rmses.append(rmse)

    def pct(xs: List[float]) -> Tuple[float, float]:
        if not xs:
            return nan, nan
        xs = sorted(xs)
        lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2

        def q(f):
            k = f * (len(xs) - 1)
            i = int(math.floor(k))
            j = min(i + 1, len(xs) - 1)
            return xs[i] + (xs[j] - xs[i]) * (k - i)
        return q(lo_q), q(hi_q)

    return {"ia": pct(ias), "rmse": pct(rmses),
            "method": "iid" if block == 1 else f"moving block {block}"}


# ---------------------------------------------------------------------------
# Indicator rows
# ---------------------------------------------------------------------------

def _row(pairs: Pairs, observed: str, period: Period, d, o, m, *, log: bool, floor: float,
         clim: Optional[Callable[[datetime], float]], filled: List[int]) -> Dict[str, object]:
    ind = ob.agreement_indicators(o, m, log=log, floor=floor)
    row: Dict[str, object] = {
        "predicted": pairs.predicted, "observed": observed, "target": pairs.target,
        "unit": ob.TARGET_UNITS[pairs.target], "segment": pairs.segment or "", "layer": pairs.layer,
        "period": period.name, "start": f"{period.start:%Y-%m-%d}", "end": f"{period.end:%Y-%m-%d}",
        "scale": "log10" if log else "raw", **ind,
    }
    notes = []
    if ind["n"] < ob.MIN_AGREEMENT_N:
        notes.append("n < 3: no indicators")
    elif ind["n"] < FEW_PAIRS:
        notes.append("n < 10: wide uncertainty")
    bs = bootstrap(d, o, m, log=log, floor=floor)
    row.update(ia_lo=bs["ia"][0], ia_hi=bs["ia"][1], rmse_lo=bs["rmse"][0], rmse_hi=bs["rmse"][1],
               bootstrap=bs["method"])
    nan = float("nan")
    row.update(clim_ia=nan, clim_rmse=nan, ss=nan, clim_filled_months=" ".join(map(str, filled)))
    if clim is not None and ind["n"] >= ob.MIN_AGREEMENT_N:
        c = [clim(x) for x in d]
        ci = ob.agreement_indicators(o, c, log=log, floor=floor)
        row["clim_ia"], row["clim_rmse"] = ci["ia"], ci["rmse"]
        if ci["rmse"] and math.isfinite(ci["rmse"]) and ci["rmse"] > 0:
            row["ss"] = 1.0 - (ind["rmse"] / ci["rmse"]) ** 2
    elif clim is None:
        notes.append("no fit-period observations for the climatology")
    row["note"] = "; ".join(notes)
    return row


def _floor(observations: Sequence[ob.Observation], target: str) -> float:
    return ob.default_log_floor(observations, target)


def indicator_rows(groups: Sequence[Pairs], observations: Sequence[ob.Observation], periods: Sequence[Period],
                   *, observed: str, log: bool = False, fit: Optional[Period] = None) -> List[Dict[str, object]]:
    """One row per group x period. The climatology comes from the
    observations of ``fit`` (the first period when None) of the same
    target x segment x layer."""
    fit = fit or periods[0]
    rows = []
    for g in groups:
        fd, fo, _ = g.within(fit)
        clim, filled = climatology(fd, fo, log=log)
        floor = _floor(observations, g.target)
        for per in periods:
            d, o, m = g.within(per)
            # The climatology is built from the fit period's own observations, so in the fit period
            # it would be judged in-sample (IA clim near 1, SS meaningless): report it out of sample only.
            in_sample = per.name == fit.name and per.start == fit.start and per.end == fit.end
            row = _row(g, observed, per, d, o, m, log=log, floor=floor, clim=None if in_sample else clim,
                       filled=filled)
            if in_sample and clim is not None:
                row["note"] = "; ".join(x for x in (row["note"], "IA clim and SS: validation period only") if x)
            rows.append(row)
    return rows


def loyo_rows(groups: Sequence[Pairs], observations: Sequence[ob.Observation], *, observed: str,
              log: bool = False, years: Optional[Sequence[int]] = None) -> List[Dict[str, object]]:
    """Leave-one-year-out (calendar years): for each year, the indicators of
    that year's pairs and the climatology of all other years' observations
    -- the per-fold computation a calibration campaign reports."""
    rows = []
    for g in groups:
        ys = sorted(set(d.year for d in g.dates)) if years is None else list(years)
        floor = _floor(observations, g.target)
        for y in ys:
            per = Period(f"LOYO {y}", datetime(y, 1, 1), datetime(y, 12, 31))
            od, oo, _ = g.within(keep=lambda d, y=y: d.year != y)
            clim, filled = climatology(od, oo, log=log)
            d, o, m = g.within(per)
            rows.append(_row(g, observed, per, d, o, m, log=log, floor=floor, clim=clim, filled=filled))
    return rows


def write_rows(rows: Sequence[Dict[str, object]], out_dir: Path, stem: str = "indicators") -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cp, jp = out_dir / f"{stem}.csv", out_dir / f"{stem}.json"
    with open(cp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ROW_FIELDS, delimiter=";")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and not math.isfinite(v) else v)
                        for k, v in r.items() if k in ROW_FIELDS})
    with open(jp, "w", encoding="utf-8", newline="") as f:
        json.dump([{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()}
                   for r in rows], f, indent=1)
    return cp, jp


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

#: Okabe-Ito, as aquatox.svgplot (colour-blind safe); observations in black.
COLOURS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
IA_FILL = {"very good": "#c7e9c0", "good": "#d9f0d3", "useful": "#f0f9e8", "interpretable": "#fff7bc",
           "weak": "#fee0b6", "worse than random": "#fcbba1"}
TABLE_COLUMNS = ("source / period", "n", "IA [90 %]", "IA clim", "SS", "RMSE [90 %]", "RMSEs", "RMSEu",
                 "PSE", "R² (r²)", "Bias", "MAE")


def _fmt(v, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if v == 0:
        return "0"
    if abs(v) >= 1000 or abs(v) < 0.001:
        return f"{v:.2e}"
    return f"{v:.{digits}g}"


def _ia(v) -> str:
    """IA, SS and the like: three decimals (0.999 must not print as 1)."""
    if v is None or not math.isfinite(v):
        return "–"
    return f"{v:.3f}" if abs(v) < 10 else f"{v:.3g}"


def _table_cells(rows: Sequence[Dict[str, object]], several: bool) -> Tuple[List[List[str]], List[str]]:
    cells, fills = [], []
    for r in rows:
        name = (f"{r['predicted']} / {r['period']}" if several else str(r["period"]))
        if r["n"] < ob.MIN_AGREEMENT_N:
            cells.append([name, str(r["n"]), "n < 3"] + [""] * (len(TABLE_COLUMNS) - 3))
            fills.append("white")
            continue
        warn = " ⚠" if r["n"] < FEW_PAIRS else ""
        cells.append([
            name, str(r["n"]),
            f"{_ia(r['ia'])} [{_ia(r['ia_lo'])}–{_ia(r['ia_hi'])}]{warn}",
            _ia(r["clim_ia"]), _ia(r["ss"]),
            f"{_fmt(r['rmse'])} [{_fmt(r['rmse_lo'])}–{_fmt(r['rmse_hi'])}]",
            _fmt(r["rmses"]), _fmt(r["rmseu"]), _fmt(r["pse"], 2), _fmt(r["r2"], 2),
            _fmt(r["bias"]), _fmt(r["mae"])])
        fills.append(IA_FILL.get(ia_label(r["ia"]), "white"))
    return cells, fills


def _add_table(fig, ax, rows, several: bool) -> None:
    cells, fills = _table_cells(rows, several)
    ax.axis("off")
    if not cells:
        return
    cells = [[f" {c} " for c in row] for row in cells]
    tab = ax.table(cellText=cells, colLabels=TABLE_COLUMNS, bbox=(0.0, 0.0, 1.0, 1.0), cellLoc="center",
                   colLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(6.5)
    tab.auto_set_column_width(list(range(len(TABLE_COLUMNS))))
    for i, fill in enumerate(fills, start=1):
        tab[i, 2].set_facecolor(fill)
    for j in range(len(TABLE_COLUMNS)):
        tab[0, j].set_facecolor("#eeeeee")


def _layout(plt, plot_h: float, n_rows: int, *, plot_w: float = 5.0, gap: float = 0.55, width: float = 7.2):
    """A figure with the plot (``plot_h`` x ``plot_w`` in, legend to its
    right), ``gap`` inches for its x labels, the indicator table (0.19 in a
    row) and the footnote under it; returns (fig, plot ax, table ax, note ax)."""
    top, table_h, note_h = 0.45, 0.19 * (n_rows + 1), 0.6
    H = top + plot_h + gap + table_h + 0.1 + note_h
    fig = plt.figure(figsize=(width, H))
    y = H - top - plot_h
    ax = fig.add_axes((0.75 / width, y / H, plot_w / width, plot_h / H))
    y -= gap + table_h
    tax = fig.add_axes((0.15 / width, y / H, (width - 0.3) / width, table_h / H))
    y -= 0.1 + note_h
    nax = fig.add_axes((0.15 / width, y / H, (width - 0.3) / width, note_h / H))
    nax.axis("off")
    return fig, ax, tax, nax


def _note(nax, rows) -> None:
    nax.text(0.0, 1.0, _footnote(rows), fontsize=5.8, va="top", ha="left", transform=nax.transAxes)


def _footnote(rows) -> str:
    scale = rows[0]["scale"] if rows else "raw"
    bs = sorted({r["bootstrap"] for r in rows if r["bootstrap"]})
    parts = [("Indicators on log10 values. " if scale == "log10" else "Indicators on raw values. ")
             + "P = predicted, O = observed, LS line P^ = a + bO; RMSE² = RMSEs² + RMSEu², PSE = RMSEs²/RMSE²; "
             "R² is the squared Pearson correlation.",
             "IA clim, SS: observed mean seasonal cycle of the fit period, shown out of sample only; SS = 1 − MSE/MSE_clim (> 0 better). "
             f"[90 %]: bootstrap ({', '.join(bs) or '–'}, {N_BOOT} resamples); ⚠ n < {FEW_PAIRS}.",
             "IA cell colour: the user's own scale (< 0.4 worse than random, > 0.6 interpretable, > 0.7 useful, "
             "> 0.8 good, > 0.9 very good), not a literature value. PSE > 0 even for a perfect model when O is "
             "noisy: compare it between models."]
    import textwrap
    return "\n".join(line for part in parts for line in textwrap.wrap(part, 150))


def _title(target: str, segment: Optional[str], layer: str, study: str) -> str:
    where = f"segment {segment}" if segment else study
    return ", ".join(x for x in (f"{target} ({ob.TARGET_UNITS[target]})", where, layer) if x)


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception as exc:               # pragma: no cover - depends on the environment
        raise RuntimeError("figures need matplotlib (pip install 'aquatox[plots]'): " + str(exc)) from None


def _model_series(src: Source, target: str, segment, layer: str) -> Dict[datetime, float]:
    so = src.outputs.get(segment)
    if so is None:
        return {}
    col = ob.TARGET_COLUMNS[target]
    if getattr(so, "pair_layer", None) is not None:      # a side of a linked pair: its own rows
        return so.series.get(col, {})
    if layer == "hypolimnion":
        return so.hypolimnion.get(col, {})
    return so.series.get(col, {})


def _save(fig, base: Path, formats: Sequence[str]) -> List[Path]:
    out = []
    for fmt in formats:
        p = base.with_suffix("." + fmt)
        fig.savefig(p, dpi=300 if fmt == "png" else None, bbox_inches="tight")
        out.append(p)
    return out


def figures(group_pairs: Sequence[Pairs], sources: Sequence[Source], rows: Sequence[Dict[str, object]],
            periods: Sequence[Period], out_dir: Path, *, observed: str, log: bool = False,
            formats: Sequence[str] = ("png", "svg", "pdf"), study: str = "",
            ) -> List[Path]:
    """The time series and the scatter plot of one target x segment x layer
    (``group_pairs``: one Pairs per predicted source), each with the
    indicator table under the axes."""
    plt = _plt()
    from matplotlib.lines import Line2D
    g0 = group_pairs[0]
    several = len(group_pairs) > 1
    out_dir.mkdir(parents=True, exist_ok=True)
    seg = g0.segment or "study"
    base = f"{g0.target}_{seg}_{g0.layer}".replace(" ", "_").replace("/", "-")
    title = _title(g0.target, g0.segment, g0.layer, study)
    unit = ob.TARGET_UNITS[g0.target]
    written: List[Path] = []
    my_rows = [r for r in rows if r["target"] == g0.target and r["segment"] == (g0.segment or "")
               and r["layer"] == g0.layer and not str(r["period"]).startswith("LOYO")]
    obs_d, obs_v = g0.dates, g0.obs
    t_lo = min([p.start for p in periods] + obs_d)
    t_hi = max([p.end for p in periods] + obs_d)
    plt.rcParams.update({"font.size": 8.5})

    # --- time series ------------------------------------------------------
    fig, ax, tax, nax = _layout(plt, 2.9, len(my_rows))
    for i, (src, gp) in enumerate(zip(sources, group_pairs)):
        s = _model_series(src, g0.target, g0.segment, g0.layer)
        xs = sorted(d for d in s if t_lo <= d <= t_hi)
        ax.plot(xs, [s[d] for d in xs], color=COLOURS[i % len(COLOURS)], lw=1.1, label=src.label)
    if len(periods) > 1:
        for p in periods[1:]:
            ax.axvline(p.start, color="#555555", lw=0.8, ls="--")
            ax.axvspan(p.start, p.end, color="#999999", alpha=0.10, lw=0)
    for p in periods:
        mid = p.start + (p.end - p.start) / 2
        ax.text(mid, 1.01, p.name, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5)
    fit_d, fit_o, _ = g0.within(periods[0])
    clim, _ = climatology(fit_d, fit_o, log=log)
    if clim is not None:
        xs = [t_lo + timedelta(days=k) for k in range((t_hi - t_lo).days + 1)]
        ax.plot(xs, [clim(x) for x in xs], color="#777777", lw=0.9, ls=":", label="observed seasonal cycle (fit period)")
    if is_daily(obs_d):                    # a daily series (a model taken as observed)
        ax.plot(obs_d, obs_v, color="black", lw=0.9, ls="--", label=observed)
    else:
        ax.plot(obs_d, obs_v, "o", ms=3.2, mfc="black", mec="black", label=observed)
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(f"{g0.target} ({unit})")
    ax.set_title(title, fontsize=9.5, pad=14)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax.set_xlim(t_lo, t_hi)
    ax.grid(alpha=0.25, lw=0.5)
    ax.tick_params(axis="x", labelsize=7.5)
    _add_table(fig, tax, my_rows, several)
    _note(nax, my_rows)
    written += _save(fig, out_dir / f"{base}_timeseries", formats)
    plt.close(fig)

    # --- scatter ----------------------------------------------------------
    fig, ax, tax, nax = _layout(plt, 4.0, len(my_rows), plot_w=4.0, gap=0.6)
    allv = [v for gp in group_pairs for v in gp.obs + gp.mod if (v > 0 or not log)]
    lo, hi = (min(allv), max(allv)) if allv else (0.0, 1.0)
    if log:
        lo, hi = lo / 1.3, hi * 1.3
    else:
        pad = 0.05 * (hi - lo or 1.0)
        lo, hi = min(0.0, lo - pad) if lo >= 0 else lo - pad, hi + pad
    ax.plot([lo, hi], [lo, hi], color="black", lw=0.9, label="1:1")
    handles = [Line2D([], [], color="black", lw=0.9, label="1:1")]
    markers = ("o", "s", "^", "D")
    for i, gp in enumerate(group_pairs):
        colour = COLOURS[i % len(COLOURS)]
        for k, per in enumerate(periods):
            d, o, m = gp.within(per)
            if not o:
                continue
            filled = k == 0
            ax.plot(o, m, markers[k % len(markers)], ms=4, mec=colour, mfc=colour if filled else "none",
                    alpha=0.85)
            r = next((r for r in my_rows if r["predicted"] == gp.predicted and r["period"] == per.name), None)
            if r and math.isfinite(r.get("b", float("nan"))):
                xs = [min(o), max(o)]
                if log:
                    ys = [10 ** (r["a"] + r["b"] * math.log10(x)) for x in xs]
                else:
                    ys = [r["a"] + r["b"] * x for x in xs]
                ax.plot(xs, ys, color=colour, lw=1.0, ls="-" if filled else "--")
            handles.append(Line2D([], [], color=colour, marker=markers[k % len(markers)], ls="-" if filled else "--",
                                  mfc=colour if filled else "none", ms=4,
                                  label=f"{gp.predicted}, {per.name} (LS line)" if several
                                  else f"{per.name} (LS line)"))
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"observed ({unit})" if observed == "observed" else f"observed: {observed} ({unit})")
    ax.set_ylabel(f"predicted ({unit})" if several else f"predicted: {g0.predicted} ({unit})")
    ax.set_title(title, fontsize=9.5)
    ax.legend(handles=handles, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    ax.grid(alpha=0.25, lw=0.5)
    _add_table(fig, tax, my_rows, several)
    _note(nax, my_rows)
    written += _save(fig, out_dir / f"{base}_scatter", formats)
    plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# The API
# ---------------------------------------------------------------------------

@dataclass
class Comparison:
    rows: List[Dict[str, object]]
    groups: List[List[Pairs]]
    left_out: List[Tuple[ob.Observation, str]]
    figures: List[Path]
    files: List[Path]


def periods_from(fit: Optional[Tuple[datetime, datetime]] = None, val: Optional[Tuple[datetime, datetime]] = None,
                 spec: Optional[str] = None) -> List[Period]:
    """The fit and validation periods from a calibration spec or given; an
    empty list when neither is (``compare`` then uses "whole period")."""
    if spec:
        from .calibration import spec as _spec
        s = _spec.load(spec)
        p = lambda x: datetime.strptime(str(x), "%Y-%m-%d")
        fit = (p(s["fit"]["start"]), p(s["fit"]["end"]))
        if "validation" in s:
            val = (p(s["validation"]["start"]), p(s["validation"]["end"]))
    out = []
    if fit:
        out.append(Period("fit", *fit))
    if val:
        out.append(Period("validation", *val))
    return out


def compare(predicted: Sequence[Source], observations: Sequence[ob.Observation], *, observed: str = "observed",
            targets: Sequence[str] = ob.TARGETS, periods: Sequence[Period] = (), layers: str = "surface",
            segments: Optional[Sequence[str]] = None, log: bool = False, loyo: bool = False,
            out_dir: Optional[str | Path] = None, formats: Sequence[str] = ("png", "svg", "pdf"),
            draw: bool = True, study: str = "", common: bool = True) -> Comparison:
    """Pair every predicted source with the observations, compute the
    indicator rows per target x segment x layer x period, and (with
    ``out_dir``) write ``indicators.csv``/``.json`` and the figures. Returns
    the rows, the pairs (grouped: one list of Pairs per target x segment x
    layer, one Pairs per source), the observations left out, and the files.
    ``common`` (default): with several predicted sources, each group keeps
    only the observations every source met in that same group, so the
    sources are scored on the same samples (a Windows export has no
    hypolimnion, a port run does; the dropped ones are listed as left out)."""
    targets = [canonical_target(t) for t in targets]
    all_groups: Dict[tuple, Dict[str, Pairs]] = {}
    left_out: List[Tuple[ob.Observation, str]] = []
    for src in predicted:
        gs, left = pair(observations, src, targets, layers=layers, segments=segments)
        left_out += [(o, f"{src.label}: {why}") for o, why in left]
        for g in gs:
            all_groups.setdefault((g.target, g.segment, g.layer), {})[src.label] = g
    if common and len(predicted) > 1:
        for key, gmap in all_groups.items():
            sets = [{id(o) for o in gmap[s.label].matched} if s.label in gmap else set() for s in predicted]
            wanted = set.intersection(*sets)
            for label, g in gmap.items():
                kept = {id(o) for o in g.matched if id(o) in wanted}
                left_out += [(o, f"{label}: not met by every predicted source in {key[2]}")
                             for o in g.matched if id(o) not in kept]
                g.keep_only(wanted)
    if not periods:
        ds = [d for gmap in all_groups.values() for g in gmap.values() for d in g.dates]
        periods = [Period("whole period", min(ds), max(ds))] if ds else []
    rows: List[Dict[str, object]] = []
    grouped: List[List[Pairs]] = []
    for key in sorted(all_groups, key=lambda k: (ob.TARGETS.index(k[0]), str(k[1]), LAYERS.index(k[2]))):
        gmap = all_groups[key]
        gl = [gmap[s.label] if s.label in gmap else Pairs(s.label, *key) for s in predicted]
        grouped.append(gl)
        rows += indicator_rows(gl, observations, periods, observed=observed, log=log)
        if loyo:
            rows += loyo_rows(gl, observations, observed=observed, log=log)
    figs: List[Path] = []
    files: List[Path] = []
    if out_dir is not None:
        out = Path(out_dir)
        files += list(write_rows(rows, out))
        if left_out:
            with open(out / "left_out.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow(["target", "segment", "layer", "depth", "date", "value", "source", "series", "reason"])
                for o, why in left_out:
                    w.writerow([o.target, o.segment or "", o.layer, "" if o.depth is None else o.depth,
                                f"{o.date:%Y-%m-%d}", o.value, o.source, o.series, why])
            files.append(out / "left_out.csv")
        if draw:
            for gl in grouped:
                if not any(g.dates for g in gl):
                    continue
                ref = next(g for g in gl if g.dates)
                gl = [g if g.dates else Pairs(g.predicted, ref.target, ref.segment, ref.layer) for g in gl]
                # the observed points are the first source's; every source meets the same observations
                gl_obs = [ref] + [g for g in gl if g is not ref]
                srcs = [next(s for s in predicted if s.label == g.predicted) for g in gl_obs]
                figs += figures(gl_obs, srcs, rows, periods, out / "figures", observed=observed, log=log,
                                formats=formats, study=study)
    return Comparison(rows, grouped, left_out, figs, files)


def write_docx(comp: Comparison, path: str | Path, *, title: str = "Predicted vs observed") -> Path:
    """A convenience Word report: the indicator table and every PNG figure
    (the figures are the product; needs python-docx)."""
    from docx import Document
    from docx.shared import Cm, Pt
    doc = Document()
    doc.add_heading(title, level=1)
    doc.add_paragraph("Indicators (Willmott 1981, 1982): IA = index of agreement, RMSEs/RMSEu = systematic/"
                      "unsystematic RMSE, PSE = RMSEs²/RMSE², R² = squared Pearson correlation, SS = skill score "
                      "against the fit-period observed seasonal cycle. Bias = mean(P − O).")
    cols = ("predicted", "target", "segment", "layer", "period", "n", "ia", "clim_ia", "ss", "rmse", "pse", "r2",
            "bias")
    t = doc.add_table(rows=1, cols=len(cols))
    t.style = "Light Grid Accent 1"
    for c, name in zip(t.rows[0].cells, cols):
        c.text = name
    for r in comp.rows:
        cells = t.add_row().cells
        for c, name in zip(cells, cols):
            v = r.get(name, "")
            c.text = _fmt(v) if isinstance(v, float) else str(v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(7)
    for f in comp.figures:
        if f.suffix == ".png":
            doc.add_paragraph(f.stem.replace("_", " "))
            doc.add_picture(str(f), width=Cm(16))
    doc.save(str(path))
    return Path(path)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _date(s: str) -> datetime:
    for fmt in ("%Y-%m-%d", "%d.%m.%Y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    raise argparse.ArgumentTypeError(f"not a date: {s!r} (YYYY-MM-DD or DD.MM.YYYY)")


def windows_reference_report(sources: Sequence[Source]) -> List[str]:
    """For every Windows source: which stored run it is (control or
    perturbed, slot, stamp, period); then warnings (``WARNING: ...``): a port
    run of the study as written against a Windows control run whose
    Control_Opt_Rec changes something the study uses (or the reverse), and
    a file with several runs of one period (packet MW1)."""
    from .control_run import comparison_warnings
    lines: List[str] = []
    ports = [s for s in sources if s.kind == "port-run"]
    for w in (s for s in sources if s.kind == "windows"):
        lines.append(f"{w.label}: {w.description or 'stored run ' + str(w.run_kind)}")
        warns = list(w.warnings)
        for p in ports:
            warns += [f"{p.label} vs {w.label}: {x}"
                      for x in comparison_warnings(p.control_run, w.run_kind, w.path)]
        if not ports and w.run_kind is None:
            warns += comparison_warnings(False, None, w.path)
        lines += [f"WARNING: {x}" for x in dict.fromkeys(warns)]
    return lines


def _model_source(path: str, *, mode, segments, label, spinup, cache=None, control_run=False) -> Source:
    p = Path(path)
    if p.suffix.lower() == ".txt":
        return from_study(p, mode=mode, segments=segments, label=label, spinup_years=spinup, cache=cache,
                          control_run=control_run)
    if p.suffix.lower() == ".csv":
        return from_csv(p, label=label, segment=segments[0] if segments and len(segments) == 1 else None)
    return from_linked_csvs(p, segments=segments, label=label)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m aquatox.postprocess",
        description="Predicted vs observed with Willmott's indicators in every figure (packet PP1).")
    src = ap.add_argument_group("predicted sources (one or more, drawn together)")
    src.add_argument("--model", action="append", default=[],
                     help="the port: a study .txt (run here), a run CSV, or a linked run's prefix "
                          "(<prefix>_<segment>.csv)")
    src.add_argument("--model-windows", action="append", default=[],
                     help="Windows AQUATOX results stored in a study export")
    src.add_argument("--windows-run", choices=("control", "perturbed"), default=None,
                     help="which stored Windows run, by the slot Windows stored it in (default: the "
                          "control run if the file stores one, else the perturbed run)")
    src.add_argument("--control-run", action="store_true",
                     help="run the --model study as Windows' control run (its Control_Opt_Rec applied; "
                          "packet MW1)")
    src.add_argument("--label", action="append", default=[],
                     help="a label per predicted source, in the order --model then --model-windows")
    src.add_argument("--mode", choices=("aquatox", "corrected"), help="model mode of a study run")
    src.add_argument("--spinup-years", type=float, default=0.0)
    src.add_argument("--cache", help="cache directory for study runs (a rerun reuses them)")
    obs = ap.add_argument_group("observed (exactly one)")
    obs.add_argument("--obs", help="a study .txt (embedded), a HERTTA table or the library table")
    obs.add_argument("--obs-model", help="a port source taken as observed")
    obs.add_argument("--obs-windows", help="Windows results taken as observed")
    obs.add_argument("--obs-label", help="the observed source's label")
    obs.add_argument("--flags", help="the library's flags table for embedded observations")
    obs.add_argument("--obs-series", help="regular expression: keep only observation series whose name matches")
    obs.add_argument("--library-source", help="library table: the study file name to keep")
    obs.add_argument("--library-segment", help="library table: the file segment to keep")
    ap.add_argument("--targets", nargs="+", default=list(ob.TARGETS))
    ap.add_argument("--segments", nargs="+", help="linked study: the segments to compare")
    ap.add_argument("--layers", choices=("surface", "both"), default="surface",
                    help="surface only (default) or surface and hypolimnion")
    ap.add_argument("--pair", nargs=2, metavar=("EPI", "HYPO"),
                    help="linked study: these two segments are a stratified pair (surface samples to EPI, "
                         "deep ones to HYPO)")
    ap.add_argument("--fit", nargs=2, type=_date, metavar=("START", "END"))
    ap.add_argument("--val", nargs=2, type=_date, metavar=("START", "END"))
    ap.add_argument("--spec", help="calibration spec: its [fit] and [validation] windows")
    ap.add_argument("--log", action="store_true", help="indicators on log10 values")
    ap.add_argument("--loyo", action="store_true", help="also leave-one-year-out rows")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--formats", nargs="+", default=["png", "svg", "pdf"])
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--docx", action="store_true", help="also a combined Word report")
    a = ap.parse_args(argv)

    observed_n = sum(bool(x) for x in (a.obs, a.obs_model, a.obs_windows))
    if observed_n != 1:
        ap.error("give exactly one of --obs, --obs-model, --obs-windows")
    if not a.model and not a.model_windows:
        ap.error("give at least one --model or --model-windows")
    labels = list(a.label)
    span = a.windows_run or "default"
    sources: List[Source] = []
    for path in a.model:
        sources.append(_model_source(path, mode=a.mode, segments=a.segments,
                                     label=labels.pop(0) if labels else None, spinup=a.spinup_years,
                                     cache=a.cache, control_run=a.control_run))
    for path in a.model_windows:
        sources.append(from_windows(path, span=span, segments=a.segments,
                                    label=labels.pop(0) if labels else None))
    if a.pair:
        for s_ in sources:
            mark_pair(s_, *a.pair)
    if len({s.label for s in sources}) != len(sources):
        ap.error("two predicted sources have the same label; give --label for each")
    targets = [canonical_target(t) for t in a.targets]
    if a.obs:
        observations = read_observations(a.obs, segment=a.segments[0] if a.segments and len(a.segments) == 1
                                         and not a.obs.lower().endswith(".txt") else None,
                                         flags=a.flags, library_source=a.library_source,
                                         library_segment=a.library_segment)
        observations = select_series(observations, a.obs_series)
        observations, warnings = check_plausibility(observations)
        for w in warnings:
            print("WARNING:", w, file=sys.stderr)
        observed = a.obs_label or "observed"
        study = Path(a.obs).stem if a.obs.lower().endswith(".txt") else ""
    else:
        osrc = (_model_source(a.obs_model, mode=a.mode, segments=a.segments, label=a.obs_label, spinup=a.spinup_years,
                                cache=a.cache, control_run=a.control_run)
                if a.obs_model else from_windows(a.obs_windows, span=span, segments=a.segments, label=a.obs_label))
        observations = observations_from_source(osrc, targets)
        observed = osrc.label
        study = Path(osrc.path).stem
    every = sources + ([osrc] if not a.obs else [])
    for w in windows_reference_report(every):
        print(w, file=sys.stderr if w.startswith("WARNING") else sys.stdout)
    periods = periods_from(tuple(a.fit) if a.fit else None, tuple(a.val) if a.val else None, a.spec)
    comp = compare(sources, observations, observed=observed, targets=targets, periods=periods,
                   layers=a.layers, segments=a.segments, log=a.log, loyo=a.loyo, out_dir=a.out,
                   formats=a.formats, draw=not a.no_figures, study=study)
    if a.docx:
        comp.files.append(write_docx(comp, Path(a.out) / "postprocess_report.docx"))
    print(f"{len(comp.rows)} indicator rows, {len(comp.figures)} figure files, "
          f"{len(comp.left_out)} observations left out; written to {a.out}")
    for r in comp.rows:
        if str(r["period"]).startswith("LOYO"):
            continue
        print(f"  {r['predicted']:<22} {r['target']:<5} {r['segment'] or '-':<6} {r['layer']:<11} "
              f"{r['period']:<12} n={r['n']:<4} IA={_fmt(r['ia'], 2):<5} clim={_fmt(r['clim_ia'], 2):<5} "
              f"SS={_fmt(r['ss'], 2):<6} RMSE={_fmt(r['rmse'])} PSE={_fmt(r['pse'], 2)} R2={_fmt(r['r2'], 2)} "
              f"bias={_fmt(r['bias'])} {r['note']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
