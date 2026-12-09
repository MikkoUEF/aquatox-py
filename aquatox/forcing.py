# aquatox/forcing.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Packet R1.2: long forcing -- runs longer than the study's own years.

A *forcing year* is one year of the study from its start day-of-year
(lake B 7: 15 October to 14 October), ``source_years``. A run of N years
is built from N of them (``sequence``):

``as_is``
    nothing is rebuilt; past the study's end every series repeats yearly as
    Windows' ``TLoadings.GetLoad`` reads it.
``repeat_last_year``
    each target year that the study covers takes itself, every later one
    the study's last year -- the method used so far, kept for comparison.
``resample_years``
    whole years drawn with replacement, ``random.Random`` seeded with
    (seed, replicate). Scenario and reference runs of one replicate get the
    same sequence (paired runs).

``apply`` then rewrites every time-dependent input of the simulation so that
each day of the run reads what the model would read on the matching day of
its source year: temperature, wind, light, pH, TSS, evaporation, inflow,
discharge, Known-values volume, stratification dates, every loading slot
(state variables, the detrital input, the thermocline record) and, for a
linked study, the links' flows. The new series are daily: the model
truncates time to the day before reading (``Environment._get_series_value``),
so a daily series sampled with the model's own reader reproduces the source
day exactly, interpolation and yearly wrap included. A constant (one-point)
series stays as it is.

The date mapping keeps the calendar: a target day reads the same month and
day in its source year (``add_years``). 29 February of a leap target year
reads 28 February of a non-leap source (duplicated); a source's 29 February
is not read by a non-leap target (dropped).

``years_file`` adds years from outside the study (TOML)::

    [[year]]
    label = "fmi-2031"
    start = 2031-10-15            # the year runs 365 or 366 days from here
    base  = 2020-10-15            # a study year filling what this one omits
                                  # (default: the study's first year)
    [year.series]                 # one value per day, in the study's units
    temperature = [ ... ]         # epilimnion, deg C       (required)
    inflow      = [ ... ]         # m3/d                    (required)
    "Total Soluble P:inflow" = [ ... ]   # a loading slot, "<state>:<slot>"
                                          # or "detrital input:<slot>" (>= 1)
    # optional: temperature_hypo, wind, light, ph, tss, evaporation,
    #           discharge, volume

Observation dates do not survive resampling: a resampled run is compared
with its paired reference, not with observations.
"""
from __future__ import annotations

import calendar
import random
try:
    import tomllib
except ModuleNotFoundError:     # Python 3.10
    import tomli as tomllib
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

METHODS = ("as_is", "repeat_last_year", "resample_years")

#: years_file series name -> Environment attribute
ENV_SERIES = {
    "temperature": "temp_epi_series", "temperature_hypo": "temp_hypo_series",
    "wind": "wind_series", "light": "light_series", "ph": "ph_series", "tss": "tss_series",
    "evaporation": "evap_series", "inflow": "inflow_series", "discharge": "outflow_series",
    "volume": "known_volume_series",
}
REQUIRED = ("temperature", "inflow")


class ForcingError(ValueError):
    """Long forcing that cannot be built as asked."""


def add_years(t: datetime, n: int) -> datetime:
    try:
        return t.replace(year=t.year + n)
    except ValueError:              # 29 February -> 28 February
        return t.replace(year=t.year + n, day=28)


def _days_in(start: datetime) -> int:
    return (add_years(start, 1) - start).days


@dataclass
class ExternalYear:
    label: str
    start: datetime
    base: Optional[datetime]
    series: Dict[str, List[float]]


@dataclass
class Year:
    """One source year: the study's own (``external`` None) or one from a
    years file."""
    label: str
    start: datetime
    external: Optional[ExternalYear] = None


def source_years(first_day: datetime, last_day: datetime) -> List[Year]:
    """The study's whole forcing years from its first day. A year whose last
    day is one day past ``last_day`` still counts (the optional Finnish study's study ends on
    30 December; the series read there are the study's own)."""
    out, k = [], 0
    while True:
        s = add_years(first_day, k)
        last = add_years(first_day, k + 1) - timedelta(days=1)
        if last > last_day + timedelta(days=1):
            break
        out.append(Year(s.strftime("%Y-%m-%d"), s))
        k += 1
    if not out:
        raise ForcingError(f"the study ({first_day:%Y-%m-%d} - {last_day:%Y-%m-%d}) holds no whole forcing year")
    return out


def read_years_file(path, first_day: datetime) -> List[Year]:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    bad = [k for k in data if k != "year"]
    if bad:
        raise ForcingError(f"{Path(path).name}: unknown key {bad[0]!r}; write each year as [[year]]")
    years = []
    for i, y in enumerate(data.get("year", [])):
        where = f"{Path(path).name} year {i + 1}"
        unknown = [k for k in y if k not in ("label", "start", "base", "series")]
        if unknown:
            raise ForcingError(f"{where}: unknown key {unknown[0]!r}")
        if "start" not in y or "series" not in y:
            raise ForcingError(f"{where}: needs start and [year.series]")
        start = _dt(y["start"], f"{where} start")
        if (start.month, start.day) != (first_day.month, first_day.day):
            raise ForcingError(f"{where}: start {start:%Y-%m-%d} is not on the study's start day "
                               f"({first_day:%m-%d}), where forcing years begin")
        base = _dt(y["base"], f"{where} base") if "base" in y else None
        n = _days_in(start)
        series = {}
        for name, values in y["series"].items():
            if name not in ENV_SERIES and ":" not in name:
                raise ForcingError(f"{where}: unknown series {name!r} (one of {', '.join(ENV_SERIES)}, "
                                   "or a loading '<state>:<slot>')")
            if not isinstance(values, list) or len(values) != n:
                raise ForcingError(f"{where}: {name} has {len(values) if isinstance(values, list) else 0} "
                                   f"values, the year has {n} days")
            series[name] = [float(v) for v in values]
        missing = [r for r in REQUIRED if r not in series]
        if missing or not any(":" in k for k in series):
            raise ForcingError(f"{where}: needs at least {', '.join(REQUIRED)} and one loading series")
        label = str(y.get("label") or f"file:{start:%Y-%m-%d}")
        years.append(Year(label, start, ExternalYear(label, start, base, series)))
    if not years:
        raise ForcingError(f"{Path(path).name}: no [[year]]")
    return years


def _dt(v, where) -> datetime:
    if isinstance(v, datetime):
        return v.replace(tzinfo=None)
    if hasattr(v, "year") and hasattr(v, "month"):
        return datetime(v.year, v.month, v.day)
    raise ForcingError(f"{where}: {v!r} is not a date")


def sequence(method: str, years: Sequence[Year], study_years: Sequence[Year], start: datetime,
             n_years: int, seed: int = 0, replicate: int = 0) -> List[Year]:
    """The source year of each of the run's ``n_years`` target years."""
    if method == "repeat_last_year":
        by_start = {y.start: y for y in study_years}
        out = []
        for i in range(n_years):
            s = add_years(start, i)
            if s in by_start:
                out.append(by_start[s])
            elif s > study_years[-1].start:
                out.append(study_years[-1])
            else:
                raise ForcingError(f"repeat_last_year: target year {s:%Y-%m-%d} is before the study")
        return out
    if method == "resample_years":
        rng = random.Random(f"{seed}/{replicate}")
        return [rng.choice(list(years)) for _ in range(n_years)]
    raise ForcingError(f"no sequence for method {method!r}")


# ---------------------------------------------------------------------------
# Rewriting the simulation's inputs
# ---------------------------------------------------------------------------

class _Map:
    """target day -> (source year, source day)"""

    def __init__(self, start: datetime, seq: Sequence[Year]):
        self.start, self.seq = start, list(seq)
        self.bounds = [add_years(start, i) for i in range(len(seq) + 1)]
        self.end = self.bounds[-1] - timedelta(days=1)

    def days(self):
        for i, y in enumerate(self.seq):
            t = self.bounds[i]
            while t < self.bounds[i + 1]:
                yield t, y, add_years(t, y.start.year - self.bounds[i].year)
                t += timedelta(days=1)


def _env_reader(env):
    return env._get_series_value


def _rebuilt(series: Dict[datetime, float], m: _Map, read, external_value=None) -> Dict[datetime, float]:
    out = {}
    for t, y, src in m.days():
        v = external_value(y, t, src) if external_value is not None else None
        out[t] = v if v is not None else read(series, src)
    return out


def _external(name: str, base_map):
    """Value of an external year's ``name`` series on its day ``src`` (None
    if the year does not give it); ``base_map(y)`` is the study year
    standing in for what it omits."""
    def value(y: Year, t, src):
        ext = y.external
        if ext is None or name not in ext.series:
            return None
        k = min((src - ext.start).days, len(ext.series[name]) - 1)
        return ext.series[name][k]
    return value


def _base_source(y: Year, study_years: Sequence[Year], src: datetime) -> datetime:
    """For an external year: the matching day in its base study year."""
    base = y.external.base or study_years[0].start
    return add_years(src, base.year - y.start.year)


def _slots(sim):
    from .loadings import DetritalInput, LoadingRecord
    env = sim.env
    out: List[Tuple[str, object]] = []
    for sv in sim.state_vars:
        rec = getattr(sv, "loadings", None)
        if isinstance(rec, LoadingRecord):
            out += [(f"{sv.name}:{s.slot}", s) for s in rec.slots()]
    for k, v in vars(env).items():
        if isinstance(v, LoadingRecord):
            out += [(f"{k}:{s.slot}", s) for s in v.slots()]
        elif isinstance(v, DetritalInput):
            for part, rec in (("detrital input", v.load), ("detrital input %part", v.percent_part),
                              ("detrital input %refr", v.percent_refr)):
                out += [(f"{part}:{s.slot}", s) for s in rec.slots()]
    return out


def apply(sim, start: datetime, seq: Sequence[Year], study_years: Sequence[Year], links=()) -> Dict[str, int]:
    """Rewrite every time-dependent input of ``sim`` (and ``links``) for a
    run from ``start`` through the years ``seq``. Returns the number of
    series rebuilt, by kind (for the provenance)."""
    env = sim.env
    read = _env_reader(env)
    m = _Map(start, seq)

    def build(series, name):
        def external_value(y, t, src):
            if y.external is None:
                return None
            ext = _external(name, None)(y, t, src)
            if ext is not None:
                return ext
            return read(series, _base_source(y, study_years, src))
        return _rebuilt(series, m, read, external_value)

    counts = {"env": 0, "slots": 0, "links": 0}
    named = {v: k for k, v in ENV_SERIES.items()}
    for attr, value in list(vars(env).items()):
        if not (isinstance(value, dict) and len(value) > 1 and isinstance(next(iter(value)), datetime)):
            continue
        if attr == "strat_dates":
            new = {}
            for t, y, src in m.days():
                if y.external is not None:
                    src = _base_source(y, study_years, src)
                v = env._strat_date_value(src)
                if v is not None:
                    new[t] = v
            if len(new) == 1:
                raise ForcingError("stratification dates: one date left after resampling, which the "
                                   "model would read as a constant")
            env.strat_dates = new
        else:
            setattr(env, attr, build(value, named.get(attr, attr)))
        counts["env"] += 1
    for name, slot in _slots(sim):
        if slot.has_series:
            slot._series = build(slot.series, name)
            slot.declared_count = len(slot._series)
            counts["slots"] += 1
    for link in links:
        for attr in ("water_flow", "diffusion", "xsection"):
            series = getattr(link, attr, None)
            if isinstance(series, dict) and len(series) > 1:
                setattr(link, attr, _rebuilt(series, m, read))
                counts["links"] += 1
    sim.env.setup.first_day = start
    sim.env.setup.last_day = m.end
    return counts


def check_external(years: Sequence[Year], sim) -> None:
    """Every series an external year gives must have somewhere to go."""
    slots = dict(_slots(sim))
    for y in years:
        if y.external is None:
            continue
        for name in y.external.series:
            if name in ENV_SERIES:
                continue
            slot = slots.get(name)
            if slot is None:
                close = [k for k in slots if k.split(":")[0] == name.split(":")[0]]
                raise ForcingError(f"years file {y.label}: no loading slot {name!r}"
                                   + (f" (this state has {', '.join(close)})" if close else ""))
            if not slot.has_series:
                raise ForcingError(f"years file {y.label}: {name} is a constant in the study; "
                                   "only a slot with a series can take a year's series")
