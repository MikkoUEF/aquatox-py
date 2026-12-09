# aquatox/ice.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: plant.inc, reminerl.inc, State.inc, toxprocs.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Ice cover: one ice signal for every ice gate (packet W1, CLAUDE.md 5.117).

AQUATOX 3.2 has no ice state. Ice is assumed whenever the segment's water
temperature is below ``Ice_Cover_Temp`` (``State.inc:405-416``: 3.0 deg C in
standing fresh water, 0.0 deg C in streams), and that test switches six
processes (the "gates"):

=====================================  ==========================  ==============================
process                                3.2 source                  port
=====================================  ==========================  ==============================
light x 0.15 (epilimnion)              ``State.inc:7721-7724``     ``core.Simulation.run``
wind set to 0                          ``State.inc:7771``          ``core.Simulation.run``
reaeration KReaer = 0                  ``reminerl.inc:1448``       ``oxygen.site_k_reaer``
detritus sedimentation doubled         ``reminerl.inc:1763``       ``detrital_formation``
phytoplankton in the top 2 m (``<=``)  ``plant.inc:961``           ``algae.depth_bottom``
volatilisation off (``Temp >``)        ``toxprocs.inc:204``        ``toxicant`` (W1: dates/series)
=====================================  ==========================  ==============================

Sources (``IceSettings.source``):

* ``"temperature"`` -- the Windows rule, the default and the only source in
  Aquatox mode. Light, wind, reaeration and sedimentation use ``<``, the
  algal layer ``<=``, as in 3.2.
* ``"dates"`` -- ice between ice-on (inclusive) and ice-off (exclusive) per
  winter, from a ``ice_on;ice_off`` CSV (dd.mm.yyyy). An ice year (1 July to
  30 June) without a row falls back to the temperature rule.
* ``"series"`` -- a daily table ``date;ice[;ice_thickness_m;snow_thickness_m;
  light_transmission]``. ``ice`` is 0/1 or a fraction; a fraction counts as
  ice when ``>= ice_fraction_threshold`` (0.5). ``light_transmission``, when
  given, replaces ``ice_light_transmission`` that day. A missing day falls
  back to the temperature rule.

With dates or series every gate uses that signal, never the temperature test
(except on uncovered days, where all gates fall back together).

Corrected-mode options (opt-in; Windows values are the defaults and are fixed
in Aquatox mode): ``ice_light_transmission`` (0.15) and
``under_ice_algal_depth_m`` (2.0; ``None`` = no confinement).
"""
from __future__ import annotations

import csv
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TEMPERATURE, DATES, SERIES = "temperature", "dates", "series"
SOURCES = (TEMPERATURE, DATES, SERIES)

#: Windows' values (``State.inc:7724``, ``plant.inc:962``).
WINDOWS_LIGHT_TRANSMISSION = 0.15
WINDOWS_ALGAL_DEPTH_M = 2.0
DEFAULT_FRACTION_THRESHOLD = 0.5


class IceInputError(ValueError):
    """An ice-dates or ice-series file that cannot be read as specified."""


class IceCoverageWarning(UserWarning):
    """Part of the run is not covered by the ice dates or series; those days
    use the temperature rule."""


def _parse_date(text: str, where: str) -> date:
    text = text.strip()
    for fmt in ("%d.%m.%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise IceInputError(f"{where}: {text!r} is not a date (dd.mm.yyyy)")


def _parse_float(text: str, where: str) -> Optional[float]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return float(text.replace(",", "."))
    except ValueError:
        raise IceInputError(f"{where}: {text!r} is not a number") from None


def _rows(path: Path):
    """Non-empty, non-comment rows of a ``;`` CSV, with their line numbers.
    The first row is a header when its first cell is not a date."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for n, row in enumerate(csv.reader(fh, delimiter=";"), start=1):
            if not row or not "".join(row).strip() or row[0].lstrip().startswith("#"):
                continue
            yield n, [c.strip() for c in row]


def _is_header(cells: List[str]) -> bool:
    try:
        _parse_date(cells[0], "")
        return False
    except IceInputError:
        return True


def ice_year(d: date) -> int:
    """The ice year (1 July .. 30 June) a day belongs to, named by the year
    it starts in: 15.03.2015 -> 2014 (winter 2014/15)."""
    return d.year if d.month >= 7 else d.year - 1


def read_ice_dates(path: str | Path) -> List[Tuple[date, date]]:
    """``ice_on;ice_off`` rows (dd.mm.yyyy), one per winter, sorted.

    Raises ``IceInputError`` on an unreadable date, ice-off not after ice-on,
    two rows for one ice year, or overlapping winters."""
    path = Path(path)
    out: List[Tuple[date, date]] = []
    first = True
    for n, cells in _rows(path):
        if first:
            first = False
            if _is_header(cells):           # only the first row may be a header
                continue
        if len(cells) < 2:
            raise IceInputError(f"{path}:{n}: expected ice_on;ice_off")
        on = _parse_date(cells[0], f"{path}:{n}")
        off = _parse_date(cells[1], f"{path}:{n}")
        if off <= on:
            raise IceInputError(f"{path}:{n}: ice-off {off} is not after ice-on {on}")
        out.append((on, off))
    if not out:
        raise IceInputError(f"{path}: no ice_on;ice_off rows")
    out.sort()
    years = [ice_year(on) for on, _ in out]
    dup = sorted({y for y in years if years.count(y) > 1})
    if dup:
        raise IceInputError(f"{path}: more than one winter in ice year(s) {dup} (ice year = 1 July .. 30 June)")
    for (_, off1), (on2, _) in zip(out, out[1:]):
        if on2 < off1:
            raise IceInputError(f"{path}: winters overlap ({on2} before {off1})")
    return out


@dataclass
class IceDay:
    """One row of a daily ice series."""
    ice: float
    ice_thickness_m: Optional[float] = None
    snow_thickness_m: Optional[float] = None
    light_transmission: Optional[float] = None


SERIES_COLUMNS = ("date", "ice", "ice_thickness_m", "snow_thickness_m", "light_transmission")


def read_ice_series(path: str | Path) -> Dict[date, IceDay]:
    """A daily ice table: ``date;ice`` and optionally ``ice_thickness_m``,
    ``snow_thickness_m``, ``light_transmission`` (named in a header row;
    without a header the columns are in that order). ``ice`` and
    ``light_transmission`` must lie in 0..1."""
    path = Path(path)
    cols: Optional[List[str]] = None
    out: Dict[date, IceDay] = {}
    for n, cells in _rows(path):
        if cols is None:
            if _is_header(cells):
                cols = [c.lower() for c in cells]
                unknown = [c for c in cols if c not in SERIES_COLUMNS]
                if unknown or cols[:2] != ["date", "ice"]:
                    raise IceInputError(
                        f"{path}:{n}: header must start date;ice and use only {SERIES_COLUMNS}, got {cells}")
                continue
            cols = list(SERIES_COLUMNS[:len(cells)])
        where = f"{path}:{n}"
        values = dict(zip(cols, cells))
        d = _parse_date(values["date"], where)
        ice = _parse_float(values.get("ice", ""), where)
        if ice is None or not 0.0 <= ice <= 1.0:
            raise IceInputError(f"{where}: ice must be 0..1, got {values.get('ice')!r}")
        lt = _parse_float(values.get("light_transmission", ""), where)
        if lt is not None and not 0.0 <= lt <= 1.0:
            raise IceInputError(f"{where}: light_transmission must be 0..1, got {lt}")
        if d in out:
            raise IceInputError(f"{where}: {d} given twice")
        out[d] = IceDay(ice, _parse_float(values.get("ice_thickness_m", ""), where),
                        _parse_float(values.get("snow_thickness_m", ""), where), lt)
    if not out:
        raise IceInputError(f"{path}: no rows")
    return out


def series_from_dates(dates: List[Tuple[date, date]], start: date, end: date) -> Dict[date, IceDay]:
    """A daily series equivalent to ``dates`` on the covered ice years
    within ``start .. end`` (the W1.5 run G check)."""
    covered = {ice_year(on) for on, _ in dates}
    out: Dict[date, IceDay] = {}
    d = start
    while d <= end:
        if ice_year(d) in covered:
            out[d] = IceDay(1.0 if any(on <= d < off for on, off in dates) else 0.0)
        d += timedelta(days=1)
    return out


def write_ice_series(series: Dict[date, IceDay], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write("date;ice\n")
        for d in sorted(series):
            fh.write(f"{d:%d.%m.%Y};{series[d].ice:g}\n")


def _ranges(days: List[date]) -> List[Tuple[date, date]]:
    out: List[Tuple[date, date]] = []
    for d in sorted(days):
        if out and d == out[-1][1] + timedelta(days=1):
            out[-1] = (out[-1][0], d)
        else:
            out.append((d, d))
    return out


@dataclass
class IceSettings:
    """The run's ice source and the Corrected-mode under-ice options."""
    source: str = TEMPERATURE
    light_transmission: float = WINDOWS_LIGHT_TRANSMISSION
    #: Phytoplankton DepthBottom under ice, m; None = no confinement.
    algal_depth_m: Optional[float] = WINDOWS_ALGAL_DEPTH_M
    fraction_threshold: float = DEFAULT_FRACTION_THRESHOLD
    dates: List[Tuple[date, date]] = field(default_factory=list)
    series: Dict[date, IceDay] = field(default_factory=dict)
    path: Optional[str] = None

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError(f"ice source must be one of {SOURCES}, not {self.source!r}")
        if not 0.0 <= self.light_transmission <= 1.0:
            raise ValueError(f"ice_light_transmission must be 0..1, not {self.light_transmission}")
        if self.algal_depth_m is not None and self.algal_depth_m <= 0:
            raise ValueError(f"under_ice_algal_depth_m must be > 0 or none, not {self.algal_depth_m}")
        if not 0.0 < self.fraction_threshold <= 1.0:
            raise ValueError(f"ice_fraction_threshold must be in (0, 1], not {self.fraction_threshold}")
        self._covered_years = {ice_year(on) for on, _ in self.dates}

    @property
    def is_windows(self) -> bool:
        """Everything as Windows has it (Aquatox mode allows only this)."""
        return (self.source == TEMPERATURE and self.light_transmission == WINDOWS_LIGHT_TRANSMISSION
                and self.algal_depth_m == WINDOWS_ALGAL_DEPTH_M)

    def describe(self) -> str:
        depth = "none" if self.algal_depth_m is None else f"{self.algal_depth_m:g} m"
        src = self.source + (f" ({self.path})" if self.path else "")
        return f"ice: {src}; light under ice {self.light_transmission:g}; algal layer {depth}"

    def day(self, d: date) -> Tuple[Optional[bool], Optional[float]]:
        """(ice?, light transmission override) for day ``d``; ``(None, None)``
        when the source does not cover the day (temperature rule)."""
        if self.source == DATES:
            if ice_year(d) not in self._covered_years:
                return None, None
            return any(on <= d < off for on, off in self.dates), None
        if self.source == SERIES:
            row = self.series.get(d)
            if row is None:
                return None, None
            return row.ice >= self.fraction_threshold, row.light_transmission
        return None, None

    def uncovered(self, start: date, end: date) -> List[str]:
        """The parts of ``start .. end`` this source does not cover, as text
        (ice years for dates, date ranges for a series)."""
        if self.source == DATES:
            years = sorted({ice_year(start + timedelta(days=k)) for k in range((end - start).days + 1)})
            return [f"{y}/{(y + 1) % 100:02d}" for y in years if y not in self._covered_years]
        if self.source == SERIES:
            missing = [start + timedelta(days=k) for k in range((end - start).days + 1)
                       if start + timedelta(days=k) not in self.series]
            return [f"{a:%d.%m.%Y}" if a == b else f"{a:%d.%m.%Y}-{b:%d.%m.%Y}" for a, b in _ranges(missing)]
        return []

    def warn_uncovered(self, start: date, end: date) -> List[str]:
        gaps = self.uncovered(start, end)
        if gaps:
            what = "ice years" if self.source == DATES else "days"
            warnings.warn(f"ice {self.source}: {what} not covered, temperature rule used: {', '.join(gaps)}",
                          IceCoverageWarning, stacklevel=2)
        return gaps


def parse_depth(value) -> Optional[float]:
    """``under_ice_algal_depth_m`` from CLI/TOML: a number, or "none"."""
    if value is None:
        return WINDOWS_ALGAL_DEPTH_M
    if isinstance(value, str):
        if value.strip().lower() in ("none", "off", "no"):
            return None
        return float(value.replace(",", "."))
    return float(value)


def build(ice_dates: Optional[str] = None, ice_series: Optional[str] = None,
          light_transmission: Optional[float] = None, algal_depth=None,
          fraction_threshold: Optional[float] = None, base: Optional[Path] = None) -> IceSettings:
    """IceSettings from CLI/TOML-style options. Relative paths resolve
    against ``base``. Dates and series together are refused."""
    if ice_dates and ice_series:
        raise ValueError("give ice_dates or ice_series, not both (one ice signal per run)")

    def _p(p):
        p = Path(p)
        return p if p.is_absolute() or base is None else Path(base) / p

    kw = dict(
        light_transmission=WINDOWS_LIGHT_TRANSMISSION if light_transmission is None else float(light_transmission),
        algal_depth_m=parse_depth(algal_depth),
        fraction_threshold=DEFAULT_FRACTION_THRESHOLD if fraction_threshold is None else float(fraction_threshold),
    )
    if ice_dates:
        return IceSettings(source=DATES, dates=read_ice_dates(_p(ice_dates)), path=str(_p(ice_dates)), **kw)
    if ice_series:
        return IceSettings(source=SERIES, series=read_ice_series(_p(ice_series)), path=str(_p(ice_series)), **kw)
    return IceSettings(**kw)


# -- the gates --------------------------------------------------------------

def threshold(env) -> float:
    """Ice_Cover_Temp: 0 deg C flowing, 3 deg C standing (State.inc:405-416;
    the estuarine formula is chapter 10, out of scope)."""
    return 0.0 if (env.pct_riffle + env.pct_pool) > 0.0 else 3.0


def is_ice(env, temperature: Optional[float], inclusive: bool = False) -> bool:
    """The one ice signal. With a dates/series source covering today
    (``env.ice_today`` not None) that answer; otherwise Windows'
    temperature test, ``<`` (or ``<=`` with ``inclusive``, the algal-layer
    gate). No temperature and no covered day: no ice."""
    today = getattr(env, "ice_today", None)
    if today is not None:
        return today
    if temperature is None:
        return False
    thr = threshold(env)
    return temperature <= thr if inclusive else temperature < thr


def state_on(env, t, temperature: Optional[float], inclusive: bool = False) -> Tuple[bool, float]:
    """(ice?, light transmission) on day ``t`` without relying on the run's
    current day -- for code that re-derives a past day's drivers (the CSV
    export, regression). Same rule as ``is_ice``."""
    s = getattr(env, "ice", None)
    today, lt = (None, None) if s is None else s.day(t.date() if isinstance(t, datetime) else t)
    if today is None:
        if temperature is None:
            today = False
        else:
            thr = threshold(env)
            today = temperature <= thr if inclusive else temperature < thr
    if not today:
        return False, 1.0
    return True, lt if lt is not None else settings_of(env).light_transmission


def settings_of(env) -> IceSettings:
    s = getattr(env, "ice", None)
    return s if s is not None else _WINDOWS


_WINDOWS = IceSettings()


def light_transmission(env) -> float:
    """The light fraction under ice today: the series' value when given,
    else ``ice_light_transmission`` (0.15 in Aquatox mode)."""
    lt = getattr(env, "ice_light_today", None)
    return lt if lt is not None else settings_of(env).light_transmission


def algal_depth(env) -> Optional[float]:
    return settings_of(env).algal_depth_m


def update_day(sim, t) -> None:
    """Set today's ice state on every segment of ``sim`` (called once per
    reporting step by ``Simulation.run``, before the drivers)."""
    s = getattr(sim.env, "ice", None)
    today, lt = (None, None) if s is None else s.day(t.date() if isinstance(t, datetime) else t)
    for env in (sim.env, getattr(sim, "hypo_env", None)):
        if env is not None:
            env.ice_today = today
            env.ice_light_today = lt


def set_ice(sim, settings: Optional[IceSettings]) -> None:
    """Attach ``settings`` to ``sim`` (both segments). Anything other than
    Windows' rule needs Corrected mode: ``ValueError`` in Aquatox mode."""
    from . import modes as _modes

    if settings is not None and not settings.is_windows and not _modes.is_corrected(sim.env):
        raise ValueError(
            "ice dates/series, ice_light_transmission and under_ice_algal_depth_m are Corrected mode only "
            "(--mode corrected); Aquatox mode keeps Windows' temperature rule")
    for env in (sim.env, getattr(sim, "hypo_env", None)):
        if env is not None:
            env.ice = settings
            env.ice_today = None
            env.ice_light_today = None
