# aquatox/series_text.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: loading.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Loading time series as text, in the one format Windows AQUATOX writes
(packet TL2.3).

Windows writes a loading slot's series on one line (LoadingsRectoText /
TLoad.TS_WriteLoad, loading.inc:465-490, :303-307)::

    Time Series Loadings: n=70;13/03/1996,  7.50000030000000E-0002; 17/04/1996,  ...;

``'Time Series Loadings: n=', Count, ';'`` with no space, then per point
``DateToStr(Date) + ', '`` and the value in Pascal's default real format
followed by ``'; '``. On the user's machine ``DateToStr`` gives
``dd/mm/yyyy`` (every series Windows saved there reads so). Windows reads
the dates back with ``StrToDateTime`` (TLoad.TS_ReadLoad, loading.inc:310-
328), which follows the machine's locale: a file with dot dates
(``15.1.2017``, written by the port's editing tools before TL2 or by a
Finnish-locale Windows) crashes Windows on the user's machine with an access
violation on load (packet TL2, measured 2.12.2026).

So every series the port writes into a study goes through
``format_series_line``, and ``normalise_series_dates`` rewrites an existing
file's series to the same form. The port's reader (``aquatox.loadings``)
keeps accepting both date forms.

This module has no dependency on the rest of the package, so the writers
(``scenario_writer``, ``linked_edit``) can all import it.
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


class SeriesFormatError(ValueError):
    """A series line that cannot be written or normalised without guessing."""


def format_scenario_float(value: float) -> str:
    """The file's own numeric format: ``  D.DDDDDDDDDDDDDDE+DDDD`` (two
    leading spaces) for a non-negative value, `` -D.DDDDDDDDDDDDDDE+DDDD``
    (one space, then the sign) for a negative one -- a 14-decimal mantissa
    and a signed 4-digit exponent either way. Verified against real values
    across the file (``"PMax":  3.40000000000000E+0000"``,
    ``"Fishing_Frac":  0.00000000000000E+0000"``,
    ``"GMort":  1.00000000000000E-0004"``, and real negative Direct-Precip
    loading values), not assumed from the general Pascal convention alone.
    """
    sign_prefix = " -" if value < 0 else "  "
    mantissa, exp = f"{abs(value):.14E}".split("E")
    exp_sign = "-" if exp.startswith("-") else "+"
    exp_digits = exp.lstrip("+-").zfill(4)
    return f"{sign_prefix}{mantissa}E{exp_sign}{exp_digits}"


def format_series_date(d: datetime) -> str:
    """``dd/mm/yyyy``, as Windows' DateToStr writes a whole day on the
    user's machine. A time of day is refused: Windows would write it with
    DateTimeToStr, whose form is not known here."""
    if (d.hour, d.minute, d.second, d.microsecond) != (0, 0, 0, 0):
        raise SeriesFormatError(f"series point {d} has a time of day; only whole days are written")
    return f"{d.day:02d}/{d.month:02d}/{d.year:04d}"


def _value_text(token: str) -> str:
    """A value as it follows the date's comma: Windows' ', ' plus Pascal's
    default real format, whose leading blank is the sign's place."""
    token = token.strip()
    return (" " + token) if token.startswith("-") else ("  " + token)


def series_body(points: Iterable[Tuple[str, str]]) -> str:
    """``dd/mm/yyyy,  value; `` per (date text, value text) point."""
    return "".join(f"{d},{_value_text(v)}; " for d, v in points)


def format_series_line(head: str, series: Dict[datetime, float]) -> str:
    """One loading slot's series line, without indentation or line end:
    ``head`` is ``Time Series Loadings`` or ``Alt. Time Series Loadings``.
    Points in date order; an empty series is ``<head>: n=0;``."""
    if head not in ("Time Series Loadings", "Alt. Time Series Loadings"):
        raise SeriesFormatError(f"unknown series head {head!r}")
    pts = [(format_series_date(d), format_scenario_float(series[d]).strip()) for d in sorted(series)]
    return f"{head}: n={len(pts)};" + series_body(pts)


# ---------------------------------------------------------------------------
# Reading a line's points, and normalising a whole file
# ---------------------------------------------------------------------------

#: A series line: indentation, head, count, the points (to the line end).
SERIES_LINE = re.compile(r"^(?P<indent>[ \t]*)(?P<head>(?:Alt\. )?Time Series Loadings): n=(?P<n>\d+);(?P<body>[^\r\n]*)(?=\r?\n|\Z)",
                         re.MULTILINE)
_SLASH_DATE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})(\s+\S.*)?$")
_DOT_DATE = re.compile(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})(\s+\S.*)?$")
#: A dot date anywhere in a series line's points: the test for TL2.3.
DOT_DATE_POINT = re.compile(r"(?:^|;)\s*\d{1,2}\.\d{1,2}\.\d{4}[ ,]")


def split_points(body: str) -> List[Tuple[str, str]]:
    """(date text, value text) of each ``date, value;`` point of a line's
    body, stripped."""
    out = []
    for entry in body.split(";"):
        if not entry.strip():
            continue
        if "," not in entry:
            raise SeriesFormatError(f"series point without a comma: {entry.strip()[:40]!r}")
        d, v = entry.split(",", 1)
        out.append((d.strip(), v.strip()))
    return out


def windows_date_text(date_text: str) -> str:
    """A point's date as ``dd/mm/yyyy``: from ``d.m.yyyy`` or ``d/m/yyyy``.
    A time after the date is refused (its Windows form is not known here),
    as is anything else."""
    for rx in (_SLASH_DATE, _DOT_DATE):
        m = rx.match(date_text)
        if m:
            if m.group(4):
                raise SeriesFormatError(f"series date with a time of day: {date_text!r}")
            d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
            datetime(int(y), mo, d)          # a real day, or ValueError
            return f"{d:02d}/{mo:02d}/{y}"
    raise SeriesFormatError(f"unrecognised series date {date_text!r}")


def normalise_line(match: "re.Match") -> str:
    head, n, body = match.group("head"), int(match.group("n")), match.group("body")
    pts = split_points(body)
    if len(pts) != n:
        raise SeriesFormatError(f"{head}: n={n} but {len(pts)} points")
    for _, v in pts:
        float(v)                                     # a number, or ValueError
    pts = [(windows_date_text(d), v) for d, v in pts]
    return f"{match.group('indent')}{head}: n={n};" + series_body(pts)


def normalise_series_dates(text: str) -> Tuple[str, int]:
    """``text`` with every loading series line in Windows' form (dates
    ``dd/mm/yyyy``, no space after ``n=N;``, ``,  value; `` per point);
    values are kept as written. Returns (text, lines changed). Works on a
    single-segment or a linked study, with ``\\n`` or ``\\r\\n`` line ends.
    Link series (Pascal day numbers) are not series lines and are not
    touched."""
    changed = 0

    def sub(m):
        nonlocal changed
        new = normalise_line(m)
        if new != m.group(0):
            changed += 1
        return new

    return SERIES_LINE.sub(sub, text), changed


def dot_dates_to_windows(text: str) -> Tuple[str, int]:
    """``text`` with every series line that holds a ``d.m.yyyy`` date
    rewritten in Windows' form (``normalise_line``: zero-padded
    ``dd/mm/yyyy``, values kept as written); every other byte, the other
    series lines included, is left as it is. Returns (text, lines changed).

    Packet P2 addendum 3: the study writers (``scenario_writer``,
    ``main.scaled_study``, the calibration write-back) copied a source's
    unedited series lines verbatim, so a study saved by a Finnish-locale
    Windows (dates ``30.12.1970``) gave a written study that Windows on a
    ``dd/mm/yyyy`` machine refuses (``' 30.12.1970' is not a valid date and
    time``). Each writer passes its whole output through this."""
    changed = 0

    def sub(m):
        nonlocal changed
        if not DOT_DATE_POINT.search(";" + m.group("body")):
            return m.group(0)
        changed += 1
        return normalise_line(m)

    return SERIES_LINE.sub(sub, text), changed


def dot_date_lines(text: str) -> List[str]:
    """The series lines of ``text`` that still hold a dot date (first 80
    characters each)."""
    return [m.group(0).strip()[:80] for m in SERIES_LINE.finditer(text) if DOT_DATE_POINT.search(";" + m.group("body"))]


def non_windows_lines(text: str) -> List[str]:
    """The series lines of ``text`` that ``normalise_series_dates`` would
    change (first 80 characters each)."""
    return [m.group(0).strip()[:80] for m in SERIES_LINE.finditer(text) if normalise_line(m) != m.group(0)]


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m aquatox.series_text",
        description="Rewrite every loading time series of a study file (single-segment or linked) "
                    "to the dd/mm/yyyy form Windows AQUATOX writes and reads on the user's machine "
                    "(packet TL2.3). Values are kept as written; nothing else changes.")
    p.add_argument("study", help="study .txt")
    p.add_argument("-o", "--output", help="write here (default: <study>_winfmt.txt); never in place")
    p.add_argument("--check", action="store_true",
                   help="only report the lines not in Windows' form; exit 1 if there are any")
    a = p.parse_args(argv)
    src = Path(a.study)
    raw = src.read_bytes().decode("latin-1")
    if a.check:
        bad = non_windows_lines(raw)
        print(f"{src.name}: {len(bad)} series line(s) not in Windows' form")
        for b in bad[:20]:
            print("  " + b)
        return 1 if bad else 0
    out = Path(a.output) if a.output else src.with_name(src.stem + "_winfmt.txt")
    if out.resolve() == src.resolve():
        print("refused: the output must be a new file", file=sys.stderr)
        return 2
    try:
        new, n = normalise_series_dates(raw)
    except (SeriesFormatError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    out.write_bytes(new.encode("latin-1"))
    print(f"{src.name} -> {out}: {n} series line(s) rewritten")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
