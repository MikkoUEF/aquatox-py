"""Packet TL2.3: every loading series the port writes is in Windows' form
(``dd/mm/yyyy``), an existing file's series can be normalised to it, and the
reader keeps accepting both date forms."""
import re
from datetime import datetime
from pathlib import Path

import pytest

from aquatox import scenario_writer as sw
from aquatox import series_text as st
from aquatox.loadings import _parse_series_blob

ROOT = Path(__file__).resolve().parent.parent

#: A series line as Windows wrote it (packet TL2, the user's machine).
WINDOWS_LINE = ("Time Series Loadings: n=2;13/03/1996,  7.50000030000000E-0002; "
                "17/04/1996, -1.50000000000000E+0000; ")
#: The same points as a Windows installation with the Finnish locale wrote them.
FINNISH_LINE = ("Time Series Loadings: n=2; 13.3.1996, 7.50000030000000E-0002; "
                "17.4.1996, -1.50000000000000E+0000; ")
#: ... and as the port's linked_edit wrote them before TL2.
OLD_PORT_LINE = ("Time Series Loadings: n=2;13.3.1996,  7.50000030000000E-0002; "
                 "17.4.1996, -1.50000000000000E+0000; ")
POINTS = {datetime(1996, 3, 13): 0.075000003, datetime(1996, 4, 17): -1.5}


def test_format_series_line_is_windows_form():
    assert st.format_series_line("Time Series Loadings", POINTS) == WINDOWS_LINE
    assert st.format_series_line("Alt. Time Series Loadings", {}) == "Alt. Time Series Loadings: n=0;"


def test_a_time_of_day_is_refused_not_guessed():
    with pytest.raises(st.SeriesFormatError):
        st.format_series_line("Time Series Loadings", {datetime(2020, 1, 1, 12): 1.0})
    with pytest.raises(st.SeriesFormatError):
        st.normalise_series_dates("   Time Series Loadings: n=1;1.1.2020 12:00:00,  1.0E+0000; \n")


@pytest.mark.parametrize("line", [FINNISH_LINE, OLD_PORT_LINE, WINDOWS_LINE])
def test_normalise_gives_windows_form_and_keeps_the_values(line):
    for eol in ("\n", "\r\n"):
        text = f'  "ConstLoad":  1.0E+0000{eol}      {line}{eol}      Alt. Time Series Loadings: n=0;{eol}'
        out, n = st.normalise_series_dates(text)
        assert out == text.replace(line, WINDOWS_LINE)
        assert n == (0 if line == WINDOWS_LINE else 1)
        assert st.normalise_series_dates(out) == (out, 0)          # idempotent
        assert not st.dot_date_lines(out) and not st.non_windows_lines(out)


def test_normalise_refuses_a_count_that_does_not_match():
    with pytest.raises(st.SeriesFormatError):
        st.normalise_series_dates("  Time Series Loadings: n=3;13.3.1996,  1.0E+0000; \n")


def test_reader_accepts_both_date_forms_alike():
    for line in (WINDOWS_LINE, FINNISH_LINE, OLD_PORT_LINE):
        assert _parse_series_blob(line.split(";", 1)[1]) == pytest.approx(POINTS)


def test_dot_date_detector_sees_every_dot_form():
    assert len(st.dot_date_lines(FINNISH_LINE + "\n" + OLD_PORT_LINE + "\n" + WINDOWS_LINE + "\n")) == 2


def test_map_loading_writes_windows_form_from_dot_dates():
    rec = (' LoadingsRecord": {\n "UseConstant": FALSE\n "ConstLoad":  7.00000000000000E-0001\n'
           ' ' + FINNISH_LINE + '\n "MultLdg":  1.00000000000000E+0000\n }\n')
    text = '"Dummy": {\n "' + rec + '}\n'
    out = sw.map_loading(text, "inflow", lambda v: 2 * v)
    assert not st.dot_date_lines(out)
    line = next(l.strip() for l in out.splitlines() if "Time Series" in l)
    assert line == st.format_series_line("Time Series Loadings", {d: 2 * v for d, v in POINTS.items()}).strip()


def test_no_module_builds_a_series_line_itself():
    """One writer (series_text) for every series line the port writes: any
    other module that formats ``Time Series Loadings: n=`` would bypass the
    Windows date form."""
    offenders = []
    for path in (ROOT / "aquatox").rglob("*.py"):
        if path.name == "series_text.py":
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"""f["'].*Loadings: n=\{""", line) or re.search(r"\{d\.day\}\.\{d\.month\}", line):
                offenders.append(f"{path.name}:{i}")
    assert offenders == []


