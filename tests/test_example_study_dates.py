"""Packet P2 addendum 3: the example studies and every study the port writes
open in Windows AQUATOX.

Windows AQUATOX 3.2 reads a loading series' dates with the machine's locale;
on the user's machine (dd/mm/yyyy) it refuses ``' 30.12.1970' is not a valid
date and time``. The five EPA example studies had been saved by a Windows
AQUATOX 3.972 with a Finnish short-date format (``d.m.yyyy``) and were shipped
so; the port's writers then copied such dates into every study they wrote
from them (only the series they edited were rewritten, packet TL2). These
tests pin both: the shipped studies hold only ``dd/mm/yyyy`` dates and parse,
and each writer turns a dot-dated source into a study with no dot date.
"""
import re
from pathlib import Path

import pytest

import main
from aquatox import scenario_writer as sw
from aquatox import series_text as st
from aquatox.core import Simulation

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ["Lake George NY.txt", "Lake Jesup FL.txt", "Lake Ontario PCBs.txt",
            "Onondaga Lake NY Sed Diagenesis.txt", "Skensved Denmark TCE.txt"]
OPTIONAL = ["LakePyhajarviFinland.txt"]
#: A d.m.yyyy date anywhere in a file (Pascal reals cannot match: digits run on to the exponent).
DOT_DATE = re.compile(r"(?<![\d.])\d{1,2}\.\d{1,2}\.\d{4}(?![\d.])")
WINDOWS_DATE = re.compile(r"\d{2}/\d{2}/\d{4}")


def _series_dates(text):
    return [d for m in st.SERIES_LINE.finditer(text) for d, _ in st.split_points(m.group("body"))]


def _text(path):
    return Path(path).read_bytes().decode("latin-1")


def _studies():
    return EXAMPLES + [n for n in OPTIONAL if (ROOT / n).exists()]


def dotted(text):
    """``text`` with every series date as a Finnish-locale Windows writes it (``1.1.1972``)."""
    def one(m):
        d, mo, y = m.group(1), m.group(2), m.group(3)
        return f"{int(d)}.{int(mo)}.{y}"
    return st.SERIES_LINE.sub(lambda m: re.sub(r"(\d{2})/(\d{2})/(\d{4})", one, m.group(0)), text)


@pytest.mark.parametrize("name", _studies())
def test_example_study_holds_only_windows_dates(name):
    text = _text(ROOT / name)
    assert not DOT_DATE.search(text), DOT_DATE.search(text).group(0)
    dates = _series_dates(text)
    assert dates
    bad = [d for d in dates if not WINDOWS_DATE.fullmatch(d)]
    assert not bad, bad[:5]


@pytest.mark.parametrize("name", _studies())
def test_example_study_parses(name):
    sim = Simulation.from_parsed(*Simulation.parse_scenario(str(ROOT / name)))
    assert sim.state_vars


def test_dot_dates_to_windows_changes_only_dot_dated_lines():
    george = _text(ROOT / "Lake George NY.txt")
    lines = [m for m in st.SERIES_LINE.finditer(george) if int(m.group("n"))]
    assert len(lines) >= 2
    # one line dotted, the rest as Windows wrote them
    first = lines[0]
    mixed = george[:first.start()] + dotted(first.group(0)) + george[first.end():]
    assert mixed != george
    back, n = st.dot_dates_to_windows(mixed)
    assert n == 1 and back == george
    # a file already in Windows' form is returned unchanged, byte for byte (CRLF kept)
    assert st.dot_dates_to_windows(george) == (george, 0)
    assert "\r\n" in george


def test_dot_dates_become_zero_padded():
    line = "      Time Series Loadings: n=2;1.1.1972,  4.20000000000000E-0004; 30.12.1972,  1.0E+0000; \r\n"
    out, n = st.dot_dates_to_windows(line)
    assert n == 1
    assert "01/01/1972,  4.20000000000000E-0004; 30/12/1972,  1.0E+0000; " in out
    assert out.endswith("\r\n")


@pytest.fixture
def dotted_george(tmp_path):
    p = tmp_path / "Lake George NY.txt"
    p.write_bytes(dotted(_text(ROOT / "Lake George NY.txt")).encode("latin-1"))
    assert DOT_DATE.search(_text(p))
    return p


def _assert_windows_form(path, like):
    """No dot date anywhere, and the same text as ``like`` once the dates are made comparable."""
    text = _text(path)
    assert not DOT_DATE.search(text)
    assert not st.non_windows_lines(text)
    return text


def test_write_scenario_from_a_dotted_study_writes_no_dot_date(dotted_george, tmp_path):
    out = tmp_path / "out.txt"
    sw.write_scenario(dotted_george, out, {})
    text = _assert_windows_form(out, dotted_george)
    assert text == _text(ROOT / "Lake George NY.txt")      # only the dates changed


def test_scaled_study_from_a_dotted_study_writes_no_dot_date(dotted_george, tmp_path):
    folder = tmp_path / "o"
    folder.mkdir()
    out = main.scaled_study(dotted_george, {"P": 0.8}, folder)
    _assert_windows_form(out, dotted_george)
    # same result as scaling the Windows-form original
    ref = main.scaled_study(ROOT / "Lake George NY.txt", {"P": 0.8}, tmp_path)
    assert _text(out) == _text(ref)


def test_windows_study_text_refuses_a_dot_date_it_cannot_write():
    bad = "      Time Series Loadings: n=1;1.1.1972 12:00:00,  1.0E+0000; \n"
    with pytest.raises(sw.ScenarioWriteError):
        sw.windows_study_text(bad)


def test_calibration_write_back_from_a_dotted_study_writes_no_dot_date(dotted_george, tmp_path):
    from types import SimpleNamespace
    from aquatox.calibration import engine
    camp = SimpleNamespace(linked=False, study=dotted_george, vector=lambda x: {})
    out = tmp_path / "solution.txt"
    assert engine.write_solution(camp, [], out, "test") == []
    _assert_windows_form(out, dotted_george)
    assert _text(out) == _text(ROOT / "Lake George NY.txt")
