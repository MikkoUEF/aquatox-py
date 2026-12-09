"""Packet P2 step 4: ``--scale-load`` on a study whose loading series write
their dates as ``d.m.yyyy`` (EPA's Lake George NY, as the other EPA example
studies). P1 found load scaling failing on every EPA study at v1.5; TL2 (in
1.5.9) made the writer read both date forms. These tests pin the behaviour:
read ``d.m.yyyy`` and ``dd/mm/yyyy``, scale every value, write ``dd/mm/yyyy``
(Windows crashes reading dot dates back), and read the written copy back."""
import re
from pathlib import Path

import pytest

import main
from aquatox import evaluator as ev
from aquatox import scenario_writer as sw
from aquatox import series_text as st
from aquatox.scenarios import load_records

ROOT = Path(__file__).resolve().parents[1]
#: Lake George as shipped (dd/mm/yyyy since P2 addendum 3); the dot-dated form the EPA copies had is
#: built per test (the ``GEORGE`` fixture), so the d.m.yyyy reading stays covered.
WINDOWS_GEORGE = ROOT / "Lake George NY.txt"
SERIES = re.compile(r"Time Series Loadings: n=(\d+);([^\n]*)")
DOT_DATE = re.compile(r"^\s*\d{1,2}\.\d{1,2}\.\d{4}$")
SLASH_DATE = re.compile(r"^\d{2}/\d{2}/\d{4}$")


def _loads(path, nutrient="P"):
    """(description, slot) -> (constant, {date: value}) of what P scaling moves."""
    sim = ev.load_study(path).template()
    out = {}
    for desc, rec in load_records(sim, nutrient):
        for slot in rec.slots():
            out[(desc, slot.slot)] = (slot.const_load, dict(slot.series))
    return out


@pytest.fixture
def GEORGE(tmp_path):
    """Lake George with its series dates as a Finnish-locale Windows writes them (``1.1.1972``)."""
    def dotted(text):
        one = lambda m: f"{int(m.group(1))}.{int(m.group(2))}.{m.group(3)}"
        return st.SERIES_LINE.sub(lambda m: re.sub(r"(\d{2})/(\d{2})/(\d{4})", one, m.group(0)), text)
    p = tmp_path / "src" / "Lake George NY.txt"
    p.parent.mkdir()
    p.write_bytes(dotted(WINDOWS_GEORGE.read_bytes().decode("latin-1")).encode("latin-1"))
    return p


def test_lake_george_writes_its_loading_dates_as_d_m_yyyy(GEORGE):
    text = GEORGE.read_bytes().decode("latin-1")
    dates = [d for m in SERIES.finditer(text) if int(m.group(1)) for d, _ in st.split_points(m.group(2))]
    assert dates and all(DOT_DATE.match(d) for d in dates)
    assert any(re.match(r"^\s*\d\.", d) for d in dates)          # single-digit days, e.g. 1.1.1972


def test_both_date_forms_read_to_the_same_day():
    assert st.windows_date_text("1.1.1972") == st.windows_date_text("01/01/1972") == "01/01/1972"
    assert st.windows_date_text("30.12.1970") == "30/12/1970"
    with pytest.raises(st.SeriesFormatError):
        st.windows_date_text("1972-01-01")


def test_scale_load_on_lake_george_scales_every_p_value_and_writes_slash_dates(GEORGE, tmp_path):
    before = _loads(GEORGE)
    out = main.scaled_study(GEORGE, {"P": 0.8}, tmp_path)
    assert out.name == "Lake George NY_P0.8.txt"
    written = out.read_bytes().decode("latin-1")
    original = GEORGE.read_bytes().decode("latin-1")
    # every series is now in Windows' dd/mm/yyyy form, the ones the scaling did not touch too
    # (P2 addendum 3: before, those kept the source's dot dates and Windows refused the file)
    changed = [m for m in SERIES.finditer(written) if int(m.group(1)) and m.group(0) not in original]
    assert changed
    for m in SERIES.finditer(written):
        if int(m.group(1)):
            assert all(SLASH_DATE.match(d) for d, _ in st.split_points(m.group(2)))
    # read back: each value (constant and series) is 0.8 x the original, on the same days
    after = _loads(out)
    assert after.keys() == before.keys()
    n_series = 0
    for key, (const, series) in before.items():
        c2, s2 = after[key]
        if const is not None:
            assert c2 == pytest.approx(0.8 * const, rel=1e-12, abs=1e-300)
        assert s2.keys() == series.keys()
        for d, v in series.items():
            assert s2[d] == pytest.approx(0.8 * v, rel=1e-12, abs=1e-300)
        n_series += bool(series)
    assert n_series >= 1


def test_scale_load_on_lake_george_leaves_n_alone_and_writing_again_is_stable(GEORGE, tmp_path):
    out = main.scaled_study(GEORGE, {"P": 1.0, "N": 0.5}, tmp_path)
    before, after = _loads(GEORGE, "N"), _loads(out, "N")
    assert any(series for _, series in before.values())
    for key, (const, series) in before.items():
        assert after[key][1] == pytest.approx({d: 0.5 * v for d, v in series.items()})
    # a second scaling of the written copy (slash dates) works and composes
    text = out.read_bytes().decode("latin-1")
    again = sw.scale_loads(text, sw.load_targets(out, "N"), 2.0)
    (tmp_path / "again.txt").write_bytes(again.encode("latin-1"))
    back = _loads(tmp_path / "again.txt", "N")
    for key, (const, series) in before.items():
        assert back[key][1] == pytest.approx(series)
