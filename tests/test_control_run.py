"""Packet MW1: Windows' control run (``aquatox.control_run``) and the
comparison tools saying which stored Windows run they compare with.

A Windows control run applies the study's ``Control_Opt_Rec`` before the
run (AQSTUDY.inc SetupControlRun): for nutrients, detritus, sediments and
toxicants SetMult -> MultLdg 1, OmitInflow -> inflow 0, OmitPS/DP/NPS ->
that slot 0, ZeroInitCond -> initial condition 0; organisms untouched.
CLAUDE.md 5.122."""
import re
from datetime import datetime
from pathlib import Path

import pytest

from aquatox import control_run as cr

ROOT = Path(__file__).resolve().parent.parent
PYH = ROOT / "LakePyhajarviFinland.txt"
DAY = datetime(1992, 6, 15)


def _set_in_record(text: str, pname: str, key: str, value: str, nth: int = 0) -> str:
    """``key`` (e.g. "Alt_ConstLoad") set to ``value`` in ``pname``'s
    LoadingsRecord, the ``nth`` occurrence after its PName."""
    k = text.index(f'"PName^": "{pname}"')
    rx = re.compile(rf'"{re.escape(key)}":\s*\S+')
    m = None
    for _ in range(nth + 1):
        m = rx.search(text, k)
        k = m.end()
    return text[:m.start()] + f'"{key}": {value}' + text[m.end():]


def _template(path):
    from aquatox import evaluator as ev
    return ev.load_study(path).template()


def _sv(sim, name):
    return next(sv for sv in sim.state_vars if sv.name == name)


def test_parse_reads_all_24_flags():
    opts = cr.parse(PYH.read_bytes().decode("latin-1"))
    assert set(opts.flags) == set(cr.CATEGORIES)
    assert all(set(v) == set(cr.FLAGS) for v in opts.flags.values())
    assert opts.get("Nutrient", "SetMult") is False and opts.get("Nutrient", "OmitInflow") is False
    assert opts.get("Tox", "ZeroInitCond") is True and opts.get("Tox", "SetMult") is True
    assert opts.lines()[1] == "Nutrient: (nothing)"


def test_missing_record_or_flag_is_refused(tmp_path):
    assert cr.parse('"Foo": TRUE') is None
    text = '"Control_Opt_Rec": {\n "Tox.SetMult": TRUE\n }'
    with pytest.raises(cr.ControlRunError, match="lacks"):
        cr.parse(text)
    p = tmp_path / "x.txt"
    p.write_text('"Foo": 1', encoding="latin-1")
    with pytest.raises(cr.ControlRunError, match="no Control_Opt_Rec"):
        cr.read(p)


def test_carrier_toxicants_and_linked_studies_are_refused():
    ontario = ROOT / "Lake Ontario PCBs.txt"
    with pytest.raises(cr.ControlRunError, match="OmitTox"):
        cr.apply(_template(ontario), cr.read(ontario))
    assert cr.changes(ontario)[0].startswith("(cannot tell")


def test_evaluate_records_the_control_run_and_keys_the_cache(tmp_path):
    from aquatox import evaluator as ev
    st = ev.load_study(PYH)
    v = ev.default_vector(st, classes=())
    k0 = ev.cache_key(st, v, None, ev.TARGETS, None)
    assert ev.cache_key(st, v, None, ev.TARGETS, None, control_run=False) == k0
    assert ev.cache_key(st, v, None, ev.TARGETS, None, control_run=True) != k0
    window = (datetime(1992, 1, 1), datetime(1992, 1, 10))
    a = ev.evaluate(PYH, window=window)
    b = ev.evaluate(PYH, window=window, control_run=True)
    assert a.ok and b.ok and b.control_run and not a.control_run and b.control_notes == []
    assert a.output.series == b.output.series            # the optional Finnish study: nothing to change


# --- the decisive comparisons: the port's control run against Windows' ------

def _ia(obs, mod):
    days = sorted(set(obs) & set(mod))
    o = [obs[d] for d in days]
    p = [mod[d] for d in days]
    om = sum(o) / len(o)
    sse = sum((b - a) ** 2 for a, b in zip(o, p))
    pot = sum((abs(b - om) + abs(a - om)) ** 2 for a, b in zip(o, p))
    return 1.0 - sse / pot, len(days)


def _check_against_windows(study, windows, min_days):
    from aquatox import objectives as ob
    from aquatox import postprocess as pp
    win_src = pp.from_windows(windows, span="control")
    assert win_src.run_kind == "control"
    port = pp.from_study(study, mode="aquatox", control_run=True).outputs[None].series
    win = win_src.outputs[None].series
    for target in ("TN", "TP", "O2", "Chl-a"):
        col = ob.TARGET_COLUMNS[target]
        ia, n = _ia(win[col], port[col])
        assert n >= min_days
        assert ia >= 0.999, f"{Path(study).name} {target}: daily IA {ia:.5f}"


