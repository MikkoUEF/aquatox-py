"""PO4_load: the phosphate record only (packet K7A follow-up).

P_load scales phosphate, the detrital input and organisms' loads together, so
organic matter moves with P; PO4_load scales the dissolved phosphate alone. A
study whose phosphate loading carries total P (Total-P flags) is refused,
since its dissolved part is the remainder after the organic part."""
from datetime import datetime

import pytest

from aquatox import classify as _classify
from aquatox import evaluator as _ev
from aquatox import scenarios as sc

NO_TP = "Lake Jesup FL.txt"                 # Total-P flags off
WITH_TP = "LakePyhajarviFinland.txt"        # Total-P flags on


def _sim(path):
    return _ev.load_study(path).template()


def _mults(rec):
    # MultLdg times the port's own scaling (``slot.scale``, packet MW1)
    return [slot.multiplier * slot.scale for slot in rec.slots()]


def test_po4_load_scales_phosphate_and_nothing_else():
    sim = _sim(NO_TP)
    po4 = sc._nutrient_sv(sim, _classify.KIND_PHOSPHORUS)
    det = sim.env.detrital_input.load
    before_po4, before_det = _mults(po4.loadings), _mults(det)
    others = {sv.name: _mults(sv.loadings) for sv in sim.state_vars
              if sv is not po4 and getattr(sv, "loadings", None) is not None}
    note = sc.apply_driver(sim, sc.Driver("PO4_load", [1.5]), 1.5,
                           (datetime(2000, 1, 1), datetime(2000, 12, 31)))
    assert note.startswith("PO4_load x1.5: ") and po4.name in note
    assert _mults(po4.loadings) == pytest.approx([1.5 * b for b in before_po4])
    assert _mults(det) == before_det
    assert {n: _mults(sv.loadings) for n, sv in ((sv.name, sv) for sv in sim.state_vars)
            if n in others} == others


def test_p_load_still_moves_the_detrital_input():
    sim = _sim(NO_TP)
    det = sim.env.detrital_input.load
    before = _mults(det)
    sc.apply_driver(sim, sc.Driver("P_load", [1.5]), 1.5, (None, None))
    assert _mults(det) == pytest.approx([1.5 * b for b in before])


def test_po4_load_is_refused_when_phosphate_carries_total_p():
    sim = _sim(WITH_TP)
    with pytest.raises(sc.ScenarioError, match="total P"):
        sc.apply_driver(sim, sc.Driver("PO4_load", [0.5]), 0.5, (None, None))


def test_po4_is_a_pulse_key_and_po4_load_has_a_neutral_value():
    assert "PO4" in sc.PULSE_LOADS
    assert sc.NEUTRAL["PO4_load"] == 1.0
    assert "PO4_load" in sc.DRIVERS


def test_scale_load_cli_parses_po4_and_refuses_p_with_po4():
    import main
    assert main._parse_scale_load("PO4=0.5") == {"PO4": 0.5}
    with pytest.raises(main.UsageError):
        main._parse_scale_load("P=0.5,PO4=0.5")


