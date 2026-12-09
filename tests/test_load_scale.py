"""Packet MW1 (kept part of the withdrawn MW1.2): the port's own load
scaling lives in ``LoadingSlot.scale``, not in the file's MultLdg, and the
writer bakes it into the values (``scenario_writer.bake_load_scales``). A
Windows control run sets nutrient/detritus MultLdg to 1 (Control_Opt_Rec
SetMult), so a scaling held in MultLdg would vanish there. With ``scale`` 1 a
normal run is unchanged bit for bit."""
import re
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PYH = ROOT / "LakePyhajarviFinland.txt"
DAY = datetime(1992, 6, 15)


def _with_nitrate_inflow_mult(tmp_path, value: float) -> Path:
    """the optional Finnish study with nitrate's inflow (a 391-point series) MultLdg set."""
    text = PYH.read_bytes().decode("latin-1")
    k = text.index('"PName^": "Nitrate as N"')
    m = re.compile(r'"MultLdg":\s*[-\d.E+]+').search(text, k)
    text = text[:m.start()] + f'"MultLdg":  {value:.14E}' + text[m.end():]
    out = tmp_path / "pyh_no3_mult.txt"
    out.write_bytes(text.encode("latin-1"))
    return out


def _nitrate(state_vars):
    return next(sv for sv in state_vars if sv.name == "Nitrate as N")


def test_scale_one_is_multldg_exactly():
    from aquatox import loadings as ld
    sl = ld.LoadingSlot(ld.SLOT_INFLOW, const_load=3.0, mult_ldg=1.2)
    assert sl.factor == 1.2 and sl.scaled_constant() == 3.0 * 1.2
    sl.scale = 0.5
    assert sl.scaled_constant() == 3.0 * (1.2 * 0.5)

# --- MW1.2: load scaling is baked into the written values, not MultLdg ------
def _load_snapshot(sim, mode, days):
    """Every loading slot's value (state variables' own records and the
    detrital input) on ``days`` in ``mode``."""
    env = sim.env
    env.model_mode = mode
    out = {}
    for sv in sim.state_vars:
        if getattr(sv, "loadings", None) is not None:
            for sl in sv.loadings.slots():
                out.update({(sv.name, sl.slot, d): env._loading_slot_value(sl, d) for d in days})
    for sl in env.detrital_input.load.slots():
        out.update({("detrital input", sl.slot, d): env._loading_slot_value(sl, d) for d in days})
    return out


def test_a_scaled_study_written_back_and_reread_gives_the_same_loads(tmp_path):
    from aquatox import evaluator as ev
    from aquatox import scenarios as sc
    from aquatox import scenario_writer as sw
    src = _with_nitrate_inflow_mult(tmp_path, 1.2)          # a non-unit MultLdg the scaling must leave alone
    sim = ev.load_study(src).template()
    sc._scale_loads(sim, "P_load", 0.8)
    sc._scale_loads(sim, "N_load", 0.5)
    sc._scale_loads(sim, "organic_load", 1.5)
    assert sw.scaled_slots(sim)
    out = tmp_path / "scaled.txt"
    sw.write_scenario(src, out, {}, load_scales=sim)
    text = out.read_bytes().decode("latin-1")
    k = text.index('"PName^": "Nitrate as N"')
    assert re.compile(r'"MultLdg":\s*1\.2').search(text, k)   # the file's MultLdg untouched
    reread = ev.load_study(out).template()
    assert sw.scaled_slots(reread) == []
    days = [datetime(1992, 1, 8), DAY, datetime(1992, 11, 3), datetime(1993, 3, 1)]
    for mode in ("aquatox", "corrected"):
        want, got = _load_snapshot(sim, mode, days), _load_snapshot(reread, mode, days)
        assert want.keys() == got.keys()
        assert any(v > 0 for v in want.values())
        for key, v in want.items():
            assert got[key] == pytest.approx(v, rel=1e-12, abs=1e-15), (mode, key)
    # and the scaling acted: nitrate's inflow is half the unscaled study's
    plain = ev.load_study(src).template()
    plain.env.model_mode = reread.env.model_mode = "aquatox"
    no3 = lambda s: _nitrate(s.state_vars).loadings.inflow
    assert reread.env._loading_slot_value(no3(reread), DAY) == pytest.approx(
        0.5 * plain.env._loading_slot_value(no3(plain), DAY), rel=1e-12)


def test_an_unscaled_study_is_written_unchanged(tmp_path):
    from aquatox import evaluator as ev
    from aquatox import scenario_writer as sw
    out = tmp_path / "same.txt"
    sw.write_scenario(PYH, out, {}, load_scales=ev.load_study(PYH).template())
    assert out.read_bytes() == PYH.read_bytes()


def test_an_ambiguous_name_is_refused():
    from aquatox import scenario_writer as sw
    text = PYH.read_bytes().decode("latin-1")
    with pytest.raises(sw.ScenarioWriteError, match="named 'Undisplayed'"):
        sw.map_loading(text, "inflow", lambda v: 2 * v, pname="Undisplayed")


def test_the_scale_load_text_path_moves_what_the_in_memory_scaling_moves(tmp_path):
    """main.py --scale-load (scenario_writer.scale_loads/load_targets) and the
    P_load driver agree record by record. Before MW1 the text path also scaled
    the first "Undisplayed" block (a detritus compartment's own record) once
    per zero-load "Undisplayed" animal."""
    from aquatox import evaluator as ev
    from aquatox import scenarios as sc
    from aquatox import scenario_writer as sw
    text = PYH.read_bytes().decode("latin-1")
    text = sw.scale_loads(text, sw.load_targets(PYH, "P"), 0.8)
    text = sw.scale_loads(text, sw.load_targets(PYH, "N"), 0.5)
    out = tmp_path / "pyh_P0.8_N0.5.txt"
    out.write_bytes(text.encode("latin-1"))
    sim = ev.load_study(PYH).template()
    sc._scale_loads(sim, "P_load", 0.8)
    sc._scale_loads(sim, "N_load", 0.5)
    reread = ev.load_study(out).template()
    days = [datetime(1992, 1, 8), DAY, datetime(1993, 3, 1)]
    want, got = _load_snapshot(sim, "aquatox", days), _load_snapshot(reread, "aquatox", days)
    for key, v in want.items():
        assert got[key] == pytest.approx(v, rel=1e-12, abs=1e-15), key
