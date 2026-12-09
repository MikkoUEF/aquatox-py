"""Packet H13.0: the model-mode switch (aquatox.modes)."""
import warnings
from datetime import datetime
from pathlib import Path

import pytest

from aquatox import evaluator as ev
from aquatox import modes
from aquatox.core import Simulation
from aquatox.io_utils import ScenarioIO
from aquatox.regression import read_reference_csv, run_model_on_simulation
from aquatox.scenario_writer import write_scenario

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = ROOT / "LakePyhajarviFinland.txt"
WINDOW = (datetime(1992, 1, 1), datetime(1992, 1, 11))


def _sim():
    return Simulation.from_parsed(*Simulation.parse_scenario(str(FINNISH_STUDY)))


def test_the_default_mode_is_aquatox():
    sim = _sim()
    assert sim.model_mode == modes.AQUATOX
    assert not modes.is_corrected(sim.env)
    assert sim.set_mode("corrected") is sim
    assert modes.is_corrected(sim.env)
    assert sim.set_mode(None).model_mode == modes.AQUATOX


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        _sim().set_mode("windows")
    with pytest.raises(ValueError):
        ev.evaluate(FINNISH_STUDY, {}, window=WINDOW, mode="windows")


def test_explicit_aquatox_mode_runs_as_the_default():
    a = run_model_on_simulation(_sim(), start=WINDOW[0], end=WINDOW[1])
    b = run_model_on_simulation(_sim().set_mode("aquatox"), start=WINDOW[0], end=WINDOW[1])
    assert a.series == b.series
    assert a.model_mode == b.model_mode == "aquatox"


def test_the_csv_header_carries_the_mode(tmp_path):
    rows = [(datetime(1992, 1, d), {"volume_m3": 1.0e6 + d}) for d in (1, 2)]
    out = tmp_path / "out.csv"
    ScenarioIO.save_all_series(rows, str(out), model_mode="corrected")
    assert out.read_text().splitlines()[0] == "# model_mode: corrected"
    back = read_reference_csv(out)
    assert back.model_mode == "corrected"
    assert back.series["volume_m3"][datetime(1992, 1, 2)] == 1.0e6 + 2
    # without a mode the file is as before
    ScenarioIO.save_all_series(rows, str(out))
    assert out.read_text().startswith("time;")
    assert read_reference_csv(out).model_mode is None


def test_writing_a_corrected_result_to_a_windows_study_warns(tmp_path):
    out = tmp_path / "w.txt"
    with pytest.warns(modes.CorrectedModeWarning):
        write_scenario(FINNISH_STUDY, out, {}, model_mode="corrected")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        write_scenario(FINNISH_STUDY, out, {}, model_mode="aquatox")
        write_scenario(FINNISH_STUDY, out, {})
    assert out.read_bytes() == FINNISH_STUDY.read_bytes()


def test_the_evaluator_records_the_mode_and_keys_the_cache_by_it():
    st = ev.load_study(FINNISH_STUDY)
    vec = ev.Vector({})
    keys = {m: ev.cache_key(st, vec, WINDOW, ev.TARGETS, None, mode=m) for m in modes.MODES}
    assert keys["aquatox"] != keys["corrected"]
    result = ev.evaluate(FINNISH_STUDY, {}, window=WINDOW, mode="corrected")
    assert result.ok, result.reason
    assert result.model_mode == "corrected"
    assert ev.evaluate(FINNISH_STUDY, {}, window=WINDOW).model_mode == "aquatox"


def test_the_hypolimnion_inherits_the_mode():
    from aquatox import hypolimnion as _hyp

    sim = Simulation.load_scenario(str(FINNISH_STUDY)).set_mode("corrected")
    sim.env.volume_sv = sim._find_water_volume()
    sim.env.is_stratified = True
    _hyp.initiate(sim, datetime(1992, 5, 25))
    assert sim.hypo_env is not None and sim.hypo_env.model_mode == "corrected"
