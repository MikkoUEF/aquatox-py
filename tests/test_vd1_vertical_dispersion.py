"""Packet VD1: the Corrected-mode choice of the epilimnion-hypolimnion
dispersion of a dynamically stratified single segment
(``hypolimnion.vertical_dispersion``, ``Simulation.set_vertical_dispersion``).

"aquatox" (the default) is Windows' CalcVertDispersion unchanged: the
retention-time formula up to 180 d, else eq. 19. "temperature" is eq. 19
whatever the retention time; a number is a constant, m2/d, while stratified.
Anything but "aquatox" is Corrected mode only. CLAUDE.md 5.125."""
import json
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from aquatox import hypolimnion as _hyp
from aquatox import modes
from aquatox.core import Simulation

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = ROOT / "LakePyhajarviFinland.txt"
T0 = datetime(1992, 5, 25)
WINDOW = (datetime(1992, 1, 1), datetime(1992, 1, 11))


def _split(mode="corrected", vd=None):
    """the optional Finnish study split at T0, as tests/test_hypolimnion.py does."""
    sim = Simulation.load_scenario(str(FINNISH_STUDY)).set_mode(mode)
    if vd is not None:
        sim.set_vertical_dispersion(vd)
    sim.env.volume_sv = sim._find_water_volume()
    sim.env.is_stratified = True
    _hyp.initiate(sim, T0)
    return sim


# -- the setting ---------------------------------------------------------------

def test_check_vertical_dispersion_accepts_the_three_forms():
    assert modes.check_vertical_dispersion(None) == "aquatox"
    assert modes.check_vertical_dispersion(" Aquatox ") == "aquatox"
    assert modes.check_vertical_dispersion("temperature") == "temperature"
    assert modes.check_vertical_dispersion(1) == 1.0
    assert modes.check_vertical_dispersion("0.3") == 0.3
    assert modes.vertical_dispersion_text(1.0) == "1" and modes.vertical_dispersion_text(0.3) == "0.3"
    for bad in (0, -1.0, float("nan"), float("inf"), "retention", True, [1.0]):
        with pytest.raises(ValueError, match="vertical_dispersion"):
            modes.check_vertical_dispersion(bad)


def test_the_default_is_aquatox():
    sim = Simulation.load_scenario(str(FINNISH_STUDY))
    assert sim.vertical_dispersion == "aquatox"
    assert sim.set_mode("corrected").vertical_dispersion == "aquatox"


@pytest.mark.parametrize("value", ["temperature", 1.0])
def test_aquatox_mode_refuses_anything_but_aquatox(value):
    sim = Simulation.load_scenario(str(FINNISH_STUDY))
    with pytest.raises(ValueError, match="Corrected mode only"):
        sim.set_vertical_dispersion(value)
    sim.set_vertical_dispersion("aquatox")              # the default is always fine
    # nor can a Corrected-mode setting be carried back into Aquatox mode
    sim.set_mode("corrected").set_vertical_dispersion(value)
    with pytest.raises(ValueError, match="Corrected mode only"):
        sim.set_mode("aquatox")


def test_the_setting_reaches_an_existing_hypolimnion():
    sim = _split()
    sim.set_vertical_dispersion(2.5)
    assert sim.env.vertical_dispersion_setting == 2.5 == sim.hypo_env.vertical_dispersion_setting


# -- the three branches on a synthetic environment ------------------------------

def test_aquatox_branch_is_windows_on_both_sides_of_180_days():
    sim = _split()
    env = sim.env
    short = env.volume / 50.0
    assert _hyp.vertical_dispersion(env, T0, short) == pytest.approx(1.37e4 * 50.0 ** -2.269)
    # retention > 180 d (no discharge: 1000 d): eq. 19 from the temperatures
    epi, hyp = env.raw_temperature_pair(T0)
    from datetime import timedelta
    before = env.raw_temperature_pair(T0 - timedelta(days=1))[1]
    after = env.raw_temperature_pair(T0 + timedelta(days=1))[1]
    eq19 = (100.0 if epi == hyp else
            env.get_depth() * env.hypolimnion_volume() / env.thermocline_area() * abs(before - after) / (epi - hyp))
    assert _hyp.vertical_dispersion(env, T0, 0.0) == pytest.approx(eq19)
    assert _hyp.vertical_dispersion(env, T0, env.volume / 365.0) == pytest.approx(eq19)


def test_temperature_branch_ignores_the_retention_time():
    sim = _split(vd="temperature")
    env = sim.env
    eq19 = _hyp.vertical_dispersion(env, T0, 0.0)                       # 1000 d: eq. 19 anyway
    assert _hyp.vertical_dispersion(env, T0, env.volume / 11.0) == pytest.approx(eq19)   # 11 d
    assert _hyp.vertical_dispersion(env, T0, env.volume / 50.0) == pytest.approx(eq19)
    assert eq19 != pytest.approx(1.37e4 * 11.0 ** -2.269)


@pytest.mark.parametrize("value", [1.0, 0.3, 60.0])
def test_constant_branch_is_the_constant(value):
    sim = _split(vd=value)
    env = sim.env
    for discharge in (0.0, env.volume / 11.0, env.volume / 500.0):
        assert _hyp.vertical_dispersion(env, T0, discharge) == value


def test_constant_branch_without_a_thermocline_is_zero(monkeypatch):
    sim = _split(vd=1.0)
    monkeypatch.setattr(type(sim.env), "thermocline_area", lambda self: 0.0)
    assert _hyp.vertical_dispersion(sim.env, T0, sim.env.volume / 11.0) == 0.0


def test_not_stratified_gives_zero_dispersion():
    """vertical_dispersion is computed only while split: a mixed run keeps
    0, whatever the setting."""
    sim = Simulation.load_scenario(str(FINNISH_STUDY)).set_mode("corrected").set_vertical_dispersion(5.0)
    seen = []
    sim.on_day = lambda s, t: seen.append((s.hypo_env is None, s.env.vert_dispersion))
    sim.run(time_start=WINDOW[0], time_end=WINDOW[1])
    assert seen and all(mixed and d == 0.0 for mixed, d in seen)


def test_the_bulk_exchange_scales_with_the_constant():
    """Only the dispersion changes: BulkMixCoeff = D x ThermoclArea / ZMean
    and TurbDiff follow it linearly."""
    from aquatox import classify as _classify
    sim = _split(vd=1.0)
    env, hypo = sim.env, sim.hypo_env
    oxygen = next(sv for sv in sim.state_vars if _hyp._kind(sv) == _classify.KIND_OXYGEN)
    oxygen_hyp = next(sv for sv in sim.hypo_vars if sv.name == oxygen.name)
    oxygen_hyp.value = oxygen.value / 2                     # a gradient to diffuse
    rates = {}
    for d in (1.0, 4.0):
        env.vert_dispersion = _hyp.vertical_dispersion(env, T0, 0.0) * d
        rates[d] = _hyp.exchange_rates(env, hypo, sim.state_vars, sim.hypo_vars)[0][oxygen.name]
    assert rates[1.0] != 0.0
    assert rates[4.0] == pytest.approx(4.0 * rates[1.0], rel=1e-12)


# -- the aquatox default is the code as it was ----------------------------------

def test_explicit_aquatox_is_identical_to_the_default():
    a = Simulation.load_scenario(str(FINNISH_STUDY))
    b = Simulation.load_scenario(str(FINNISH_STUDY)).set_vertical_dispersion("aquatox")
    for sim in (a, b):
        sim.run(time_start=WINDOW[0], time_end=WINDOW[1])
    assert a.output_results() == b.output_results()


# -- CLI, evaluator, calibration spec -------------------------------------------

def _main(tmp_path, *extra):
    out = tmp_path / "x.csv"
    r = subprocess.run([sys.executable, str(ROOT / "main.py"), "-i", str(FINNISH_STUDY), "--start", "01.01.1992",
                        "--end", "03.01.1992", "--all-series-csv", str(out), *extra],
                       cwd=ROOT, capture_output=True, text=True)
    return r, out


def test_main_vertical_dispersion(tmp_path):
    r, out = _main(tmp_path, "--mode", "corrected", "--vertical-dispersion", "1.0")
    assert r.returncode == 0, r.stderr
    head = [ln for ln in out.read_text().splitlines() if ln.startswith("#")]
    assert "# vertical_dispersion: 1 m2/d" in head
    r, out = _main(tmp_path, "--mode", "corrected")
    assert r.returncode == 0 and not any("vertical_dispersion" in ln for ln in out.read_text().splitlines())
    bad, _ = _main(tmp_path, "--vertical-dispersion", "temperature")
    assert bad.returncode != 0 and "Corrected mode only" in (bad.stderr + bad.stdout)
    bad, _ = _main(tmp_path, "--mode", "corrected", "--vertical-dispersion", "-2")
    assert bad.returncode != 0 and "vertical dispersion" in (bad.stderr + bad.stdout)


def test_the_evaluator_records_it_and_keys_the_cache_by_it():
    from aquatox import evaluator as ev
    st = ev.load_study(str(FINNISH_STUDY))
    v = ev.Vector({})
    k0 = ev.cache_key(st, v, WINDOW, ev.TARGETS, None)
    assert ev.cache_key(st, v, WINDOW, ev.TARGETS, None, vertical_dispersion="aquatox") == k0
    k1 = ev.cache_key(st, v, WINDOW, ev.TARGETS, None, vertical_dispersion=1.0)
    kt = ev.cache_key(st, v, WINDOW, ev.TARGETS, None, vertical_dispersion="temperature")
    assert len({k0, k1, kt}) == 3
    with pytest.raises(ValueError, match="Corrected mode only"):
        ev.evaluate(str(FINNISH_STUDY), window=WINDOW, vertical_dispersion=1.0)
    res = ev.evaluate(str(FINNISH_STUDY), window=WINDOW, mode="corrected", vertical_dispersion=1.0)
    assert res.ok, res.reason
    assert res.vertical_dispersion == 1.0 and res.model_mode == "corrected"


# -- lake B segment 3: the regression the packet asks for -------------------

