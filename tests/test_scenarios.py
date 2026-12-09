"""Packet R1: scenario files and drivers (R1.1)."""
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aquatox import scenarios as sc
from aquatox.core import Simulation

ROOT = Path(__file__).resolve().parent.parent
PYH = "LakePyhajarviFinland.txt"


def _sim(rel):
    return Simulation.from_parsed(*Simulation.parse_scenario(str(ROOT / rel)))


def _toml(tmp_path, text, study=PYH):
    p = tmp_path / "s.toml"
    p.write_text(f'study = "{(ROOT / study).as_posix()}"\n' + text, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# The file and its messages
# ---------------------------------------------------------------------------

def test_a_full_file_reads(tmp_path):
    s = sc.load(_toml(tmp_path, '''
mode = "corrected"
period = { start = 1992-01-01, years = 3 }
forcing = { method = "resample_years", seed = 7, replicates = 2 }
[[driver]]
what = "P_load"
multiplier = [0.5, 1.0, 1.5]
[[driver]]
what = "pulse"
loads = { P = 5.0, organic = 3.0 }
start = 1993-07-01
days = 30
'''))
    assert s.mode == "corrected" and s.forcing == "resample_years" and (s.seed, s.replicates) == (7, 2)
    assert s.window() == (datetime(1992, 1, 1), datetime(1994, 12, 31))
    runs = s.expand()
    assert len(runs) == 6                               # 3 multipliers x pulse absent/present
    assert {r["pulse"] for r in runs} == {False, True}
    assert s.reference_values() == {"P_load": 1.0, "pulse": False}


@pytest.mark.parametrize("text, message", [
    ('modee = "aquatox"\n', "unknown key 'modee' (did you mean 'mode'?)"),
    ('mode = "fast"\n', "mode: model mode must be one of"),
    ('period = { start = 1992-01-01, years = 2, end = 1993-01-01 }\n', "give years or end, not both"),
    ('period = { start = "1.1.1992" }\n', "is not a date"),
    ('forcing = { method = "bootstrap" }\n', "forcing.method: 'bootstrap' is not one of"),
    ('forcing = { replicates = 3 }\n', "replicates > 1 needs method"),
    ('[[driver]]\nwhat = "P_lod"\nmultiplier = 0.8\n', "unknown driver 'P_lod' (did you mean 'P_load'?)"),
    ('[[driver]]\nwhat = "P_load"\nmultipler = 0.8\n', "unknown key 'multipler' (did you mean 'multiplier'?)"),
    ('[[driver]]\nwhat = "P_load"\n', "missing multiplier"),
    ('[[driver]]\nwhat = "P_load"\nmultiplier = [0.8, 0.8]\n', "repeats a value"),
    ('[[driver]]\nwhat = "flow"\nmultiplier = -1\n', "cannot be negative"),
    ('[[driver]]\nwhat = "pulse"\nloads = { Fe = 2 }\nstart = 1992-06-01\ndays = 3\n', "unknown key 'Fe'"),
    ('combine = "zip"\n[[driver]]\nwhat = "P_load"\nmultiplier = [0.8, 1.2]\n'
     '[[driver]]\nwhat = "N_load"\nmultiplier = [0.8, 1.0, 1.2]\n', "has 2 values, the longest sweep has 3"),
])
def test_clear_messages(tmp_path, text, message):
    with pytest.raises(sc.ScenarioError, match=None) as exc:
        sc.load(_toml(tmp_path, text))
    assert message in str(exc.value)


def test_missing_study_is_named(tmp_path):
    p = tmp_path / "s.toml"
    p.write_text('study = "nowhere.txt"\n')
    with pytest.raises(sc.ScenarioError, match="study: file not found: .*nowhere.txt"):
        sc.load(p)


def test_zip_takes_the_sweeps_side_by_side(tmp_path):
    s = sc.load(_toml(tmp_path, 'combine = "zip"\n[[driver]]\nwhat = "P_load"\nmultiplier = [0.8, 1.2]\n'
                                '[[driver]]\nwhat = "N_load"\nmultiplier = [0.9, 1.1]\n'
                                '[[driver]]\nwhat = "flow"\nmultiplier = 1.0\n'))
    assert s.expand() == [{"P_load": 0.8, "N_load": 0.9, "flow": 1.0},
                          {"P_load": 1.2, "N_load": 1.1, "flow": 1.0}]


def test_unknown_parameter_key_is_named(tmp_path):
    s = sc.load(_toml(tmp_path, '[[driver]]\nwhat = "parameter"\nkey = "plant:Nosuch:kp"\nvalue = 0.1\n'))
    with pytest.raises(sc.ScenarioError, match="driver parameter: .*Nosuch"):
        s.check_against(_sim(PYH))


# ---------------------------------------------------------------------------
# The drivers
# ---------------------------------------------------------------------------

def _p_entering(rel, factor, days=10):
    """kg of P entering over ``days`` days (the P audit's external loads),
    at a fixed step so both runs use the same step partition."""
    from aquatox import evaluator as ev
    from aquatox import p_audit

    sim = _sim(rel)
    ev._force_fixed_step(sim)
    start = sim.env.setup.first_day
    if factor != 1.0:
        sc._scale_loads(sim, "P_load", factor)
    au = p_audit.start()
    try:
        sim.run(time_start=start, time_end=start + timedelta(days=days), dt_days=1.0)
    finally:
        p_audit.stop()
    ext = au.summary()["external_kg"]
    return {k: v for k, v in ext.items() if k.startswith("load:")}


def test_n_load_scales_nitrate_and_ammonia_only():
    from aquatox import classify
    sim = _sim(PYH)
    note = sc._scale_loads(sim, "N_load", 0.5)
    for kind in (classify.KIND_NITRATE, classify.KIND_AMMONIA):
        assert {s.multiplier * s.scale for s in sc._nutrient_sv(sim, kind).loadings.slots()} == {0.5}
    assert {s.multiplier * s.scale for s in sc._nutrient_sv(sim, classify.KIND_PHOSPHORUS).loadings.slots()} == {1.0}
    assert {s.multiplier * s.scale for s in sim.env.detrital_input.load.slots()} == {1.0}
    assert "Nitrate" in note or "nitrate" in note.lower()


def test_organic_load_scales_the_detrital_input_only():
    from aquatox import classify
    sim = _sim(PYH)
    sc._scale_loads(sim, "organic_load", 2.0)
    assert {s.multiplier * s.scale for s in sim.env.detrital_input.load.slots()} == {2.0}
    assert {s.multiplier * s.scale for s in sc._nutrient_sv(sim, classify.KIND_PHOSPHORUS).loadings.slots()} == {1.0}


def test_flow_changes_residence_time_not_volume():
    sim, ref = _sim(PYH), _sim(PYH)
    sc._apply_flow(sim, 1.5)
    env, env0 = sim.env, ref.env
    for t in list(env0.inflow_series)[:50:7]:
        i, o = env._get_series_value(env.inflow_series, t), env._get_series_value(env.outflow_series, t)
        i0, o0 = env0._get_series_value(env0.inflow_series, t), env0._get_series_value(env0.outflow_series, t)
        assert i == pytest.approx(1.5 * i0)
        assert i - o == pytest.approx(i0 - o0, abs=1e-6 * max(abs(i0), 1.0))


def test_level_cannot_empty_the_lake():
    sim = _sim(PYH)
    start = sim.env.setup.first_day
    with pytest.raises(sc.ScenarioError, match="volume would fall"):
        sc._apply_level(sim, -1000.0, (start, start + timedelta(days=5)))


def test_parameter_sets_any_vector_key():
    from aquatox import parameter_vector as pv
    sim = _sim(PYH)
    name = next(sv.params.name for sv in sim.state_vars
                if type(sv).__name__ == "Plant" and sv.params is not None and sv.params.kp)
    d = sc.Driver("parameter", [0.07], {"key": f"plant:{name}:kp"})
    assert sc.apply_driver(sim, d, 0.07, None) == f"plant:{name}:kp = 0.07"
    assert pv.get_values(sim, [f"plant:{name}:kp"]) == [0.07]


def test_pulse_multiplies_the_loads_for_its_days_only():
    from aquatox import classify
    sim = _sim(PYH)
    sc._scale_loads(sim, "P_load", 0.5)             # a sweep value under the pulse
    start = datetime(1992, 7, 1)
    pulse = sc._Pulse(sim, {"P": 4.0, "NH4": 2.0}, start, 3)
    po4 = sc._nutrient_sv(sim, classify.KIND_PHOSPHORUS).loadings.inflow
    nh4 = sc._nutrient_sv(sim, classify.KIND_AMMONIA).loadings.inflow
    seen = []
    for k in range(-1, 5):
        pulse(sim, start + timedelta(days=k))
        seen.append((po4.multiplier * po4.scale, nh4.multiplier * nh4.scale))
    assert seen == [(0.5, 1.0), (2.0, 2.0), (2.0, 2.0), (2.0, 2.0), (0.5, 1.0), (0.5, 1.0)]


def test_neutral_values_change_nothing():
    sim = _sim(PYH)
    s = sc.Scenario(path=None, study=ROOT / PYH, drivers=[
        sc.Driver("P_load", [1.0]), sc.Driver("flow", [1.0]), sc.Driver("level", [0.0]),
        sc.Driver("pulse", [False, True], {"loads": {"P": 2.0}, "start": datetime(1992, 5, 1), "days": 2})])
    window = (datetime(1992, 1, 1), datetime(1992, 12, 31))
    assert sc.apply_drivers(sim, s, s.reference_values(), window) == []
    assert sim.on_day is None
    assert {(sl.mult_ldg, sl.scale) for sv in sim.state_vars if getattr(sv, "loadings", None) is not None
            for sl in sv.loadings.slots()} <= {(None, 1.0), *(
                (sl.mult_ldg, sl.scale) for sv in _sim(PYH).state_vars if getattr(sv, "loadings", None) is not None
                for sl in sv.loadings.slots())}


# ---------------------------------------------------------------------------
# R1.2 Long forcing
# ---------------------------------------------------------------------------

from aquatox import forcing as fc  # noqa: E402


def _years(rel=PYH):
    env, _ = Simulation.parse_scenario(str(ROOT / rel))
    return fc.source_years(env.setup.first_day, env.setup.last_day)


def test_source_years_start_on_the_study_day():
    assert [y.label for y in _years()] == ["1992-01-01", "1993-01-01"]   # study ends 30 Dec 1993


def test_resampled_sequence_is_reproducible_and_paired():
    ys = _years()
    a = fc.sequence("resample_years", ys, ys, datetime(1992, 1, 1), 30, seed=3, replicate=1)
    b = fc.sequence("resample_years", ys, ys, datetime(1992, 1, 1), 30, seed=3, replicate=1)
    c = fc.sequence("resample_years", ys, ys, datetime(1992, 1, 1), 30, seed=3, replicate=2)
    assert [y.label for y in a] == [y.label for y in b] != [y.label for y in c]
    assert {y.label for y in a} == {"1992-01-01", "1993-01-01"}


def test_repeat_last_year_repeats_the_last_study_year():
    ys = _years()
    seq = fc.sequence("repeat_last_year", ys, ys, datetime(1992, 1, 1), 4)
    assert [y.label for y in seq] == ["1992-01-01", "1993-01-01", "1993-01-01", "1993-01-01"]


def test_each_input_reads_its_source_day_29_february_included():
    ref, sim = _sim(PYH), _sim(PYH)
    ys = _years()
    seq = [ys[1], ys[0], ys[1]]            # 1992 (leap) <- 1993; 1993 <- 1992 (leap); 1994 <- 1993
    counts = fc.apply(sim, datetime(1992, 1, 1), seq, ys)
    assert counts["env"] >= 6 and counts["slots"] >= 3
    env, env0 = sim.env, ref.env
    pairs = [(datetime(1992, 2, 29), datetime(1993, 2, 28)),     # duplicated 28 February
             (datetime(1992, 7, 14), datetime(1993, 7, 14)),
             (datetime(1993, 2, 28), datetime(1992, 2, 28)),     # 1992-02-29 is not read
             (datetime(1993, 3, 1), datetime(1992, 3, 1)),
             (datetime(1994, 6, 30), datetime(1993, 6, 30))]
    for attr in ("inflow_series", "outflow_series", "temp_epi_series", "light_series", "ph_series"):
        for t, src in pairs:
            assert env._get_series_value(getattr(env, attr), t) == env0._get_series_value(getattr(env0, attr), src), (attr, t)
    from aquatox import classify
    slot, slot0 = (sc._nutrient_sv(s, classify.KIND_PHOSPHORUS).loadings.inflow for s in (sim, ref))
    for t, src in pairs:
        assert env._loading_slot_value(slot, t) == env0._loading_slot_value(slot0, src)
    assert env._strat_date_value(datetime(1994, 4, 5)) == env0._strat_date_value(datetime(1993, 4, 5))


def _synthetic_year(tmp_path, n=365):
    lines = ["[[year]]", 'label = "synthetic-1994"', "start = 1994-01-01", "base = 1993-01-01",
             "[year.series]",
             "temperature = [" + ", ".join(["7.5"] * n) + "]",
             "inflow = [" + ", ".join(["123456.0"] * n) + "]",
             '"Total Soluble P:inflow" = [' + ", ".join(["0.042"] * n) + "]"]
    p = tmp_path / "forcing_years.toml"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_years_file_adds_an_outside_year(tmp_path):
    from aquatox import classify
    path = _synthetic_year(tmp_path)
    ext = fc.read_years_file(path, datetime(1992, 1, 1))
    assert [y.label for y in ext] == ["synthetic-1994"]
    ref, sim = _sim(PYH), _sim(PYH)
    ys = _years()
    fc.check_external(ext, sim)
    fc.apply(sim, datetime(1992, 1, 1), [ext[0], ys[0]], ys)
    env, env0 = sim.env, ref.env
    t = datetime(1992, 8, 1)
    assert env._get_series_value(env.temp_epi_series, t) == 7.5
    assert env._get_series_value(env.inflow_series, t) == 123456.0
    slot = sc._nutrient_sv(sim, classify.KIND_PHOSPHORUS).loadings.inflow
    assert env._loading_slot_value(slot, t) == 0.042
    # what the year does not give comes from its base year, 1993
    assert env._get_series_value(env.light_series, t) == env0._get_series_value(env0.light_series, datetime(1993, 8, 1))
    # the second target year is the study's 1992 again
    assert env._get_series_value(env.inflow_series, datetime(1993, 8, 1)) == \
        env0._get_series_value(env0.inflow_series, datetime(1992, 8, 1))


@pytest.mark.parametrize("bad, message", [
    ("[[year]]\nstart = 1994-01-01\n[year.series]\ntemperature = [1.0]\n", "temperature has 1 values"),
    ("[[year]]\nstart = 1994-03-01\n[year.series]\ntemperature = []\n", "not on the study's start day"),
    ("[[year]]\nstart = 1994-01-01\n[year.series]\nsalinity = []\n", "unknown series 'salinity'"),
])
def test_years_file_messages(tmp_path, bad, message):
    p = tmp_path / "y.toml"
    p.write_text(bad)
    with pytest.raises(fc.ForcingError, match=None) as exc:
        fc.read_years_file(p, datetime(1992, 1, 1))
    assert message in str(exc.value)


def _digest(series):
    import sys
    import hashlib
    h = hashlib.sha256()
    for col in sorted(series.series):
        h.update(col.encode("utf-8") + b"\0")
        for d, v in sorted(series.series[col].items()):
            h.update(f"{d.isoformat()}={v!r};".encode("ascii"))
    return h.hexdigest()


@pytest.mark.parametrize("mode", ["aquatox", "corrected"])
def test_identity_scenario_is_bit_identical_to_a_plain_run(tmp_path, mode):
    from aquatox.regression import run_model_on_simulation
    p = _toml(tmp_path, f'mode = "{mode}"\nperiod = {{ start = 1992-01-01, end = 1992-04-30 }}\n'
                        '[[driver]]\nwhat = "P_load"\nmultiplier = [0.8, 1.0]\n'
                        '[[driver]]\nwhat = "level"\noffset = 0.0\n')
    s = sc.load(p)
    out = sc.execute(s, sc.RunSpec(s.reference_values()), keep_series=True)
    plain = Simulation.from_parsed(*Simulation.parse_scenario(str(ROOT / PYH))).set_mode(mode)
    ref = run_model_on_simulation(plain, start=datetime(1992, 1, 1), end=datetime(1992, 4, 30))
    assert _digest(out.series) == _digest(ref)
    assert out.provenance["mode"] == mode and out.provenance["sequence"] is None
    assert len(out.daily) == 121 and all(r["secchi_m"] for r in out.daily)


def test_a_resampled_run_is_reproducible_from_its_seed(tmp_path):
    p = _toml(tmp_path, 'period = { start = 1992-01-01, years = 3 }\n'
                        'forcing = { method = "resample_years", seed = 11, replicates = 2 }\n')
    s = sc.load(p)
    s.end, s.years = datetime(1992, 3, 31), None        # a short run of the first target year
    a = sc.execute(s, sc.RunSpec({}, replicate=1))
    b = sc.execute(s, sc.RunSpec({}, replicate=1))
    assert a.provenance["sequence"] == b.provenance["sequence"] and len(a.provenance["sequence"]) == 1
    assert a.daily == b.daily


# ---------------------------------------------------------------------------
# R1.3 Runner
# ---------------------------------------------------------------------------

import csv  # noqa: E402
import json  # noqa: E402


def _small_set(tmp_path, extra=""):
    kp = next(sv.params.name for sv in _sim(PYH).state_vars
              if type(sv).__name__ == "Plant" and sv.params is not None and sv.params.kp)
    (tmp_path / "sets.csv").write_text(f"set,plant:{kp}:kp\na,0.01\nb,0.05\n")
    return _toml(tmp_path, 'period = { start = 1992-01-01, end = 1992-02-29 }\n'
                           'parameter_sets = "sets.csv"\n[readiness]\ninitial_state = false\nbudget = false\n'
                           '[[driver]]\nwhat = "P_load"\nmultiplier = [0.8, 1.0]\n' + extra), kp


def test_runner_runs_caches_and_resumes(tmp_path):
    p, kp = _small_set(tmp_path)
    logs = []
    out = sc.run(p, tmp_path / "out", workers=2, log=logs.append)
    planned = json.loads((out / "plan.json").read_text())
    assert len(planned["runs"]) == 4                      # 2 multipliers x 2 parameter sets
    assert {r["role"] for r in planned["runs"]} == {"scenario", "reference"}
    keys = [r["key"] for r in planned["runs"]]
    assert len(set(keys)) == 4
    for k in keys:
        d = out / "runs" / k
        prov = json.loads((d / "provenance.json").read_text())
        assert prov["version"] and prov["mode"] == "aquatox" and len(prov["study_sha256"]) == 64
        assert prov["scenario_sha256"] and prov["wall_seconds"] > 0
        rows = list(csv.DictReader(open(d / "daily.csv")))
        assert len(rows) == 60 and set(sc.DAILY_COLUMNS) <= set(rows[0])
        summary = json.loads((d / "summary.json").read_text())
        assert summary[0]["annual"]["TP_mg_l"] > 0 and summary[0]["summer_days"] == 0
    # the parameter sets reached the runs
    sets = {r["parameter_set"][f"plant:{kp}:kp"] for r in planned["runs"]}
    assert sets == {0.01, 0.05}
    # a second call does nothing; a lost run is redone alone
    logs.clear()
    sc.run(p, out, workers=2, log=logs.append)
    assert logs[0].endswith("4 already done, 0 to run")
    import shutil
    shutil.rmtree(out / "runs" / keys[0])
    logs.clear()
    sc.run(p, out, workers=1, log=logs.append)
    assert logs[0].endswith("3 already done, 1 to run")


def test_reference_is_added_when_the_sweep_lacks_it(tmp_path):
    s = sc.load(_toml(tmp_path, '[readiness]\ninitial_state = true\n'
                                '[[driver]]\nwhat = "P_load"\nmultiplier = [0.5, 1.5]\n'))
    roles = [r.role for r in sc.plan(s)]
    assert roles.count("reference") == 1 and roles.count("scenario") == 2
    assert roles.count("init_low") == roles.count("init_high") == 1
    ref = next(r for r in sc.plan(s) if r.role == "reference")
    assert ref.spec.values == {"P_load": 1.0} and ref.spec.budget


def test_cli_refuses_more_than_16_workers(tmp_path, capsys):
    p, _ = _small_set(tmp_path)
    with pytest.raises(SystemExit):
        sc.main(["run", str(p), "--workers", "32"])
    assert "between 1 and 16" in capsys.readouterr().err


