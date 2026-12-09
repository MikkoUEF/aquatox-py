"""Linked studies in the calibration service: lake-wide and per-segment
keys, the segment-site table, pooled scoring, spin-up and the linked budget
in the evaluator, and runs whose worker died (rerun, not failed)."""
import json
import math
import os
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent

from aquatox import evaluator as ev  # noqa: E402
from aquatox import objectives as ob  # noqa: E402
from aquatox.calibration import spec as sp  # noqa: E402


# -- key forms -----------------------------------------------------------------

@pytest.mark.parametrize("key, wide", [
    ("site:k_sed", "site:*/k_sed"),
    ("diagenesis:H2", "diagenesis:*/H2"),
    ("remin:site:decay_max_refr", "remin:*:decay_max_refr"),
    ("init:sediment_p", "init:*/sediment_p"),
    ("site:2/k_sed", "site:2/k_sed"),                 # already one segment
    ("remin:6-1:decay_max_refr", "remin:6-1:decay_max_refr"),
    ("group:phytoplankton.*:p_max", "group:phytoplankton.*:p_max"),   # lake-wide anyway
    ("plant:Diatoms1: [Cyclotella nana]:p_max", "plant:Diatoms1: [Cyclotella nana]:p_max"),
])
def test_a_key_without_a_segment_means_every_segment(key, wide):
    assert sp.lake_wide_pattern(key) == wide


@pytest.mark.parametrize("key, seg, local", [
    ("site:6-1/k_sed", "6-1", "site:k_sed"),
    ("diagenesis:2/H2", "2", "diagenesis:H2"),
    ("remin:1-2:decay_max_refr", "1-2", "remin:site:decay_max_refr"),
    ("init:4/sediment_p", "4", "init:sediment_p"),
    ("group:fish.game_fish:k_resp", None, "group:fish.game_fish:k_resp"),
])
def test_segment_key_splits_the_segment_off(key, seg, local):
    assert sp.segment_key(key) == (seg, local)


def test_segment_sites_from_a_csv_or_a_table(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("segment;site\n1-2;Lake 375\n2;Lake 377\n2;Lake 377b\n", encoding="utf-8")
    problems = []
    here = lambda p: tmp_path / p
    assert sp._segment_sites("m.csv", here, problems) == {"1-2": ["Lake 375"], "2": ["Lake 377", "Lake 377b"]}
    assert sp._segment_sites({"4": "Lake 378", "5": ["Lake 25"]}, here, problems) == \
        {"4": ["Lake 378"], "5": ["Lake 25"]}
    assert not problems
    (tmp_path / "bad.csv").write_text("seg,station\nx,y\n")
    sp._segment_sites("bad.csv", here, problems)
    assert "needs the columns segment and site" in problems[0]


# -- scoring -------------------------------------------------------------------

def _output(tp, tn, days):
    series = {"phosphorus_total_mg_l": {d: tp for d in days}, "nitrogen_total_mg_l": {d: tn for d in days},
              "oxygen_mg_l": {d: 9.0 for d in days}, "chlorophyll_a_ug_l": {d: 5.0 for d in days}}
    return ev.SegmentOutput(series=series)


def _obs(site, target, d, v):
    return ob.Observation(site=site, segment=None, target=target, layer="surface", depth=None, date=d, value=v)


def _camp(pooling="normalised"):
    return SimpleNamespace(
        linked=True, targets=["TP", "TN"], layers="surface", season="full", pooling=pooling,
        fit=(datetime(2021, 1, 1), datetime(2021, 6, 30)), validation=(datetime(2021, 7, 1), datetime(2021, 12, 31)),
        segment_sites={"a": ["S1"], "b": ["S2"], "c": ["S3"]}, segment_objectives=False,
        constraints=[], created_p_max=0.01, viability_chla_min=None, run_window=None)


def test_linked_scores_pool_the_segments_by_n():
    from aquatox.calibration import engine
    days = [datetime(2021, 1, 1) + timedelta(days=i) for i in range(365)]
    fit_days = [datetime(2021, 3, 1), datetime(2021, 4, 1), datetime(2021, 5, 1)]
    res = ev.Result(status="ok", segments={"a": _output(0.02, 0.5, days), "b": _output(0.01, 0.4, days),
                                           "c": _output(0.03, 0.6, days)})
    res.budget = {"P": {"load_kg": 1000.0, "outflow_kg": 600.0, "created_kg": 0.0, "change_kg": -10.0,
                        "rk_residual_kg": 1.0, "terms_kg": {"washout: dissolved": -900.0, "washin: links": 300.0,
                                                            "burial: diagenesis L2": -410.0}},
                  "N": {"load_kg": 9000.0, "outflow_kg": 8000.0, "created_kg": 0.0, "change_kg": 0.0,
                        "rk_residual_kg": 0.0, "terms_kg": {}},
                  "segments": {}}
    obs = [_obs("S1", "TP", d, 0.02) for d in fit_days] + [_obs("S1", "TN", d, 0.5) for d in fit_days]
    obs += [_obs("S2", "TP", fit_days[0], 0.02), _obs("S2", "TN", fit_days[0], 0.5)]     # b: one pair each
    obs += [_obs("S3", "TP", datetime(2021, 8, 1), 0.03)]                                 # c: validation only
    out = {"status": "ok", "reason": "", "seconds": 1.0, "metrics": {}, "budget": {}, "violations": [],
           "solver": {}}
    s = engine.score_linked(_camp(), res, obs, out)
    m = s["metrics"]
    # a fits exactly; b's TP is half the observation: log error ln 2 on one pair
    assert m["fit:a/TP:rmse"] == pytest.approx(0.0, abs=1e-12)
    assert m["fit:b/TP:rmse"] == pytest.approx(math.log(2.0))
    assert m["fit:TP:rmse"] == pytest.approx((3 * 0.0 + 1 * math.log(2.0)) / 4)
    assert m["fit:TP:n"] == 4
    # TN normalised by the segment's observed mean: (0.4 - 0.5) / 0.5
    assert m["fit:TN:rmse"] == pytest.approx((3 * 0.0 + 1 * 0.2) / 4)
    assert "fit:c/TP:rmse" not in m and m["val:c/TP:rmse"] == pytest.approx(0.0, abs=1e-12)
    # the lake's budget: the outflow, not the gross washout; created 0
    assert s["budget"]["P:washout_kg"] == pytest.approx(600.0)
    assert s["budget"]["P:retention"] == pytest.approx(0.4)
    assert m["created_p_frac"] == 0.0 and not s["violations"]
    plain = engine.score_linked(_camp("plain"), res, obs, dict(out, metrics={}, violations=[]))
    assert plain["metrics"]["fit:TP:rmse"] == pytest.approx(math.sqrt(math.log(2.0) ** 2 / 4))


# -- workers that die ------------------------------------------------------------

def die_on_two(job):
    """A pool worker: dies (as a killed process) on the vector with init:fish = 2."""
    _, vec, _ = job
    if vec.values().get("init:fish") == 2.0:
        os._exit(9)
    return ev.Result(status="ok", vector=vec.values())


def test_a_dying_worker_does_not_take_healthy_runs_down_on_the_retry():
    """The retry runs each lost run alone: even when the first pool lost
    every run (as when one shares a pool with the dying one), the healthy
    runs end ok and only the dying one is failed."""
    from aquatox.calibration import engine
    camp = SimpleNamespace(study=Path("x.txt"), run_window=None, time_limit=1.0, step="file", mode="corrected",
                           layer1_solver="explicit", ice={}, spinup_years=0)
    vectors = [{"init:fish": 2.0}] + [{"init:fish": 10.0 + k} for k in range(7)]
    got = {}
    real = engine._run_pool
    try:        # the first pool loses every run, the worst case of the shared pool
        engine._run_pool = lambda jobs, indices, *a, **k: sorted(indices)
        engine.run_batch(camp, vectors, 2, lambda i, r: got.setdefault(i, []).append(r), lambda: False,
                         worker=die_on_two)
    finally:
        engine._run_pool = real
    assert sorted(got) == list(range(8)) and all(len(v) == 1 for v in got.values())
    assert not got[0][0].ok and got[0][0].reason.startswith(engine.WORKER_DIED)
    assert all(got[i][0].ok for i in range(1, 8))


def test_a_run_whose_worker_dies_is_retried_then_failed_once_and_the_rest_are_results():
    from aquatox.calibration import engine
    camp = SimpleNamespace(study=Path("x.txt"), run_window=None, time_limit=1.0, step="file", mode="corrected",
                           layer1_solver="explicit", ice={}, spinup_years=0)
    got = {}
    engine.run_batch(camp, [{"init:fish": 1.0}, {"init:fish": 2.0}, {"init:fish": 3.0}], 3,
                     lambda i, r: got.setdefault(i, []).append(r), lambda: False, worker=die_on_two)
    assert sorted(got) == [0, 1, 2]
    assert all(len(v) == 1 for v in got.values())          # booked once each
    assert got[0][0].ok and got[2][0].ok
    assert not got[1][0].ok and got[1][0].reason.startswith(engine.WORKER_DIED)
    assert not engine.lost_worker_row({"status": "crash", "reason": got[1][0].reason})


def test_rows_an_earlier_release_wrote_for_a_broken_pool_are_rerun():
    from aquatox.calibration import engine
    legacy = {"status": "crash", "reason": "worker: BrokenProcessPool: A process in the process pool was "
                                           "terminated abruptly while the future was running or pending."}
    assert engine.lost_worker_row(legacy)
    assert not engine.lost_worker_row({"status": "crash", "reason": "FloatingPointError: nan"})
    assert not engine.lost_worker_row({"status": "ok", "reason": legacy["reason"]})


# -- the evaluator ---------------------------------------------------------------


@pytest.mark.parametrize("name", ["linked_morris.toml", "linked_nsga2.toml"])
def test_the_linked_examples_follow_the_schema(name):
    raw = sp.load(ROOT / "docs" / "calibration" / "examples" / name)
    # a whole node's workers are the batch runner's (it raises the service's 32)
    assert sp._schema_problems(dict(raw, workers=min(raw.get("workers", 32), 32))) == []
    assert raw["algorithm"]["evaluations"] >= 1 + (
        raw["algorithm"]["r"] * (len(raw["parameter"]) + 1) if raw["algorithm"]["name"] == "morris"
        else raw["algorithm"]["pop_size"] * raw["algorithm"]["generations"])
