"""Packet PP1: the agreement indicators and the post-processing module."""
import csv
import json
import math
import random
from datetime import datetime, timedelta

import pytest

from aquatox import objectives as ob
from aquatox import postprocess as pp
from aquatox.evaluator import SegmentOutput

AI = ob.agreement_indicators


# ---------------------------------------------------------------------------
# The indicators
# ---------------------------------------------------------------------------

def test_hand_computed_example():
    """O = 1..5, P = 2 2 4 3 6, worked by hand: sum (P-O)^2 = 4, Obar = 3,
    potential error sum = 9+4+1+1+25 = 40, the LS line P^ = 0.7 + 0.9 O,
    MSEs = 0.9/5, MSEu = 3.1/5, r = 9 / sqrt(10 x 11.2)."""
    r = AI([1, 2, 3, 4, 5], [2, 2, 4, 3, 6])
    assert r["n"] == 5
    assert r["ia"] == pytest.approx(0.9)
    assert r["rmse"] == pytest.approx(math.sqrt(0.8))
    assert r["rmses"] == pytest.approx(math.sqrt(0.18))
    assert r["rmseu"] == pytest.approx(math.sqrt(0.62))
    assert r["pse"] == pytest.approx(0.225)
    assert r["r2"] == pytest.approx(81 / 112)
    assert r["bias"] == pytest.approx(0.4)
    assert r["mae"] == pytest.approx(0.8)
    assert (r["a"], r["b"]) == pytest.approx((0.7, 0.9))
    assert (r["obs_mean"], r["mod_mean"]) == pytest.approx((3.0, 3.4))


@pytest.mark.parametrize("seed", range(20))
def test_self_checks_on_random_sets(seed):
    rng = random.Random(seed)
    n = rng.randint(3, 60)
    o = [rng.lognormvariate(0, 1) for _ in range(n)]
    p = [rng.uniform(0.2, 2.0) * v + rng.gauss(0, 0.3) for v in o]
    r = AI(o, p)
    assert r["rmse"] ** 2 == pytest.approx(r["rmses"] ** 2 + r["rmseu"] ** 2, rel=1e-9, abs=1e-12)
    assert 0.0 <= r["ia"] <= 1.0
    assert 0.0 <= r["pse"] <= 1.0
    assert 0.0 <= r["r2"] <= 1.0


def test_perfect_prediction():
    o = [0.01, 0.03, 0.02, 0.05, 0.04]
    r = AI(o, list(o))
    assert r["ia"] == 1.0 and r["r2"] == pytest.approx(1.0)
    for k in ("rmse", "rmses", "rmseu", "pse", "bias", "mae"):
        assert r[k] == pytest.approx(0.0, abs=1e-15)


def test_constant_mean_model_has_ia_zero():
    o = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]
    mean = sum(o) / len(o)
    assert AI(o, [mean] * len(o))["ia"] == pytest.approx(0.0, abs=1e-12)


def test_same_distribution_random_model_gives_d_near_039():
    """Independent P and O of one normal distribution: E d = 1 - 2/(2 + 4/pi)
    = 0.389."""
    rng = random.Random(1)
    o = [rng.gauss(10, 2) for _ in range(40000)]
    p = [rng.gauss(10, 2) for _ in range(40000)]
    assert AI(o, p)["ia"] == pytest.approx(1 - 2 / (2 + 4 / math.pi), abs=0.01)


def test_r2_is_the_squared_correlation_not_the_variance_ratio():
    """P = 1.4 O + noise: the variance ratio is ~2 or more, r^2 stays below 1."""
    rng = random.Random(2)
    o = [rng.gauss(0, 1) for _ in range(5000)]
    p = [1.4 * v + rng.gauss(0, 0.4) for v in o]
    r = AI(o, p)
    om = sum(o) / len(o)
    ratio = sum((x - om) ** 2 for x in p) / sum((x - om) ** 2 for x in o)
    assert ratio > 1.9
    assert r["r2"] == pytest.approx(1.96 / (1.96 + 0.16), abs=0.02)


def test_fewer_than_three_pairs_gives_no_indicators():
    r = AI([1.0, 2.0], [1.5, 2.5])
    assert r["n"] == 2
    assert all(math.isnan(r[k]) for k in ob.AGREEMENT_KEYS if k != "n")


def test_log_mode_uses_log10_and_the_floor():
    o = [1.0, 10.0, 100.0, 1000.0]
    r = AI(o, [10.0, 100.0, 1000.0, 10000.0], log=True)
    assert r["bias"] == pytest.approx(1.0)        # one decade too high
    assert r["rmse"] == pytest.approx(1.0)
    held = AI(o, [0.0, 10.0, 100.0, 1000.0], log=True, floor=1.0)
    assert held["ia"] == pytest.approx(1.0)
    assert math.isnan(AI([0.0, 1.0, 2.0], [1.0, 1.0, 1.0], log=True)["ia"])


def test_lecture_table_decomposition_is_plausible():
    """The lecture's five-model table (raw data not available): RMSE^2 =
    RMSEs^2 + RMSEu^2 to rounding, e.g. 15.38^2 = 236.5 vs 10.86^2 + 10.88^2 =
    236.3 -- a plausibility check of the decomposition only."""
    assert 15.38 ** 2 == pytest.approx(10.86 ** 2 + 10.88 ** 2, rel=2e-3)
    assert 10.86 ** 2 / 15.38 ** 2 == pytest.approx(0.50, abs=0.005)


# ---------------------------------------------------------------------------
# Climatology, skill score, bootstrap
# ---------------------------------------------------------------------------

def test_climatology_fills_and_flags_missing_months():
    dates = [datetime(2020, m, 15) for m in (5, 6, 7, 8, 9)]
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    clim, filled = pp.climatology(dates, values)
    assert filled == [1, 2, 3, 4, 10, 11, 12]
    assert clim(datetime(2021, 7, 15)) == pytest.approx(3.0)
    assert clim(datetime(2021, 7, 30)) == pytest.approx(3.0 + 15 / 31)
    assert clim(datetime(2021, 4, 15)) == pytest.approx(1.0)        # nearest month: May
    assert clim(datetime(2021, 1, 15)) == pytest.approx(3.0)        # Sep (5) and May (1) are 4 away


def test_skill_score_is_zero_for_the_climatology_itself():
    dates = [datetime(2020, 1, 1) + timedelta(days=17 * i) for i in range(40)]
    rng = random.Random(3)
    obs = [5 + 3 * math.sin(2 * math.pi * d.timetuple().tm_yday / 365) + rng.gauss(0, 1) for d in dates]
    clim, filled = pp.climatology(dates, obs)
    g = pp.Pairs("clim", "TN", None, "surface", dates, obs, [clim(d) for d in dates])
    per = pp.Period("whole period", dates[0], dates[-1])
    row = pp._row(g, "obs", per, *g.within(per), log=False, floor=0.0, clim=clim, filled=filled)
    assert row["ss"] == pytest.approx(0.0, abs=1e-12)
    assert row["ia"] == pytest.approx(row["clim_ia"])


def test_bootstrap_interval_narrows_as_n_grows_and_is_reproducible():
    rng = random.Random(4)

    def width(n):
        d = [datetime(2020, 1, 1) + timedelta(days=10 * i) for i in range(n)]
        o = [rng.gauss(5, 1) for _ in range(n)]
        p = [v + rng.gauss(0, 0.7) for v in o]
        b = pp.bootstrap(d, o, p, n_boot=500)
        assert b["method"] == "iid"
        assert pp.bootstrap(d, o, p, n_boot=500) == b
        return b["ia"][1] - b["ia"][0], b["rmse"][1] - b["rmse"][0]

    small, large = width(10), width(400)
    assert large[0] < small[0] / 2 and large[1] < small[1] / 2


def test_daily_pairs_get_the_moving_block_bootstrap():
    d = [datetime(2020, 1, 1) + timedelta(days=i) for i in range(100)]
    o = [math.sin(i / 10) + 2 for i in range(100)]
    b = pp.bootstrap(d, o, [v * 1.1 for v in o], n_boot=200)
    assert b["method"] == f"moving block {pp.BLOCK_DAYS}"


def test_ia_scale_labels():
    assert [pp.ia_label(x) for x in (0.3, 0.5, 0.65, 0.75, 0.85, 0.95)] == [
        "worse than random", "weak", "interpretable", "useful", "good", "very good"]


# ---------------------------------------------------------------------------
# Pairing and the whole comparison
# ---------------------------------------------------------------------------

def _source(label, days, f, hypo=None, thermocline=None):
    so = SegmentOutput()
    so.series = {ob.TARGET_COLUMNS[t]: {d: f(t, d) for d in days} for t in ("TP", "TN")}
    if hypo:
        so.hypolimnion = {ob.TARGET_COLUMNS[t]: {d: hypo(t, d) for d in days} for t in ("TP", "TN")}
    so.thermocline = thermocline or {}
    return pp.Source(label, {None: so}, "test")


def _obs(days, f, layer="epi", depth=None):
    return [ob.Observation(site="s", segment=None, target=t, layer=layer, depth=depth, date=d, value=f(t, d))
            for t in ("TP", "TN") for d in days]


DAYS = [datetime(2020, 1, 1) + timedelta(days=i) for i in range(730)]
SAMPLED = DAYS[10::20]


def _truth(t, d):
    base = 0.02 if t == "TP" else 0.5
    return base * (1.5 + math.sin(2 * math.pi * d.timetuple().tm_yday / 365))


def test_pairs_by_target_and_layer_and_periods():
    strat = {d: 8.0 for d in DAYS if 6 <= d.month <= 8}
    src = _source("port", DAYS, lambda t, d: 1.1 * _truth(t, d), hypo=lambda t, d: 3 * _truth(t, d),
                  thermocline=strat)
    obs = _obs(SAMPLED, _truth) + _obs([d for d in SAMPLED if 6 <= d.month <= 8],
                                       lambda t, d: 3 * _truth(t, d), layer="hypo", depth=20.0)
    groups, left = pp.pair(obs, src, ["TP", "TN"], layers="both")
    keys = [(g.target, g.layer) for g in groups]
    assert keys == [("TN", "surface"), ("TN", "hypolimnion"), ("TP", "surface"), ("TP", "hypolimnion")]
    hyp = [g for g in groups if g.layer == "hypolimnion"][0]
    assert hyp.obs == pytest.approx(hyp.mod)
    surf, _ = pp.pair(obs, src, ["TP"], layers="surface")
    assert [g.layer for g in surf] == ["surface"]
    periods = [pp.Period("fit", DAYS[0], datetime(2020, 12, 31)), pp.Period("validation", datetime(2021, 1, 1), DAYS[-1])]
    rows = pp.indicator_rows(surf, obs, periods, observed="obs")
    assert [r["period"] for r in rows] == ["fit", "validation"]
    assert rows[0]["b"] == pytest.approx(1.1)
    assert rows[0]["pse"] > 0.9               # a pure scale error is systematic


def test_n_below_three_in_a_period_is_reported_not_dropped():
    src = _source("port", DAYS, _truth)
    obs = _obs(SAMPLED[:15], _truth) + _obs([datetime(2021, 6, 1), datetime(2021, 7, 1)], _truth)
    groups, _ = pp.pair(obs, src, ["TP"])
    periods = [pp.Period("fit", DAYS[0], datetime(2020, 12, 31)), pp.Period("validation", datetime(2021, 1, 1), DAYS[-1])]
    rows = pp.indicator_rows(groups, obs, periods, observed="obs")
    val = rows[1]
    assert val["n"] == 2 and "n < 3" in val["note"] and math.isnan(val["ia"])


def test_loyo_rows_one_per_year():
    src = _source("port", DAYS, lambda t, d: 0.9 * _truth(t, d))
    obs = _obs(SAMPLED, _truth)
    groups, _ = pp.pair(obs, src, ["TP"])
    rows = pp.loyo_rows(groups, obs, observed="obs")
    assert [r["period"] for r in rows] == ["LOYO 2020", "LOYO 2021"]
    assert all(math.isfinite(r["ss"]) for r in rows)


def test_model_as_observed():
    a = _source("Windows", DAYS, _truth)
    b = _source("port", DAYS, lambda t, d: _truth(t, d) * 1.01)
    obs = pp.observations_from_source(a, ["TP"])
    comp = pp.compare([b], obs, observed="Windows", targets=["TP"], draw=False)
    (row,) = comp.rows
    assert row["n"] == len(DAYS) and row["bias"] > 0
    assert row["bootstrap"] == f"moving block {pp.BLOCK_DAYS}"


def test_compare_writes_tables_and_figures(tmp_path):
    pytest.importorskip("matplotlib")
    p1 = _source("port A", DAYS, lambda t, d: 1.2 * _truth(t, d))
    p2 = _source("port B", DAYS, lambda t, d: _truth(t, d) + (0.002 if t == "TP" else 0.05))
    obs = _obs(SAMPLED, _truth)
    periods = pp.periods_from((DAYS[0], datetime(2020, 12, 31)), (datetime(2021, 1, 1), DAYS[-1]))
    comp = pp.compare([p1, p2], obs, targets=["TP", "TN"], periods=periods, out_dir=tmp_path,
                      formats=("png", "svg"), log=True)
    assert len(comp.rows) == 2 * 2 * 2
    with open(tmp_path / "indicators.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    assert {r["predicted"] for r in rows} == {"port A", "port B"}
    assert all(r["scale"] == "log10" for r in rows)
    assert len(json.loads((tmp_path / "indicators.json").read_text())) == len(rows)
    names = sorted(p.name for p in comp.figures)
    assert "TP_study_surface_timeseries.png" in names and "TN_study_surface_scatter.svg" in names


def test_cli_with_a_run_csv(tmp_path):
    pytest.importorskip("matplotlib")
    run = tmp_path / "run.csv"
    with open(run, "w", newline="") as f:
        f.write("time;phosphorus_total_mg_l;nitrogen_total_mg_l\n")
        for d in DAYS:
            f.write(f"{d:%d.%m.%Y};{str(1.1 * _truth('TP', d)).replace('.', ',')};"
                    f"{str(_truth('TN', d)).replace('.', ',')}\n")
    hertta = tmp_path / "obs.csv"
    with open(hertta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Site", "date", "depth", "Value", "Unit", "Flag", "AnalyteCode"])
        for d in SAMPLED:
            w.writerow(["s", f"{d:%Y-%m-%d}", "1", 1000 * _truth("TP", d), "ug/l", "", "PTOT"])
    out = tmp_path / "pp"
    assert pp.main(["--model", str(run), "--obs", str(hertta), "--targets", "TP", "--fit", "2020-01-01",
                    "2020-12-31", "--val", "2021-01-01", "2021-12-30", "--out", str(out), "--formats", "png"]) == 0
    rows = list(csv.DictReader(open(out / "indicators.csv", encoding="utf-8"), delimiter=";"))
    assert [r["period"] for r in rows] == ["fit", "validation"]
    assert float(rows[0]["b"]) == pytest.approx(1.1, rel=1e-6)
    assert (out / "figures" / "TP_study_surface_timeseries.png").is_file()


def test_a_mislabelled_series_is_made_unusable_not_converted():
    obs = [ob.Observation(site="s", segment=None, target="TN", layer="epi", depth=None, date=d, value=v,
                          source="f.txt", series="f|Obs TN epi") for d, v in zip(SAMPLED, (320.0, 470.0, 800.0))]
    obs += [ob.Observation(site="s", segment=None, target="TN", layer="epi", depth=None, date=SAMPLED[0],
                           value=0.45, source="f.txt", series="f|Observed TN")]
    out, warnings = pp.check_plausibility(obs)
    assert [o.usable for o in out] == [False, False, False, True]
    assert [o.value for o in out] == [o.value for o in obs]
    assert len(warnings) == 1 and "Obs TN epi" in warnings[0]


def test_deep_samples_do_not_meet_a_source_without_layers():
    src = _source("Windows", DAYS, _truth)
    src.kind = "windows"
    obs = _obs(SAMPLED, _truth) + _obs(SAMPLED[:5], lambda t, d: 3 * _truth(t, d), layer="hypo", depth=20.0)
    groups, left = pp.pair(obs, src, ["TP"], layers="both")
    assert [(g.layer, len(g.obs)) for g in groups] == [("surface", len(SAMPLED))]
    assert sum("no hypolimnion" in why for _, why in left) == 5


def test_series_selection():
    obs = [ob.Observation(site="s", segment=None, target="TP", layer="epi", depth=None, date=SAMPLED[0], value=0.02,
                          source="f", series=f"f|{name}") for name in ("Observed TP", "Obs TP epi", "depthw. TP epi")]
    assert [o.series for o in pp.select_series(obs, r"^Observed")] == ["f|Observed TP"]


def test_several_sources_are_scored_on_the_same_samples():
    strat = {d: 8.0 for d in DAYS if 6 <= d.month <= 8}
    port = _source("port", DAYS, _truth, hypo=lambda t, d: 3 * _truth(t, d), thermocline=strat)
    port.kind = "port-run"
    win = _source("Windows", DAYS, _truth)
    win.kind = "windows"
    # deep samples all year: the port meets the mixed-season ones with its column series
    obs = _obs(SAMPLED, _truth) + _obs(SAMPLED, lambda t, d: 3 * _truth(t, d), layer="hypo", depth=20.0)
    comp = pp.compare([port, win], obs, targets=["TP"], layers="both", draw=False)
    surface = [r for r in comp.rows if r["layer"] == "surface"]
    assert [r["n"] for r in surface] == [len(SAMPLED)] * 2
    alone = pp.compare([port], obs, targets=["TP"], layers="both", draw=False)
    assert [r["n"] for r in alone.rows if r["layer"] == "surface"][0] > len(SAMPLED)


def test_same_day_duplicates_do_not_trigger_the_block_bootstrap():
    d = [datetime(2021, 3, 10)] * 2 + [datetime(2021, 9, 7)] * 3 + [datetime(2021, 5, 1), datetime(2021, 10, 1),
                                                                    datetime(2021, 6, 2)]
    o = [0.027, 0.026, 0.021, 0.020, 0.017, 0.032, 0.019, 0.025]
    b = pp.bootstrap(d, o, [x * 0.5 for x in o], n_boot=300)
    assert b["method"] == "iid"
    assert b["ia"][0] < b["ia"][1]


def test_climatology_indicators_are_reported_out_of_sample_only():
    dates = [datetime(2020, 1, 1) + timedelta(days=11 * i) for i in range(70)]
    rng = random.Random(5)
    obs = [5 + 3 * math.sin(2 * math.pi * d.timetuple().tm_yday / 365) + rng.gauss(0, 1) for d in dates]
    g = pp.Pairs("m", "TN", None, "surface", dates, obs, [x + 0.5 for x in obs])
    fit = pp.Period("fit", datetime(2020, 1, 1), datetime(2020, 12, 31))
    val = pp.Period("validation", datetime(2021, 1, 1), datetime(2022, 12, 31))
    rows = pp.indicator_rows([g], [], [fit, val], observed="obs", fit=fit)
    f, v = rows
    assert math.isnan(f["clim_ia"]) and math.isnan(f["ss"])
    assert "validation period only" in f["note"]
    assert math.isfinite(v["clim_ia"]) and math.isfinite(v["ss"])
