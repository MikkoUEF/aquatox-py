"""Phase J, J2: observations and the calibration objectives
(aquatox.objectives)."""
import csv
import math
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aquatox import objectives as ob
from aquatox.evaluator import SegmentOutput

ROOT = Path(__file__).resolve().parent.parent

D0 = datetime(2021, 1, 1)


def _obs(target, day, value, layer="epi", depth=None, site="s", series=None):
    return ob.Observation(site=site, segment=None, target=target, layer=layer, depth=depth,
                          date=D0 + timedelta(days=day), value=value,
                          series=series or f"{site}|{layer}|{depth}")


def _output_equal_to(observations, *, stratified_days=(), thermocline=10.0):
    """A model output whose value on every observed day and layer is the
    observation itself."""
    out = SegmentOutput()
    for d in stratified_days:
        out.thermocline[D0 + timedelta(days=d)] = thermocline
    for o in observations:
        col = ob.TARGET_COLUMNS[o.target]
        where = ob._layer_for(o, o.date in out.thermocline, out.thermocline.get(o.date))
        part = out.hypolimnion if where == "hypo" else out.series
        part.setdefault(col, {})[o.date] = o.value
    return out


def _table():
    """One observation per target, day and layer, a year of them."""
    rows = []
    for day in range(0, 365, 14):
        rows.append(_obs("TN", day, 0.5 + 0.1 * math.sin(day)))
        rows.append(_obs("TP", day, 0.02 + 0.005 * math.cos(day)))
        rows.append(_obs("O2", day, 10.0 + math.sin(day / 30.0)))
        rows.append(_obs("Chl-a", day, 5.0 + 3.0 * math.sin(day / 50.0) ** 2))
        if day in STRATIFIED:       # while mixed a deep sample meets the column too
            rows.append(_obs("O2", day, 7.0, layer="hypo", depth=20.0))
            rows.append(_obs("TP", day, 0.03, layer="deep", depth=18.0, site="t"))
    return rows


STRATIFIED = range(150, 250)

CONFIGS = [
    ob.ObjectiveConfig(season=s, point_weighting=w, layers=l)
    for s in ("full", "growing", "per_season")
    for w in ("per_point", "per_variable_mean")
    for l in ("surface", "surface_and_hypolimnion")
]


# ---- done when: model = observations scores 0 for every option -------------

@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"{c.season}-{c.point_weighting}-{c.layers}")
def test_model_equal_to_the_observations_scores_zero(cfg):
    table = _table()
    out = _output_equal_to(table, stratified_days=STRATIFIED)
    res = ob.objectives(table, out, cfg)
    for target, ts in res.targets.items():
        assert ts.status == ob.SCORED, (target, ts.reason)
        assert ts.value == 0.0
        for season, st in ts.seasons.items():
            assert st.status == ob.SCORED and st.value == 0.0, (target, season)


# ---- each option ---------------------------------------------------------

def test_log_scale_for_tp_and_chlorophyll_linear_for_tn_and_o2():
    table = [_obs("TP", 1, 0.02), _obs("Chl-a", 1, 4.0), _obs("TN", 1, 0.5), _obs("O2", 1, 10.0)]
    out = _output_equal_to(table)
    for col, factor in (("phosphorus_total_mg_l", 2.0), ("chlorophyll_a_ug_l", 2.0)):
        out.series[col] = {t: v * factor for t, v in out.series[col].items()}
    out.series["nitrogen_total_mg_l"] = {t: v + 0.1 for t, v in out.series["nitrogen_total_mg_l"].items()}
    out.series["oxygen_mg_l"] = {t: v - 1.0 for t, v in out.series["oxygen_mg_l"].items()}
    res = ob.objectives(table, out)
    assert res.targets["TP"].value == pytest.approx(math.log(2.0))
    assert res.targets["Chl-a"].value == pytest.approx(math.log(2.0))
    assert res.targets["TN"].value == pytest.approx(0.1)
    assert res.targets["O2"].value == pytest.approx(1.0)


def test_growing_season_uses_only_its_months():
    table = [_obs("O2", 10, 12.0), _obs("O2", 180, 9.0)]          # January, June/July
    out = _output_equal_to(table)
    out.series["oxygen_mg_l"][D0 + timedelta(days=10)] = 20.0       # winter wrong by 8
    full = ob.objectives(table, out, ob.ObjectiveConfig(season="full"))
    growing = ob.objectives(table, out, ob.ObjectiveConfig(season="growing"))
    assert full.targets["O2"].value == pytest.approx(math.sqrt(64 / 2))
    assert growing.targets["O2"].value == 0.0 and growing.targets["O2"].n == 1


def test_per_season_splits_by_meteorological_season():
    table = [_obs("O2", d, 10.0) for d in (10, 100, 180, 280)]      # Jan, Apr, Jun, Oct
    out = _output_equal_to(table)
    out.series["oxygen_mg_l"][D0 + timedelta(days=180)] = 13.0
    res = ob.objectives(table, out, ob.ObjectiveConfig(season="per_season"))
    seasons = res.targets["O2"].seasons
    assert seasons["summer"].value == pytest.approx(3.0)
    assert seasons["winter"].value == seasons["spring"].value == seasons["autumn"].value == 0.0
    assert res.targets["O2"].value == pytest.approx(math.sqrt(9 / 4))


def test_per_variable_mean_weighs_each_observed_series_the_same():
    # series a: ten points, all right; series b: one point, wrong by 1
    table = [_obs("TN", d, 1.0, site="a") for d in range(10)] + [_obs("TN", 20, 1.0, site="b")]
    out = _output_equal_to(table)
    out.series["nitrogen_total_mg_l"][D0 + timedelta(days=20)] = 2.0
    per_point = ob.objectives(table, out, ob.ObjectiveConfig(point_weighting="per_point"))
    per_var = ob.objectives(table, out, ob.ObjectiveConfig(point_weighting="per_variable_mean"))
    assert per_point.targets["TN"].value == pytest.approx(math.sqrt(1 / 11))
    assert per_var.targets["TN"].value == pytest.approx(math.sqrt(0.5))


def test_layers_surface_leaves_deep_samples_out():
    table = [_obs("O2", 200, 9.0), _obs("O2", 200, 5.0, layer="hypo", depth=20.0)]
    out = _output_equal_to(table, stratified_days=[200])
    surface = ob.objectives(table, out, ob.ObjectiveConfig(layers="surface"))
    both = ob.objectives(table, out, ob.ObjectiveConfig(layers="surface_and_hypolimnion"))
    assert surface.targets["O2"].n == 1 and both.targets["O2"].n == 2


def test_depth_is_matched_to_the_layer_by_the_days_thermocline():
    """While stratified a sample above MaxEpiThick meets the epilimnion, below
    it the hypolimnion; while mixed every sample meets the whole column."""
    out = SegmentOutput()
    day = D0 + timedelta(days=200)
    mixed_day = D0 + timedelta(days=20)
    out.thermocline[day] = 6.0
    out.series["oxygen_mg_l"] = {day: 9.0, mixed_day: 11.0}
    out.hypolimnion["oxygen_mg_l"] = {day: 4.0}
    table = [
        _obs("O2", 200, 1.0, layer="mid", depth=5.0),       # above 6 m -> epi
        _obs("O2", 200, 1.0, layer="mid", depth=7.0),       # below -> hypo
        _obs("O2", 20, 1.0, layer="deep", depth=20.0),      # mixed -> column
        _obs("O2", 200, 1.0, layer="mid", depth=None),      # unknown depth, stratified
    ]
    matches, left = ob.match(table, out, layers="surface_and_hypolimnion")
    assert [(m.model_layer, m.model) for m in matches] == [("epi", 9.0), ("hypo", 4.0), ("column", 11.0)]
    assert left == [(table[3], "depth unknown while stratified")]


def test_excluding_a_target_shows_in_the_result():
    table = _table()
    out = _output_equal_to(table)
    reason = "GoldSim inflow N rises 1.13 -> 1.48 mg/L while the lake's TN falls"
    res = ob.objectives(table, out, ob.ObjectiveConfig(exclude={"TN": reason}))
    assert res.targets["TN"].status == ob.EXCLUDED
    assert res.targets["TN"].score == ob.EXCLUDED and res.targets["TN"].reason == reason
    assert res.excluded == {"TN": reason}
    assert res.targets["TP"].status == ob.SCORED
    with pytest.raises(ValueError):
        ob.ObjectiveConfig(exclude={"pH": "no"})


def test_bad_options_are_refused():
    for kw in ({"season": "summer"}, {"point_weighting": "x"}, {"layers": "hypo"}):
        with pytest.raises(ValueError):
            ob.ObjectiveConfig(**kw)


def test_no_matched_observation_is_not_compared():
    table = [_obs("O2", 1, 10.0)]
    out = SegmentOutput()
    out.series["oxygen_mg_l"] = {D0 + timedelta(days=5): 10.0}      # another day
    res = ob.objectives(table, out)
    assert res.targets["O2"].score == ob.NOT_COMPARED
    assert res.targets["TN"].score == ob.NOT_COMPARED
    assert res.targets["TN"].reason == "no observation matched"


def test_scalarise_is_the_concentrated_likelihood():
    table = [_obs("TN", d, 1.0) for d in range(4)] + [_obs("O2", d, 10.0) for d in range(2)]
    out = _output_equal_to(table)
    out.series["nitrogen_total_mg_l"] = {t: 1.5 for t in out.series["nitrogen_total_mg_l"]}
    out.series["oxygen_mg_l"] = {t: 12.0 for t in out.series["oxygen_mg_l"]}
    res = ob.objectives(table, out)
    assert ob.scalarise(res) == pytest.approx(4 * math.log(0.25) + 2 * math.log(4.0))
    norm = ob.normalised_residuals(res)
    assert sum(r * r for r in norm) == pytest.approx(6.0)
    zero = ob.objectives(table, _output_equal_to(table))
    with pytest.raises(ValueError, match="unbounded"):
        ob.scalarise(zero)


# ---- the loaders on the real tables ---------------------------------------


