"""Phase J, J3: curation checks (aquatox.curation)."""
import glob
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aquatox import curation as cu
from aquatox import objectives as ob
from aquatox.core import Simulation
from aquatox.regression import SeriesSet

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = os.path.join(os.environ.get("AQUATOX32_SRC", str(Path.home() / "Aquatox" / "aquatox32-src")),
                       "DATABASE", "AQUATOX.sdb")
LAKE_SEGMENTS = ["1-1", "1-2", "2", "3", "4", "5", "6-1", "6-2", "7"]


def _sim(path):
    return Simulation.from_parsed(*Simulation.parse_scenario(str(ROOT / path)))


# ---- each row of the recipe fires on the study it names --------------------


@pytest.mark.parametrize("study", cu.BUNDLED_STUDIES)
def test_the_report_runs_on_every_bundled_study(study):
    report = cu.curate(ROOT / study)
    assert set(report.outcomes) == set(cu.CHECKS)
    assert "plausible_range" not in report.fired()      # they define the range
    if study == "LakePyhajarviFinland.txt":
        assert report.fired() == ["fishing"]


# ---- the mass balance: a finding, not the "must pass" the recipe expects ----


def test_the_yearly_residual_is_against_the_years_load():
    sim = _sim("LakePyhajarviFinland.txt")
    days = [datetime(1992, 1, 1) + timedelta(days=i) for i in range(366)]
    load = {d: 10.0 * i for i, d in enumerate(days)}           # 3650 kg in the year
    mb = {d: 100.0 - 0.01 * i for i, d in enumerate(days)}      # -3.65 kg: 0.1 %
    series = {"N MB Test": mb, "N Tot. Mass": {d: 100.0 for d in days}, "N Tot. Load": load}
    assert cu.check_mass_balance(sim, _results(series), cu.CurationConfig(), strat=set()).status == cu.PASSES
    series["N MB Test"] = {d: 100.0 - 0.5 * i for i, d in enumerate(days)}   # 5 %
    bad = cu.check_mass_balance(sim, _results(series), cu.CurationConfig(), strat=set())
    assert bad.status == cu.FIRES and bad.findings[0].evidence["fraction"] == pytest.approx(0.05, rel=0.01)


def _results(series):
    return SeriesSet(series=series, units={}, source="synthetic", fmt="test")


def test_mass_balance_leaves_out_stratified_days_and_their_margin():
    sim = _sim("LakePyhajarviFinland.txt")
    days = [datetime(1992, 1, 1) + timedelta(days=i) for i in range(365)]
    strat = set(days[150:180])
    mb = {d: 100.0 for d in days}
    for d in days[148:183]:          # a stratified-spell artefact with a 2-day spill
        mb[d] = 50.0
    series = {"N MB Test": mb, "N Tot. Mass": {d: 100.0 for d in days}}
    ok = cu.check_mass_balance(sim, _results(series), cu.CurationConfig(), strat=strat)
    assert ok.status == cu.PASSES
    mb[days[300]] = 90.0
    bad = cu.check_mass_balance(sim, _results(series), cu.CurationConfig(), strat=strat)
    assert bad.status == cu.FIRES and bad.findings[0].evidence["max_drift"] == pytest.approx(0.1)


def test_stratified_days_follow_the_runs_rule():
    """the optional Finnish study 1992 stratifies 24.05-20.06 in the run (CLAUDE.md 5.54)."""
    days = sorted(d for d in cu.stratified_days(_sim("LakePyhajarviFinland.txt")) if d.year == 1992)
    assert days[0] == datetime(1992, 5, 24) and days[-1] == datetime(1992, 6, 20)


def test_competitive_exclusion_on_a_synthetic_run():
    sim = _sim("LakePyhajarviFinland.txt")
    days = [datetime(1992, 1, 1) + timedelta(days=i) for i in range(100)]
    names = ["Cyclotella nana", "Phyto Greens", "Phyt, Blue-Greens", "Dinoflagellate", "Cryptomonad"]
    series = {n: {d: 1e-7 for d in days} for n in names}
    series["Cryptomonad"] = {d: (1.0 if i < 85 else 1e-7) for i, d in enumerate(days)}
    out = cu.check_dominant_alga(sim, _results(series), cu.CurationConfig())
    assert out.status == cu.FIRES and out.findings[0].subject == "Cryptomonad"
    assert out.findings[0].evidence["median_share"] > 0.99
    # 95 % of the biomass is not exclusion: the others at 1e-2 of the leader
    series = {n: {d: 0.01 for d in days} for n in names}
    series["Cryptomonad"] = {d: 1.0 for d in days}
    assert cu.check_dominant_alga(sim, _results(series), cu.CurationConfig()).status == cu.PASSES


@pytest.mark.parametrize("field,nut", [("kp", "P"), ("kn", "N")])
def test_a_zero_half_saturation_constant_is_flagged(field, nut):
    sim = _sim("LakePyhajarviFinland.txt")
    alga = next(sv for sv in sim.state_vars if getattr(sv, "params", None) is not None
                and sv.params.name == "Phyto Greens")
    setattr(alga.params, field, 0.0)
    out = cu.check_plausible_range(sim, cu.CurationConfig())
    (f,) = [f for f in out.findings if f.subject == f"plant:Phyto Greens:{field}"]
    assert f"never limited by {nut}" in f.why and "exclude other algae" in f.why


def test_theil_sen_is_the_median_pairwise_slope():
    # six slopes of 1 and four large ones from the outlier: the median is 1
    assert cu.theil_sen([(0, 0.0), (1, 1.0), (2, 2.0), (3, 3.0), (4, 40.0)]) == pytest.approx(1.0)
    assert cu.theil_sen([(1, 5.0), (2, 4.0), (3, 3.5)]) == pytest.approx(-0.75)


# ---- the gate --------------------------------------------------------------

def test_calibration_refuses_to_start_until_every_firing_check_is_overridden():
    report = cu.curate(ROOT / "LakePyhajarviFinland.txt")
    with pytest.raises(cu.CurationRefused, match="fishing"):
        report.assert_ready()
    with pytest.raises(cu.CurationRefused, match="reason"):
        report.assert_ready({"fishing": " "})
    used = report.assert_ready({"fishing": "catch statistics not yet available", "water_balance": "n/a"})
    assert used == {"fishing": "catch statistics not yet available"}


def test_the_report_says_why():
    md = cu.curate(ROOT / "LakePyhajarviFinland.txt").to_markdown()
    assert "| fishing | fires | fishing present but negligible" in md
    assert "not evaluated" in md


# ---- the ranges table ------------------------------------------------------

def test_the_ranges_table_is_committed_and_read():
    ranges = cu.load_ranges()
    lo, hi, n = ranges[("plant", "p_max")]
    assert 0 < lo < hi and n > 60
    assert cu.widened(0.03, 3.0, 3.0) == (0.01, 9.0)


@pytest.mark.needs_file(LIBRARY)
def test_the_ranges_table_rebuilds_from_the_library(tmp_path):
    out = cu.build_ranges(LIBRARY, [ROOT / s for s in cu.BUNDLED_STUDIES], tmp_path / "r.csv")
    assert out.read_text(encoding="utf-8") == cu.RANGES_CSV.read_text(encoding="utf-8")


# ---- packet S1: refractory deposit feeding, created P, load response --------


def _copy_with(tmp_path, rel, pattern, value):
    import re
    data = (ROOT / rel).read_bytes()
    out = tmp_path / Path(rel).name
    out.write_bytes(re.sub(pattern, lambda m: m.group(1) + value, data))
    return out


def test_refractory_deposit_feeding_passes_without_diagenesis():
    out = cu.check_refractory_deposit_feeding(_sim("LakePyhajarviFinland.txt"), cu.CurationConfig())
    assert out.status == cu.PASSES and out.reason.startswith("diagenesis off")


def _p_slots(sim):
    from aquatox import classify
    from aquatox.nutrient_cycling import _find

    tsp = _find(sim.state_vars, classify.KIND_PHOSPHORUS)
    return ([s.multiplier * s.scale for s in tsp.loadings.slots()],
            [s.multiplier * s.scale for s in sim.env.detrital_input.load.slots()])


def test_load_scaling_scales_the_detrital_input_unless_p_is_given_as_total():
    for use_total_p in (False, True):
        sim = _sim("LakePyhajarviFinland.txt")     # gives TP_Inflow; the flag is set both ways
        next(sv for sv in sim.state_vars if sv.name == "Total Soluble P").use_total_p = use_total_p
        sol0, det0 = _p_slots(sim)
        assert set(det0) == {1.0}
        what = cu.scale_p_load(sim, 0.8)
        sol, det = _p_slots(sim)
        assert sol == pytest.approx([0.8 * x for x in sol0])
        if use_total_p:
            assert "left unchanged" in what and det == det0
        else:
            assert "detrital input" in what and det == pytest.approx([0.8] * len(det0))


def test_load_response_years_default_to_the_second_half_of_the_window():
    assert cu.default_eval_years((datetime(2011, 1, 1), datetime(2012, 12, 31))) == [2012]
    assert cu.default_eval_years((datetime(2020, 10, 15), datetime(2022, 10, 14))) == [2022]
    assert cu.default_eval_years((datetime(2011, 1, 1), datetime(2022, 12, 31))) == list(range(2017, 2023))
    assert cu.default_eval_years((datetime(2011, 1, 1), datetime(2011, 7, 1))) == []


def test_dynamic_checks_are_not_evaluated_unless_asked():
    report = cu.curate(ROOT / "LakePyhajarviFinland.txt")
    for c in cu.DYNAMIC_CHECKS:
        assert report.outcomes[c].status == cu.NOT_EVALUATED and "--dynamic" in report.outcomes[c].reason


def _dynamic(rel, a, b):
    fac = lambda: _sim(rel)
    return cu._created_p_checks(fac, cu.CurationConfig(), (a, b), [a.year])


def test_created_p_passes_and_first_summer_is_insensitive_on_finnish_study():
    out = _dynamic("LakePyhajarviFinland.txt", datetime(1992, 1, 1), datetime(1992, 9, 1))
    assert out["created_phosphorus"].status == cu.PASSES
    assert "0.0 %" in out["created_phosphorus"].reason
    lr = out["load_response"]
    assert lr.status == cu.FIRES and lr.findings[0].subject == "insensitive"
    assert lr.findings[0].evidence["chl_rel"] < 0 < lr.findings[0].evidence["chl_rel"] + 0.02
