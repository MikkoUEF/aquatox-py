"""Phase J, J4: grouped Morris screening (aquatox.screening)."""
import math
from datetime import datetime
from pathlib import Path

import pytest

pytest.importorskip("SALib", reason="the calibration extra (SALib) is not installed")

from aquatox import objectives as ob
from aquatox import screening as sc

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = ROOT / "LakePyhajarviFinland.txt"


def _synthetic(v):
    x = [math.log(v[f"group:g{i}:p"]) for i in range(8)]
    return {"y": 10 * x[0] + 5 * x[1] + 2 * x[2] + 0.1 * x[3] + 0.01 * x[4] * x[5],
            "budget:only_g7": x[7] ** 2}


FACTORS = [sc.Factor(f"group:g{i}:p", f"g{i}") for i in range(8)]


def test_three_known_influential_inputs_rank_first_in_their_order():
    res = sc.screen(_synthetic, FACTORS, r=10, seed=3)
    assert res.ranking("y")[:3] == ["g0", "g1", "g2"]
    # a parameter that moves a budget but no score is visible too
    assert res.ranking("budget:only_g7")[0] == "g7"


def test_the_design_is_reproducible_by_its_seed_and_in_the_prior_range():
    a = sc.design(FACTORS, r=4, seed=11)
    b = sc.design(FACTORS, r=4, seed=11)
    assert a.rows == b.rows and len(a.rows) == 4 * (8 + 1)
    assert all(0.5 - 1e-12 <= m <= 2.0 + 1e-12 for row in a.rows for m in row)
    # one group moves per step along a trajectory
    for t in range(4):
        for j in range(1, 9):
            prev, row = a.rows[t * 9 + j - 1], a.rows[t * 9 + j]
            assert sum(x != y for x, y in zip(prev, row)) == 1


def test_grouped_factors_move_together():
    fs = [sc.Factor("group:a:p", "A"), sc.Factor("group:a:q", "A"), sc.Factor("group:b:p", "B")]
    d = sc.design(fs, r=3, seed=2)
    assert d.groups == ["A", "B"] and len(d.rows) == 3 * 3
    for t in range(3):
        for j in range(1, 3):
            prev, row = d.rows[t * 3 + j - 1], d.rows[t * 3 + j]
            moved = {f.group for f, x, y in zip(fs, prev, row) if x != y}
            assert len(moved) == 1


def test_class_4_keys_take_the_linked_segment():
    d = sc.design([sc.Factor("init:fish", "init:fish"), sc.Factor("group:fish.game_fish:c_max", "c")],
                  r=2, seed=1)
    v = d.vector_for(d.rows[0], segment="7")
    assert set(v) == {"init:7/fish", "group:fish.game_fish:c_max"}


def test_failed_runs_leave_their_trajectory_out_and_collapse_is_flagged():
    d = sc.design(FACTORS[:2], r=3, seed=5)
    outs = []
    for i, row in enumerate(d.rows):
        m0 = row[0]
        o = {"objective:TP": math.log(m0), "level_min:phytoplankton": 1e-9 if m0 > 1.9 else 0.5,
             "budget:dominant_alga": "A" if m0 < 1.0 else "B"}
        outs.append(o)
    outs[4] = {"failed": "boom"}                       # trajectory 1 (runs 3-5)
    res = sc.analyze(d, outs)
    assert res.left_out["objective:TP"] == 1
    assert res.table("objective:TP")[0].trajectories == 2
    assert res.failed_runs == [(4, "boom")]
    if any(r[0] > 1.9 for r in d.rows):
        assert "phytoplankton" in res.collapse.get("g0", []) or "phytoplankton" in res.base_collapse


def test_screen_study_refuses_without_its_curation():
    with pytest.raises(ValueError, match="curation"):
        sc.screen_study(FINNISH_STUDY, [])
    from aquatox.curation import CurationRefused, curate
    with pytest.raises(CurationRefused):
        sc.screen_study(FINNISH_STUDY, [], curation=curate(FINNISH_STUDY))


def test_default_factors_come_from_the_study():
    fs = sc.default_factors(FINNISH_STUDY)
    keys = {f.key for f in fs}
    assert "group:phytoplankton.diatoms:p_max" in keys and "init:fish" in keys
    assert "init:sediment_p" not in keys                 # no diagenesis bed in the optional Finnish study
    assert all(f.key == f.group for f in fs)


