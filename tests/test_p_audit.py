"""Packet H12: the pool-by-pool P audit (aquatox.p_audit). Diagnosis only."""
from datetime import datetime
from pathlib import Path

import pytest

from aquatox import p_audit
from aquatox.core import Simulation

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = "LakePyhajarviFinland.txt"


def _run(path, start, end, audit=True):
    sim = Simulation.from_parsed(*Simulation.parse_scenario(str(ROOT / path)))
    a = p_audit.start() if audit else None
    try:
        sim.run(time_start=start, time_end=end)
    finally:
        p_audit.stop()
    return sim, a


def test_audit_changes_no_result():
    start, end = datetime(1992, 1, 1), datetime(1992, 1, 11)
    plain, _ = _run(FINNISH_STUDY, start, end, audit=False)
    audited, _ = _run(FINNISH_STUDY, start, end)
    assert [sv.value for sv in audited.state_vars] == [sv.value for sv in plain.state_vars]


def test_finnish_study_budget_closes_without_a_clamp():
    _, a = _run(FINNISH_STUDY, datetime(1992, 1, 1), datetime(1992, 2, 1))
    s = a.summary()
    cat = s["categories_kg"]
    dm = a.days[-1]["mass_end"] - a.days[0]["mass_start"]
    assert sum(cat.values()) == pytest.approx(dm, rel=1e-9)
    measured, from_stages = s["rk_check_kg"]
    assert from_stages == pytest.approx(measured, rel=1e-9)
    load = sum(v for k, v in s["external_kg"].items() if k.startswith("load"))
    assert abs(cat["rk_residual"]) < 1e-4 * load
    assert cat.get("clamp", 0.0) == 0.0


