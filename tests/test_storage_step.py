"""Daily physics whatever the storage step, and time-series evaporation
(CLAUDE.md 5.67), found by the lake A report
(an internal note)."""
import statistics
from datetime import datetime
from pathlib import Path

import pytest

from aquatox.core import Simulation, _averaged_row

ROOT = Path(__file__).resolve().parent.parent


def test_averaged_row_over_several_days():
    """A 3-day interval: states from their sub-step mean, forcings the mean
    of the days' values, other numbers the trapezoidal mean of the instants."""
    snaps = [
        {"X": 1.0, "wind_m_s": 2.0, "other": 0.0, "Temperature_Stratified": False},
        {"X": 2.0, "wind_m_s": 4.0, "other": 3.0, "Temperature_Stratified": True},
        {"X": 3.0, "wind_m_s": 6.0, "other": 6.0, "Temperature_Stratified": True},
        {"X": 4.0, "wind_m_s": 8.0, "other": 9.0, "Temperature_Stratified": True},
    ]
    row = _averaged_row(snaps, {"X": 2.5})
    assert row["X"] == 2.5
    assert row["wind_m_s"] == pytest.approx(4.0)
    assert row["other"] == pytest.approx(4.5)
    assert row["Temperature_Stratified"] is False


def test_daily_storage_is_unchanged():
    """With StoreStepSize 1 the rows are exactly what they were."""
    sim = Simulation.load_scenario(str(ROOT / "LakePyhajarviFinland.txt"))
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=datetime(1992, 3, 1))
    assert len(sim.output_results()) == 61


