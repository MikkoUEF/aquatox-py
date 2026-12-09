"""The budget of a linked run per segment (budget.SegmentBook): each
segment's own terms, the washin it receives booked as the solver adds it,
and the lake's budget from its segments."""
from datetime import timedelta

import pytest

from conftest import ROOT
from aquatox import budget as bd


@pytest.mark.needs_file("LakePyhajarviFinland.txt")
def test_a_single_segment_has_no_segment_book():
    from aquatox.core import Simulation
    sim = Simulation.load_scenario(str(ROOT / "LakePyhajarviFinland.txt")).set_mode("corrected")
    audit = bd.start()
    try:
        sim.run(time_end=sim.env.setup.first_day + timedelta(days=2))
    finally:
        bd.stop()
    out = audit.summary()
    assert "segments" not in out
    assert all(not k.split(":")[0].count("/") for k in out["clamp_by_state_kg"])
