"""Packet H6, chapter 7: the sediment diagenesis model wired into the run
and validated against Onondaga's Windows reference (CLAUDE.md 5.61)."""
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aquatox import diagenesis as _diagenesis
from aquatox.core import Simulation

ROOT = Path(__file__).resolve().parent.parent
ONONDAGA = ROOT / "Onondaga Lake NY Sed Diagenesis.txt"
REFERENCE = ROOT / "tests" / "references" / ONONDAGA.name

needs_reference = pytest.mark.needs_file("tests/references/Onondaga Lake NY Sed Diagenesis.txt")


@pytest.fixture(scope="module")
def reference():
    from aquatox.regression import load_reference

    return load_reference(str(REFERENCE)).series


def _run(days):
    sim = Simulation.load_scenario(str(ONONDAGA))
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=days))
    return dict(sim.output_results())


def test_onondaga_carries_the_21_diagenesis_states_by_objid():
    """The file writes them "Undisplayed"; ObjID 1062-1070 and the layer
    identify them (docs/recipe_phase_H.md H6), named as Windows reports."""
    sim = Simulation.load_scenario(str(ONONDAGA))
    names = [sv.name for sv in sim.state_vars if sv.structure.kind == "diagenesis"]
    assert len(names) == 21
    assert {"L1 Ammonia", "L2 POC_G1", "L2 PON_G3", "L2 Biogenic_Silica", "L2 Methane"} <= set(names)
    model = sim.env.diagenesis
    assert model.steady_state is True
    assert model.p("H2") == pytest.approx(0.1)
    assert model.p("w2") == pytest.approx(3e-5)


def test_other_studies_have_no_diagenesis():
    sim = Simulation.load_scenario(str(ROOT / "LakePyhajarviFinland.txt"))
    assert sim.env.diagenesis is None


@needs_reference
def test_first_row_carries_the_steady_state_layer_1(reference):
    """Windows' first row already holds CalculateSOD's steady-state layer 1
    (L1 Ammonia 18.97 from an initial condition of 100)."""
    out = _run(0)
    day = min(out)
    for name in ("L1 Ammonia", "L1 NO3", "L1 PO4"):
        assert out[day][name] == pytest.approx(reference[name][day], rel=1e-3)


@needs_reference
def test_first_days_follow_windows(reference):
    """Days 7-11 within 2-5 %."""
    out = _run(10)
    for day in sorted(out)[6:]:
        for name in ("L1 Ammonia", "L1 PO4", "L2 PO4", "L2 POC_G1", "L2 PON_G2", "SOD"):
            assert out[day][name] == pytest.approx(reference[name][day], rel=0.02), name
        for name in ("Ammonia Diag. Flux", "P Diag. Flux", "POC Deposition", "PON Deposition"):
            assert out[day][name] == pytest.approx(reference[name][day], rel=0.05), name
        assert out[day]["DepFeeder1: [Tubifex tubifex]"] == pytest.approx(
            reference["Tubifex tubifex"][day], rel=0.03
        )


@needs_reference
def test_averaged_rows_follow_windows_from_the_second_day(reference):
    """With AverageOutput a row is the interval's mean (CLAUDE.md 5.65):
    Windows' second row moved every state about half a day's change, which
    the port's instantaneous rows could not show (L2 NO3 49.6 against
    71.9). Now the layer-2 states match from the first interval on."""
    out = _run(10)
    for day in sorted(out)[1:]:
        for name in ("L2 Ammonia", "L2 NO3", "L2 PO4", "L2 POC_G1"):
            assert out[day][name] == pytest.approx(reference[name][day], rel=0.02), (name, day)


@needs_reference
def test_tubifex_feeds_on_the_bed_to_windows_carrying_capacity(reference):
    """Tubifex eats only sedimented labile detritus, which with diagenesis
    is Diagenesis_Detr; before this packet it had no food and vanished.
    In the mixed winter both reach the same 51.7 g/m2."""
    sim = Simulation.load_scenario(str(ONONDAGA))
    sim.run(time_start=datetime(1989, 1, 1), time_end=datetime(1989, 12, 27))
    out = dict(sim.output_results())
    day = datetime(1989, 12, 27)
    assert out[day]["DepFeeder1: [Tubifex tubifex]"] == pytest.approx(
        reference["Tubifex tubifex"][day], rel=0.01
    )


def test_methane_stays_at_its_initial_value():
    """TMethane.Derivative's terms cancel exactly (Windows: 0.1 all run)."""
    out = _run(5)
    assert all(row["L2 Methane"] == pytest.approx(0.1) for row in out.values())


def test_state_names():
    assert _diagenesis.state_name(38, 2) == "L2 POC_G1"
    assert _diagenesis.state_name(33, 2) == "L2 Biogenic_Silica"
    assert _diagenesis.state_name(20, 1) == "L1 Ammonia"
