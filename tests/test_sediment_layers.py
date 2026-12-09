"""Packet H6, chapter 6: the multi-layer sediment model on Lake Ontario
(CLAUDE.md 5.62), with the calculated pH (5.63) and toxicant carrier names
it needed to be comparable."""
from collections import Counter
from datetime import timedelta
from pathlib import Path

import pytest

from aquatox.core import Simulation

ROOT = Path(__file__).resolve().parent.parent
ONTARIO = ROOT / "Lake Ontario PCBs.txt"
REFERENCE = ROOT / "tests" / "references" / ONTARIO.name

needs_reference = pytest.mark.needs_file("tests/references/Lake Ontario PCBs.txt")


@pytest.fixture(scope="module")
def run():
    sim = Simulation.load_scenario(str(ONTARIO))
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=6))
    return dict(sim.output_results())


@pytest.fixture(scope="module")
def reference():
    from aquatox.regression import load_reference

    return load_reference(str(REFERENCE)).series


def test_ontario_bed_data_is_parsed():
    sim = Simulation.load_scenario(str(ONTARIO))
    model = sim.env.sed_layers
    layer = model.layers[0]
    assert layer.bed_depth_ic == pytest.approx(0.03)
    assert layer.frac_water == pytest.approx(0.613407708204087)
    assert model.l1_aim_density == pytest.approx(1.47106532236623e6)
    assert list(layer.upper_disp_coeff.values()) == [pytest.approx(1e-6)]
    assert model.densities[51] == pytest.approx(1.25)
    assert model.deposition_loads[47].const_load == 0.0


def test_state_names_are_unique_and_windows():
    """The first chemical's carriers used to take their carrier's name, so
    "Refrac. sed. detritus" (a PCB at 159 ug/kg) overwrote the detritus
    itself in the output (CLAUDE.md 5.62)."""
    sim = Simulation.load_scenario(str(ONTARIO))
    names = [sv.name for sv in sim.state_vars]
    duplicates = {n for n, c in Counter(names).items() if c > 1}
    assert duplicates == set()
    for name in ("Cohesives <63", "Non-Cohesives >250", "L1 Cohesives <63", "L1 Pore Water",
                 "L1 L DOM PoreW", "L1 R DOM PoreW", "T1R detr sed", "T16Lake Trout",
                 "L1 T1Pore Water"):
        assert name in names, name
    others = Simulation.load_scenario(str(ROOT / "LakePyhajarviFinland.txt"))
    assert others.env.sed_layers is None


@needs_reference
def test_calculated_ph_matches_windows_first_row(run, reference):
    """pH's NoUserLoad makes Windows compute it (TpHObj pHCalc); the port
    had it at the unused ConstLoad, 0, which slowed all decomposition
    ~150x through the pH correction."""
    day = min(run)
    assert run[day]["ph"] == pytest.approx(reference["pH"][day], abs=1e-4)


@needs_reference
def test_bed_follows_windows(run, reference):
    for day in sorted(run):
        for name in ("L1Bed Depth", "L1Density", "L1Poros"):
            assert run[day][name] == pytest.approx(reference[name][day], rel=2e-4), (name, day)
        assert run[day]["L1 Pore Water"] == pytest.approx(reference["L1 Pore Water"][day], rel=1e-6)
        assert run[day]["Refrac. sed. detritus"] == pytest.approx(reference["R detr sed"][day], rel=0.01)
        assert run[day]["Labile sed. detritus"] == pytest.approx(reference["L detr sed"][day], rel=0.01)


@needs_reference
def test_pore_water_dom_grows_at_windows_daily_rate(run, reference):
    """After the first step (which Windows takes as about half a day,
    CLAUDE.md 5.61), DOM in pore water gains what Windows' does."""
    days = sorted(run)
    for name in ("L1 L DOM PoreW", "L1 R DOM PoreW"):
        mine = run[days[3]][name] - run[days[2]][name]
        theirs = reference[name][days[3]] - reference[name][days[2]]
        assert mine == pytest.approx(theirs, rel=0.05), name


@pytest.mark.needs_file("tests/references/Onondaga Lake NY Sed Diagenesis.txt")
def test_inorganic_sediment_is_tss_less_phytoplankton_and_detritus():
    """TStates.InorgSedConc with TSS_Solids (Onondaga): Windows' Inorg. Sed.
    is its TSS less the phytoplankton and suspended particulate detritus.
    Compared on the days both hold TSS at 100 mg/L; the port's TSS pulse
    starts a day before Windows' (CLAUDE.md 5.64)."""
    from datetime import datetime

    from aquatox.regression import load_reference

    onondaga = ROOT / "Onondaga Lake NY Sed Diagenesis.txt"
    reference = load_reference(str(ROOT / "tests" / "references" / onondaga.name)).series
    sim = Simulation.load_scenario(str(onondaga))
    assert sim.env.tss_solids is True
    sim.run(time_start=datetime(1989, 1, 1), time_end=datetime(1989, 4, 3))
    out = dict(sim.output_results())
    for day in (datetime(1989, 4, 2), datetime(1989, 4, 3)):
        assert out[day]["tss_mg_l"] == pytest.approx(100.0)
        assert reference["TSS"][day] == pytest.approx(100.0)
        assert out[day]["Inorg. Sed."] < 100.0
        assert out[day]["Inorg. Sed."] == pytest.approx(reference["Inorg. Sed."][day], rel=0.01)


def test_jesup_inorganic_sediment_is_zero():
    """Jesup's TSS carries MultLdg 0 (CLAUDE.md 5.57), TSS_Solids FALSE."""
    from datetime import datetime

    sim = Simulation.load_scenario(str(ROOT / "Lake Jesup FL.txt"))
    assert sim.env.inorganic_sediment(datetime(1996, 6, 1), sim.state_vars) == 0.0


def test_detritus_and_algae_settle_with_the_beds_velocities():
    """With the sediment model particulate detritus settles at the layer-1
    cohesives' deposition velocity and resuspends at their erosion
    velocity, and algae sink with Decel from the cohesives' deposition and
    scour (TSuspendedDetr.Sedimentation/Resuspension, TPlant.Sedimentation;
    CLAUDE.md 5.81). Ontario's velocities and loads are all 0: nothing
    settles, as in Windows' Sediment columns."""
    from aquatox import detrital_formation as _df
    from aquatox import sediment_layers as _sl
    from aquatox.state import Detritus

    sim = Simulation.load_scenario(str(ONTARIO))
    env, svs = sim.env, sim.state_vars
    env.volume_sv = sim._find_water_volume()
    t0 = env.setup.first_day
    assert _sl.detritus_velocities(env.sed_layers, env, t0) == (0.0, 0.0)
    assert _sl.plant_decel(env.sed_layers, svs, env, t0) == 0.0
    for sv in svs:
        if isinstance(sv, Detritus) and sv.layer == "water" and sv.phase == "particulate":
            assert _df.sedimentation(sv, t0, 1.0, env, svs) == 0.0
            assert _df.resuspension(sv, t0, env, svs) == 0.0
