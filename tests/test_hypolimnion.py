"""The hypolimnion segment (aquatox.hypolimnion, CLAUDE.md 5.72):
Initiate_Stratification's split, Overturn's merge, the coupling terms and
the morphometry they use (AQUATOX 3.2 State.inc :561-580, :6582-6647,
:8007-8468)."""
import math
from datetime import datetime
from pathlib import Path

import pytest

from aquatox import hypolimnion as _hyp
from aquatox.core import Simulation
from aquatox.io_utils import ScenarioIO
from aquatox.state import is_areal, is_fish

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = ROOT / "LakePyhajarviFinland.txt"
T0 = datetime(1992, 5, 25)


def _split_simulation():
    sim = Simulation.load_scenario(str(FINNISH_STUDY))
    sim.env.volume_sv = sim._find_water_volume()
    sim.env.is_stratified = True
    before = {sv.name: sv.value for sv in sim.state_vars}
    _hyp.initiate(sim, T0)
    return sim, before


def test_thermocline_area_is_the_cross_section_at_the_mixing_depth():
    """ThermoclArea = SurfArea x (1 - AreaFrac(MaxEpiThick, ZMax)):
    AreaFrac is the share of the bottom above the depth."""
    env, _ = ScenarioIO.load_initial_conditions(str(FINNISH_STUDY))
    z = min(env.max_zmix, env.depth_max)
    assert env.thermocline_area() == pytest.approx(env.area * (1.0 - env.area_fraction(z)))


def test_the_split_keeps_every_variables_mass():
    sim, before = _split_simulation()
    env, hypo = sim.env, sim.hypo_env
    v_epi, v_hyp = env.epilimnion_volume(), env.hypolimnion_volume()
    by_name = {sv.name: sv for sv in sim.hypo_vars}
    assert env.split and hypo.segment == "hypo" and hypo.other is env
    assert sim._find_water_volume().name not in by_name
    benthic = env.epi_benthic_fraction()
    for epi in sim.state_vars:
        hyp = by_name.get(epi.name)
        if hyp is None:
            continue
        total = before[epi.name] * env.volume
        assert epi.value * v_epi + hyp.value * v_hyp == pytest.approx(total, rel=1e-12, abs=1e-12)
        if _hyp.is_floating(epi):
            assert hyp.value == 0.0
        elif is_areal(epi) and not is_fish(epi):
            assert epi.value * v_epi == pytest.approx(total * benthic, rel=1e-12, abs=1e-12)
        else:
            assert epi.value == hyp.value == before[epi.name]


def test_overturn_restores_the_mixed_state():
    sim, before = _split_simulation()
    _hyp.overturn(sim)
    assert not sim.env.split and sim.hypo_env is None and sim.hypo_vars == []
    for sv in sim.state_vars:
        assert sv.value == pytest.approx(before[sv.name], rel=1e-12, abs=1e-15)


def test_segments_carry_their_own_volume_flows_and_thickness():
    sim, _ = _split_simulation()
    env, hypo = sim.env, sim.hypo_env
    assert env.seg_volume() + hypo.seg_volume() == pytest.approx(env.volume)
    assert hypo.mean_thickness() == pytest.approx(hypo.seg_volume() / env.thermocline_area())
    assert env.seg_surface_area() + hypo.seg_surface_area() == pytest.approx(env.area)
    # the optional Finnish study routes inflow and discharge to the epilimnion (FtEpi).
    assert env.strat_inflow == env.strat_outflow == 0
    assert env.seg_flow_share(0) == 1.0 and hypo.seg_flow_share(0) == 0.0
    assert not hypo.receives_direct_loads() and env.receives_direct_loads()
    assert hypo.depth_top() == pytest.approx(min(env.max_zmix, env.depth_max))
    assert env.depth_top() == 0.0


def test_turbulent_diffusion_conserves_mass():
    sim, _ = _split_simulation()
    env, hypo = sim.env, sim.hypo_env
    env.vert_dispersion = 2.0
    phosphate = next(sv for sv in sim.hypo_vars if sv.name.startswith("Total Soluble P"))
    phosphate.value *= 0.5
    epi_p = next(sv for sv in sim.state_vars if sv.name == phosphate.name)
    epi_x, hyp_x = _hyp.exchange_rates(env, hypo, sim.state_vars, sim.hypo_vars)
    v_epi, v_hyp = env.epilimnion_volume(), env.hypolimnion_volume()
    bulk = env.vert_dispersion * env.thermocline_area() / env.depth_mean
    assert epi_x[epi_p.name] == pytest.approx(bulk / v_epi * (phosphate.value - epi_p.value))
    assert epi_x[epi_p.name] * v_epi == pytest.approx(-hyp_x[phosphate.name] * v_hyp, rel=1e-12)


def test_what_sinks_out_of_the_epilimnion_arrives_below():
    """SinkFromEp = SinkToHypo x SegVol[Epi] / SegVol[Hyp]."""
    sim, _ = _split_simulation()
    env, hypo = sim.env, sim.hypo_env
    env.vert_dispersion = 0.0
    detritus = next(sv for sv in sim.state_vars if _hyp.diffuses(sv) and "detr" in sv.name.lower())
    env.sink_to_hypo = {detritus.name: 0.01}
    _, hyp_x = _hyp.exchange_rates(env, hypo, sim.state_vars, sim.hypo_vars)
    assert hyp_x[detritus.name] * env.hypolimnion_volume() == pytest.approx(0.01 * env.epilimnion_volume())


def test_vertical_dispersion_short_retention():
    """CalcVertDispersion: 1.37e4 x Retention^-2.269 m2/d up to 180 d."""
    sim, _ = _split_simulation()
    env = sim.env
    discharge = env.volume / 50.0
    assert _hyp.vertical_dispersion(env, T0, discharge) == pytest.approx(1.37e4 * 50.0 ** -2.269)


ONONDAGA = ROOT / "Onondaga Lake NY Sed Diagenesis.txt"


def test_a_user_thermocline_depth_sets_max_epi_thick():
    """TStates.MaxEpiThick reads Z_Thermocline when the user entered it:
    Onondaga's gives Windows' own stratified epilimnion, 54647736.5 m3 on
    1.6.1989 (CLAUDE.md 5.77)."""
    sim = Simulation.load_scenario(str(ONONDAGA))
    env = sim.env
    assert env.z_thermocline is not None
    assert env.update_max_epi_thick(datetime(1989, 6, 1)) == pytest.approx(5.0)
    assert env.epilimnion_volume() == pytest.approx(54647736.5189704, rel=1e-9)
    env.z_thermocline = None
    assert env.update_max_epi_thick(datetime(1989, 6, 1)) == pytest.approx(env.max_zmix_fetch)


def test_a_deepening_thermocline_mixes_hypolimnion_water_into_the_epilimnion():
    sim, _ = _split_simulation()
    env = sim.env
    phos_epi = next(sv for sv in sim.state_vars if sv.name.startswith("Total Soluble P"))
    phos_hyp = next(sv for sv in sim.hypo_vars if sv.name == phos_epi.name)
    phos_epi.value, phos_hyp.value = 0.01, 0.05
    old_epi = env.epilimnion_volume()
    mass = 0.01 * old_epi + 0.05 * (env.volume - old_epi)
    env.max_zmix = env.max_zmix + 1.0
    _hyp.move_thermocline(sim, old_epi)
    new_epi = env.epilimnion_volume()
    assert phos_hyp.value == pytest.approx(0.05)
    assert phos_epi.value * new_epi + phos_hyp.value * (env.volume - new_epi) == pytest.approx(mass)
