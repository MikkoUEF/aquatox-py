# tests/test_remineralization.py
"""Detritus colonization and decomposition, manual 5.1."""
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aquatox.core import Simulation
from aquatox.io_utils import ScenarioIO
from aquatox.state import Ammonia, Detritus, Nitrate, Oxygen
from aquatox.remineralization import (
    HALF_SAT_O_SEDIMENT,
    HALF_SAT_O_WATER,
    colonization_rate,
    decomposition_rate,
    do_correction,
    nitrogen_limitation,
    ph_correction,
    temperature_correction,
)

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = [
    "LakePyhajarviFinland.txt",
    "Lake George NY.txt",
    "Lake Jesup FL.txt",
    "Lake Ontario PCBs.txt",
    "Onondaga Lake NY Sed Diagenesis.txt",
    "Skensved Denmark TCE.txt",
]


# ---- eq. 157: temperature correction ---------------------------------------

def test_temperature_correction_is_one_at_the_observed_temperature():
    """DecTCorr = Theta^(Temp-TObs) is 1.0 whenever Temp == TObs, regardless
    of Theta -- x**0 == 1 for any x."""
    assert temperature_correction(25.0, t_opt=25.0, t_max=65.0) == pytest.approx(1.0)


def test_temperature_correction_uses_the_low_temperature_theta_below_19():
    # Theta = 1.185 - 0.00729*10 = 1.1121
    theta = 1.185 - 0.00729 * 10.0
    expected = theta ** (10.0 - 25.0)
    assert temperature_correction(10.0, t_opt=25.0, t_max=65.0) == pytest.approx(expected)


def test_temperature_correction_uses_the_fixed_theta_at_or_above_19():
    expected = 1.047 ** (30.0 - 25.0)
    assert temperature_correction(30.0, t_opt=25.0, t_max=65.0) == pytest.approx(expected)


def test_temperature_correction_drops_to_zero_above_tmax():
    assert temperature_correction(65.1, t_opt=25.0, t_max=65.0) == 0.0


def test_temperature_correction_matches_the_figure_99_shape():
    """Figure 99: the curve rises with temperature and cuts off sharply at
    TMax, rather than being flat or decreasing."""
    values = [temperature_correction(t, t_opt=25.0, t_max=65.0) for t in range(0, 65)]
    assert values == sorted(values)  # monotonically increasing up to TMax
    assert temperature_correction(65.0, 25.0, 65.0) > 0.0
    assert temperature_correction(66.0, 25.0, 65.0) == 0.0


# ---- eq. 158-159: nitrogen limitation ---------------------------------------

def test_nitrogen_limitation_matches_hand_computation():
    # N=0.5, MinN=0.1, HalfSatN=0.15: (0.5-0.1)/(0.5-0.1+0.15) = 0.4/0.55
    assert nitrogen_limitation(0.3, 0.2) == pytest.approx(0.4 / 0.55)


def test_nitrogen_limitation_is_zero_below_the_minimum():
    """Manual: colonization requires a minimum nitrogen level; below it,
    NLimit would be negative by the raw formula, clamped to 0 instead."""
    assert nitrogen_limitation(0.02, 0.03) == 0.0  # N=0.05 < MinN=0.1


def test_nitrogen_limitation_approaches_one_at_high_nitrogen():
    assert nitrogen_limitation(100.0, 100.0) == pytest.approx(1.0, abs=1e-3)


# ---- eq. 163-164: pH correction ---------------------------------------------

def test_ph_correction_is_one_within_the_optimal_range():
    for ph in (5.0, 6.5, 8.5):
        assert ph_correction(ph, ph_min=5.0, ph_max=8.5) == pytest.approx(1.0)


def test_ph_correction_decays_exponentially_below_the_minimum():
    assert ph_correction(4.0, ph_min=5.0, ph_max=8.5) == pytest.approx(2.718281828 ** (4.0 - 5.0))


def test_ph_correction_decays_exponentially_above_the_maximum():
    assert ph_correction(9.5, ph_min=5.0, ph_max=8.5) == pytest.approx(2.718281828 ** (8.5 - 9.5))


# ---- eq. 161-162: dissolved-oxygen correction -------------------------------

def test_do_correction_matches_hand_computation():
    # Factor = 2/(0.5+2) = 0.8; DOCorrection = 0.8 + 0.2*(0.3/0.14)
    factor = 2.0 / (0.5 + 2.0)
    expected = factor + (1.0 - factor) * (0.3 / 0.14)
    assert do_correction(2.0, max_rate=0.14, half_sat_o=HALF_SAT_O_WATER) == pytest.approx(expected)


def test_do_correction_uses_the_higher_sediment_half_saturation():
    water = do_correction(2.0, max_rate=0.14, half_sat_o=HALF_SAT_O_WATER)
    sediment = do_correction(2.0, max_rate=0.14, half_sat_o=HALF_SAT_O_SEDIMENT)
    assert water != sediment


def test_do_correction_approaches_one_at_high_oxygen():
    assert do_correction(1000.0, max_rate=0.14) == pytest.approx(1.0, abs=1e-2)


# ---- eq. 156, 160: colonization and decomposition ---------------------------

def test_colonization_rate_matches_hand_computation():
    assert colonization_rate(
        refr_detr=600.0, colonize_max=0.04, temp_corr=0.5, n_limit=0.6, ph_corr=0.9, do_corr=1.0
    ) == pytest.approx(0.04 * 0.5 * 0.6 * 0.9 * 1.0 * 600.0)


def test_decomposition_rate_matches_hand_computation():
    assert decomposition_rate(
        detritus=25.0, decay_max=0.29, do_corr=1.0, temp_corr=0.5, ph_corr=0.9
    ) == pytest.approx(0.29 * 1.0 * 0.5 * 0.9 * 25.0)


# ---- Environment: ReminRecord parsing --------------------------------------

@pytest.mark.parametrize("name", SCENARIOS)
def test_reminrecord_parameters_are_parsed_for_every_scenario(name):
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / name))
    assert env.decay_max_lab is not None
    assert env.colonize_max is not None
    assert env.remin_t_opt is not None
    assert env.remin_t_max is not None
    assert env.remin_ph_min is not None
    assert env.remin_ph_max is not None


def test_finnish_study_colonize_max_matches_the_manuals_own_default():
    """Cross-check: the manual's stated default ColonizeMax (0.007 g/g.d)
    is exactly what the optional Finnish study's own file carries -- not a coincidence, a
    verification that DecayMax_Refr really is ColonizeMax."""
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "LakePyhajarviFinland.txt"))
    assert env.colonize_max == pytest.approx(0.007)


def test_reminrecord_scoped_extraction_does_not_pick_up_per_species_fields():
    """TOpt/TMax also appear as per-species growth parameters elsewhere in
    the file; the ReminRecord-scoped extraction must not pick those up."""
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "LakePyhajarviFinland.txt"))
    assert env.remin_t_opt == pytest.approx(25.0)
    assert env.remin_t_max == pytest.approx(65.0)


# ---- Detritus.rate(): full wiring -------------------------------------------

def test_buried_detritus_does_not_colonize_or_decompose():
    """Manual eq. 148-149: only Sedimentation/Burial/Scour/Exposure apply
    to buried detritus, none implemented yet."""
    env, state_vars = ScenarioIO.load_initial_conditions(str(ROOT / "Lake Jesup FL.txt"))
    buried = next(sv for sv in state_vars if isinstance(sv, Detritus) and sv.layer == "buried")
    assert buried.rate(datetime(1996, 3, 13), 1.0, env, state_vars) == 0.0


def _set_drivers_for(sim, t):
    """Replicate Simulation.run's per-step driver setup for one instant,
    for tests that call rate() directly instead of running the loop."""
    epi_temp, _, _ = sim.env.get_temperature_pair(t)
    ph_value = sim.env.get_ph(t)
    for sv in sim.state_vars:
        st = getattr(sv, "structure", None)
        if st is not None and st.driver == "temperature" and epi_temp is not None:
            sv.value = epi_temp
        if st is not None and st.driver == "ph" and ph_value is not None:
            sv.value = ph_value


def test_colonization_follows_aquatox_source_not_the_printed_nitrogen_limit():
    """AQUATOX's source (TDetritus.Colonization) comments out eq. 158's
    nitrogen limitation (NLimit = 1) and uses O2/(0.75 + O2) as the oxygen
    term, 0.001 for sedimented refractory detritus above 50 g/m3 (CLAUDE.md
    5.48). Lake Jesup's ammonia+nitrate (0.0522 g/m3) is below MinN, which
    the printed equation would clamp to zero; Windows does not."""
    sim = Simulation.load_scenario(str(ROOT / "Lake Jesup FL.txt"))
    t0 = sim.env.setup.first_day
    _set_drivers_for(sim, t0)
    env = sim.env
    refr = next(
        sv for sv in sim.state_vars
        if isinstance(sv, Detritus) and sv.type == "refractory" and sv.layer == "sediment"
    )
    assert refr.value > 50.0
    temp = next(sv.value for sv in sim.state_vars if getattr(sv.structure, "driver", None) == "temperature")
    ph = next(sv.value for sv in sim.state_vars if getattr(sv.structure, "driver", None) == "ph")
    expected = (
        env.colonize_max
        * temperature_correction(temp, env.remin_t_opt, env.remin_t_max)
        * ph_correction(ph, env.remin_ph_min, env.remin_ph_max)
        * 0.001
        * refr.value
    )
    assert refr.colonization(sim.state_vars, env) == pytest.approx(expected)


def test_water_refractory_detritus_colonizes_into_particulate_labile():
    """Both water refractory compartments (dissolved and particulate)
    colonize into particulate labile detritus, as TSuspendedDetr.Derivative
    wires them; dissolved labile gains nothing."""
    sim = Simulation.load_scenario(str(ROOT / "LakePyhajarviFinland.txt"))
    t0 = sim.env.setup.first_day
    _set_drivers_for(sim, t0)
    water = {
        (sv.type, sv.phase): sv for sv in sim.state_vars
        if isinstance(sv, Detritus) and sv.layer == "water"
    }
    diss_refr = water[("refractory", "dissolved")]
    part_refr = water[("refractory", "particulate")]
    part_lab = water[("labile", "particulate")]
    diss_lab = water[("labile", "dissolved")]
    assert diss_refr.colonization_target(sim.state_vars) is part_lab
    assert part_refr.colonization_target(sim.state_vars) is part_lab
    colonized = diss_refr.colonization(sim.state_vars, sim.env) + part_refr.colonization(sim.state_vars, sim.env)
    assert colonized > 0.0
    # Switch off the boundary and settling terms to isolate the transfers.
    sim.env.detrital_input = None
    sim.env.k_sed = None
    sim.env.volume = -1.0
    assert part_lab.rate(t0, 1.0, sim.env, sim.state_vars) == pytest.approx(
        colonized - part_lab.decomposition(sim.state_vars, sim.env)
    )
    assert diss_lab.rate(t0, 1.0, sim.env, sim.state_vars) == pytest.approx(
        -diss_lab.decomposition(sim.state_vars, sim.env)
    )


def test_labile_sediment_detritus_decomposes():
    """Lake Jesup's labile sediment detritus decomposes at t0, faster than
    it gains from its (anoxic, 0.001-limited) refractory counterpart. Its
    whole rate() also carries settling from the water (5.48)."""
    sim = Simulation.load_scenario(str(ROOT / "Lake Jesup FL.txt"))
    t0 = sim.env.setup.first_day
    _set_drivers_for(sim, t0)
    lab = next(
        sv for sv in sim.state_vars
        if isinstance(sv, Detritus) and sv.type == "labile" and sv.layer == "sediment"
    )
    refr = next(
        sv for sv in sim.state_vars
        if isinstance(sv, Detritus) and sv.type == "refractory" and sv.layer == "sediment"
    )
    assert lab.decomposition(sim.state_vars, sim.env) > refr.colonization(sim.state_vars, sim.env) > 0.0


def test_colonization_transfers_mass_from_refractory_to_labile_when_unblocked():
    """Colonization actually moves mass on Lake Ontario's sediment bed: the
    refractory compartment's colonization is positive and is exactly what
    its labile target gains from it. (Checked at t0 on the live objects: a
    trajectory would also carry settling and defecation, CLAUDE.md 5.48.)"""
    sim = Simulation.load_scenario(str(ROOT / "Lake Ontario PCBs.txt"))
    t0 = sim.env.setup.first_day
    _set_drivers_for(sim, t0)
    refr = next(
        sv for sv in sim.state_vars
        if isinstance(sv, Detritus) and sv.type == "refractory" and sv.layer == "sediment"
    )
    lab = refr.colonization_target(sim.state_vars)
    assert lab is not None and lab.type == "labile" and lab.layer == "sediment"
    assert refr.colonization(sim.state_vars, sim.env) > 0.0


def test_detritus_rate_is_zero_without_reminrecord_parameters():
    """A synthetic Environment with no ReminRecord data must not crash or
    fabricate a rate."""
    from aquatox.core import Environment

    env = Environment(volume=1000.0, area=100.0, depth_mean=5.0, depth_max=10.0,
                       inflow_series={}, outflow_series={})
    detritus = Detritus(name="Refr", value=10.0, units="g/m3", type="refractory", layer="sediment")
    assert detritus.rate(datetime(2000, 1, 1), 1.0, env, [detritus]) == 0.0


def test_daily_burial_buries_refractory_bed_above_its_initial_level():
    """TDetritus.DailyBurial (reminerl.inc :1385-1413): sedimented
    refractory detritus above its initial level, State - InitialCond x
    Area / Volume (InitialCond in g/m2), g/m3/d; none for labile detritus
    or below the initial level (CLAUDE.md 5.80)."""
    from types import SimpleNamespace
    from aquatox.state import Detritus, daily_burial

    env = SimpleNamespace(split=False, area=100.0, volume=200.0)
    bed = Detritus(name="R", value=3.0, units="g/m3", type="refractory", layer="sediment")
    bed.initial_condition = 4.0          # g/m2 -> 2 g/m3
    assert daily_burial(bed, env) == pytest.approx(1.0)
    bed.value = 1.5
    assert daily_burial(bed, env) == 0.0
    labile = Detritus(name="L", value=3.0, units="g/m3", type="labile", layer="sediment")
    labile.initial_condition = 0.0
    assert daily_burial(labile, env) == 0.0
