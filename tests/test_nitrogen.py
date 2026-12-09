# tests/test_nitrogen.py
"""Nitrification, denitrification and ammonia ionization, manual 5.2."""
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aquatox.core import Simulation
from aquatox.io_utils import ScenarioIO
from aquatox.state import Ammonia, Nitrate, Oxygen
from aquatox.nitrogen import (
    ammonia_ionization_fraction,
    denitrification_rate,
    nitrification_rate,
    un_ionized_ammonia,
)
from aquatox import remineralization as _remin

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = [
    "LakePyhajarviFinland.txt",
    "Lake George NY.txt",
    "Lake Jesup FL.txt",
    "Lake Ontario PCBs.txt",
    "Onondaga Lake NY Sed Diagenesis.txt",
    "Skensved Denmark TCE.txt",
]


# ---- eq. 175: nitrification -------------------------------------------------

def test_nitrification_rate_matches_hand_computation():
    assert nitrification_rate(
        ammonia=0.5, k_nitri=0.02, do_corr=1.0, temp_corr=0.8, ph_corr=1.0
    ) == pytest.approx(0.02 * 1.0 * 0.8 * 1.0 * 0.5)


def test_nitrification_scales_linearly_with_ammonia():
    low = nitrification_rate(0.1, 0.02, 1.0, 1.0, 1.0)
    high = nitrification_rate(1.0, 0.02, 1.0, 1.0, 1.0)
    assert high == pytest.approx(low * 10.0)


# ---- eq. 176: denitrification -----------------------------------------------

def test_denitrification_rate_matches_hand_computation():
    assert denitrification_rate(
        nitrate=0.5, k_denitri=0.13, do_corr=0.3, temp_corr=0.8, ph_corr=1.0
    ) == pytest.approx(0.13 * 0.7 * 0.8 * 1.0 * 0.5)


def test_denitrification_is_enhanced_by_low_oxygen():
    """Manual: low oxygen enhances denitrification -- (1 - DOCorrection),
    not DOCorrection directly."""
    low_o2 = denitrification_rate(0.5, 0.13, do_corr=0.1, temp_corr=1.0, ph_corr=1.0)
    high_o2 = denitrification_rate(0.5, 0.13, do_corr=0.9, temp_corr=1.0, ph_corr=1.0)
    assert low_o2 > high_o2


def test_denitrification_is_floored_at_zero_when_do_correction_exceeds_one():
    """The manual allows DOCorrection > 1 (some substances decompose faster
    anaerobically), which would make (1-DOCorrection) negative; a rate
    cannot be, so this is floored rather than propagated."""
    assert denitrification_rate(0.5, 0.13, do_corr=1.5, temp_corr=1.0, ph_corr=1.0) == 0.0


# ---- eq. 177-179: ammonia ionization -----------------------------------------

def test_ammonia_ionization_fraction_matches_hand_computation():
    t_kelvin = 20.0 + 273.15
    pkh = 0.09018 + 2729.92 / t_kelvin
    expected = 1.0 / (1.0 + 10.0 ** (pkh - 7.5))
    assert ammonia_ionization_fraction(20.0, 7.5) == pytest.approx(expected)


def test_ammonia_ionization_increases_with_ph():
    """Higher pH shifts equilibrium toward un-ionized NH3 (eq. 177's
    10**(pkh-pH) shrinks as pH rises)."""
    low_ph = ammonia_ionization_fraction(20.0, 6.5)
    high_ph = ammonia_ionization_fraction(20.0, 9.0)
    assert high_ph > low_ph


def test_ammonia_ionization_increases_with_temperature():
    """Higher temperature lowers pkh (eq. 179), increasing FracNH3."""
    cold = ammonia_ionization_fraction(5.0, 7.5)
    warm = ammonia_ionization_fraction(30.0, 7.5)
    assert warm > cold


def test_un_ionized_ammonia_is_the_fraction_times_total():
    assert un_ionized_ammonia(ammonia=0.5, frac_nh3=0.02) == pytest.approx(0.01)


def test_ammonia_ionization_against_real_onondaga_conditions():
    """Onondaga's own pH/temperature verification is cited in the manual
    (Effler et al. 1996, section 5.7); ground the fraction in this
    project's own real data rather than only invented numbers."""
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "Onondaga Lake NY Sed Diagenesis.txt"))
    frac = ammonia_ionization_fraction(20.0, env.ph_constant or 7.5)
    assert 0.0 < frac < 0.2  # a few percent, matching Figure 108's y-axis


# ---- Environment: ReminRecord nitrogen parameters ---------------------------

@pytest.mark.parametrize("name", SCENARIOS)
def test_k_nitri_and_k_denitri_are_parsed_for_every_scenario(name):
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / name))
    assert env.k_nitri is not None
    assert env.k_denitri is not None


def test_k_denitri_is_the_water_column_rate_only():
    """AQUATOX's source uses KDenitri_Wat only (the bottom term was
    removed); 5.17 summed the two (CLAUDE.md 5.50)."""
    text = (ROOT / "LakePyhajarviFinland.txt").read_text(encoding="utf-8", errors="ignore")
    block = ScenarioIO._extract_named_block(text, "ReminRecord")
    bot = ScenarioIO._find_float(block, r'"KDenitri_Bot":\s*([-\d.E+]+)')
    wat = ScenarioIO._find_float(block, r'"KDenitri_Wat":\s*([-\d.E+]+)')
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "LakePyhajarviFinland.txt"))
    assert bot is not None
    assert env.k_denitri == pytest.approx(wat)


# ---- Ammonia/Nitrate.rate(): full wiring ------------------------------------

def test_ammonia_rate_combines_nitrification_loss_and_detrital_credit():
    """Ammonia.rate() is exactly (detrital credit) - (nitrification) -
    (washout) when no loading reaches it (the optional Finnish study's ammonia has
    NoUserLoad). Nitrification follows the source (CLAUDE.md 5.50):
    TCorr(2,10,30,60), pHCorr(7,9), O2/(0.5+O2). Ammonia starts at 0 under
    Total-N initial conditions, so it is set to a real value here."""
    from aquatox import nutrient_cycling as nc
    from aquatox.state import _detrital_nutrient_flux

    sim = Simulation.load_scenario(str(ROOT / "LakePyhajarviFinland.txt"))
    ammonia = next(sv for sv in sim.state_vars if isinstance(sv, Ammonia))
    ammonia.value = 0.05
    env = sim.env
    t0 = env.setup.first_day

    epi_temp, _, _ = env.get_temperature_pair(t0)
    ph_value = env.get_ph(t0)
    for sv in sim.state_vars:
        st = getattr(sv, "structure", None)
        if st is not None and st.driver == "temperature" and epi_temp is not None:
            sv.value = epi_temp
        if st is not None and st.driver == "ph" and ph_value is not None:
            sv.value = ph_value

    rate = ammonia.rate(t0, 1.0, env, sim.state_vars)
    oxygen_sv = next(sv for sv in sim.state_vars if isinstance(sv, Oxygen))
    detrital_flux = _detrital_nutrient_flux(sim.state_vars, env, "N")
    nitrify = nc.nitrification(ammonia.value, oxygen_sv.value, epi_temp, ph_value, env.k_nitri)
    wash = nc.washout(ammonia, t0, 1.0, env)
    assert nitrify > 0.0
    assert rate == pytest.approx(detrital_flux - nitrify - wash)


def test_ammonia_gains_mass_on_finnish_studys_real_winter_data():
    sim = Simulation.load_scenario(str(ROOT / "LakePyhajarviFinland.txt"))
    ammonia = next(sv for sv in sim.state_vars if isinstance(sv, Ammonia))
    initial = ammonia.value
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=2))
    assert ammonia.value > initial


def test_nitrate_gains_from_nitrification_more_than_it_loses_to_denitrification_in_cold_winter():
    """the optional Finnish study in January: cold, oxygenated water suppresses
    denitrification (needs low oxygen) far more than it suppresses
    nitrification, so nitrate should rise slightly, not fall."""
    sim = Simulation.load_scenario(str(ROOT / "LakePyhajarviFinland.txt"))
    nitrate = next(sv for sv in sim.state_vars if isinstance(sv, Nitrate))
    initial = nitrate.value
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=2))
    assert nitrate.value > initial


def test_ammonia_rate_is_zero_without_reminrecord_parameters():
    from aquatox.core import Environment

    env = Environment(volume=1000.0, area=100.0, depth_mean=5.0, depth_max=10.0,
                       inflow_series={}, outflow_series={})
    ammonia = Ammonia(name="Total Ammonia as N", value=0.5, units="mg/L")
    assert ammonia.rate(datetime(2000, 1, 1), 1.0, env, [ammonia]) == 0.0
