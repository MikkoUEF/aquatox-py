# tests/test_stratification.py
"""Stratification and mixing, manual 3.4."""
import math
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aquatox.core import Simulation
from aquatox.io_utils import ScenarioIO
from aquatox.stratification import (
    bulk_mix_coefficient,
    max_mixing_depth,
    retention_time,
    stratification_transition,
    turbulent_diffusion,
    vertical_dispersion,
    vertical_dispersion_from_retention,
    vertical_dispersion_from_temperature,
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


# ---- eq. 18: mixing depth from fetch --------------------------------------

def test_max_mixing_depth_matches_hand_computation():
    # log10(MaxZMix) = 0.336*log10(10000) - 0.245 = 0.336*4 - 0.245 = 1.099
    expected = 10 ** (0.336 * math.log10(10_000.0) - 0.245)
    assert max_mixing_depth(fetch_km=10.0) == pytest.approx(expected)


def test_max_mixing_depth_is_zero_for_no_fetch():
    assert max_mixing_depth(0.0) == 0.0
    assert max_mixing_depth(-1.0) == 0.0


@pytest.mark.parametrize("name", SCENARIOS)
def test_environment_max_zmix_is_computed_from_site_length(name):
    """All six bundled scenarios carry SiteLength -- unlike B1/B2's missing
    channel geometry, this input is real everywhere."""
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / name))
    assert env.max_zmix is not None
    assert env.max_zmix > 0.0


def test_shallow_lakes_have_a_mixing_depth_beyond_their_bottom():
    """Jesup (ZMax 3 m) and Skensved (ZMax 1.55 m) are shallow enough that
    eq. (18)'s mixing depth exceeds the lake bottom -- physically, the wind
    can mix the whole column, so these sites should never stratify."""
    for name in ("Lake Jesup FL.txt", "Skensved Denmark TCE.txt"):
        env, _ = ScenarioIO.load_initial_conditions(str(ROOT / name))
        assert env.max_zmix > env.depth_max


# ---- onset/overturn hysteresis ---------------------------------------------

def test_onset_needs_a_warm_epilimnion_and_a_gradient():
    """TStates.Check_Stratification (CLAUDE.md 5.54): epilimnion > 4 deg C
    and epi - hypo > 3 deg C."""
    # Gradient alone, cold water: not stratified.
    assert stratification_transition(False, epi_temp=2.0, hypo_temp=6.0) is False
    # Warm, no gradient: not stratified.
    assert stratification_transition(False, epi_temp=10.0, hypo_temp=10.0) is False
    # Both conditions: onset.
    assert stratification_transition(False, epi_temp=15.0, hypo_temp=8.0) is True
    # A hypolimnion under 1 m thick does not form.
    assert stratification_transition(False, 15.0, 8.0, max_epi_thick=12.6, z_max=13.0) is False


def test_overturn_when_the_gradient_falls_below_three_degrees():
    """The source overturns on epi - hypo < 3 deg C, not on the manual's
    "epilimnion below 3 deg C" (CLAUDE.md 5.54)."""
    assert stratification_transition(True, epi_temp=2.0, hypo_temp=15.0) is False
    assert stratification_transition(True, epi_temp=10.0, hypo_temp=8.0) is False
    assert stratification_transition(True, epi_temp=18.0, hypo_temp=12.0) is True


def test_winter_stratification_is_suppressed():
    """A cold-water day where epi/hypo differ by more than 3 deg C must NOT
    read as stratified -- the epilimnion is not above 4 deg C."""
    assert stratification_transition(False, epi_temp=1.0, hypo_temp=5.0) is False


def test_stratification_holds_between_the_thresholds():
    """Once stratified, a gradient of exactly 3 deg C does not overturn;
    not stratified, it does not start either."""
    assert stratification_transition(True, epi_temp=10.0, hypo_temp=7.0) is True
    assert stratification_transition(False, epi_temp=10.0, hypo_temp=7.0) is False


def test_finnish_study_stratifies_only_in_late_may_and_june_1992():
    """End-to-end on the real temperature series: one stratified spell,
    rows 25.05-21.06.1992, and none in 1993. Windows' own reported volume
    drops to the epilimnion's for 25.05-22.06.1992 (CLAUDE.md 5.34). With
    AverageOutput a row reports the state during the interval that ends on
    it (CLAUDE.md 5.65), which moved the start from 24.05 onto Windows'
    date; the last day still differs by one."""
    sim = Simulation.load_scenario(str(ROOT / "LakePyhajarviFinland.txt"))
    sim.run(time_start=datetime(1992, 1, 1), time_end=datetime(1993, 12, 30))
    stratified = [t for t, snap in sim.output_results() if snap.get("Temperature_Stratified")]
    assert stratified[0] == datetime(1992, 5, 25)
    assert stratified[-1] == datetime(1992, 6, 21)
    assert len(stratified) == 28


def test_reported_volume_follows_the_mixing_state():
    """Packet G2's second volume defect: the *reported* "Water Vol" column
    is not the site total while stratified, it is the epilimnion volume.

    Confirmed against the real Windows reference (CLAUDE.md 5.19): its
    volume column sits at the full 831,600,000 m3 for 701 of 730 dates,
    then drops to 729,147,110 (87.680%) for a single 25.05-22.06.1992
    window whose dates match its own SinkToHypo columns exactly -- i.e. the
    column tracks the epilimnion, not the whole lake, once stratified. The
    total volume itself is unaffected: this is a reporting-only change, not
    a different water balance -- see the comment in Simulation.run.
    """
    sim = Simulation.load_scenario(str(ROOT / "LakePyhajarviFinland.txt"))
    sim.run(time_start=datetime(1992, 1, 1), time_end=datetime(1992, 12, 31))
    results = sim.output_results()

    unstratified = next(
        snap for t, snap in results if not snap.get("Temperature_Stratified")
    )
    assert unstratified["volume_m3"] == pytest.approx(sim.env.volume, abs=1.0)

    stratified_rows = [
        (t, snap) for t, snap in results if snap.get("Temperature_Stratified")
    ]
    assert stratified_rows, "expected at least one stratified day in this run"
    worst_vol = min(snap["volume_m3"] for _, snap in stratified_rows)
    # Real Windows reference minimum during the stratified window.
    assert worst_vol == pytest.approx(729147110.0, abs=1.0)
    assert worst_vol < sim.env.volume  # epilimnion, not the site total


# ---- eq. 19-24: dispersion and mixing --------------------------------------

def test_retention_time_matches_hand_computation():
    assert retention_time(volume=1000.0, total_discharge=10.0) == pytest.approx(100.0)


def test_retention_time_is_infinite_without_discharge():
    assert retention_time(volume=1000.0, total_discharge=0.0) == float("inf")


def test_retention_time_against_a_real_scenarios_flows():
    """Grounded in the optional Finnish study's real volume and discharge, not only invented
    numbers.

    01.01.1992, not an arbitrary date: since packet G2 (and, per packet H7,
    the file's own ``"Calc_Method": 1``), this scenario's discharge is Table 3's
    Constant derivation, ``InflowLoad - Evap``, and its own real Point
    Source loading series genuinely goes negative for extended stretches
    (confirmed directly in the raw file, e.g. 28.05-08.06.1992) -- a real
    property of this data, in the same vein as Lake Jesup's signed
    Direct Precip slot (CLAUDE.md 5.11), not something to paper over. A
    negative net flow makes retention time undefined, which
    ``retention_time`` correctly reports as infinite (see the test above),
    so this test picks day one specifically, where both sides are known
    positive (619,488 m3/d, matching the real Windows reference)."""
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "LakePyhajarviFinland.txt"))
    day = datetime(1992, 1, 1)
    discharge = env.get_outflow(day)
    days = retention_time(env.volume, discharge)
    assert days == pytest.approx(env.volume / discharge)
    assert days > 0.0


def test_vertical_dispersion_from_retention_matches_hand_computation():
    # 1.37e4 * 100**-2.269
    expected = 1.37e4 * 100.0 ** -2.269
    assert vertical_dispersion_from_retention(100.0) == pytest.approx(expected)


def test_vertical_dispersion_from_retention_is_zero_without_retention():
    assert vertical_dispersion_from_retention(0.0) == 0.0


def test_vertical_dispersion_from_temperature_matches_hand_computation():
    # Thick=5, HypVolume=1e6, ThermoclArea=1e5, Deltat=1,
    # (Thypo_next-Thypo_prev)=0.4, gradient=(Tepi-Thypo)=10.
    result = vertical_dispersion_from_temperature(
        thick=5.0, hyp_volume=1e6, thermocl_area=1e5, delta_t=1.0,
        t_hypo_prev=5.0, t_hypo_next=5.4, t_epi_now=15.0, t_hypo_now=5.0,
    )
    expected = 5.0 * (1e6 / (1e5 * 1.0)) * (0.4 / 10.0)
    assert result == pytest.approx(expected)


def test_vertical_dispersion_from_temperature_is_zero_without_a_gradient():
    """Avoids a division by zero when the water column is isothermal."""
    result = vertical_dispersion_from_temperature(
        thick=5.0, hyp_volume=1e6, thermocl_area=1e5, delta_t=1.0,
        t_hypo_prev=10.0, t_hypo_next=10.0, t_epi_now=10.0, t_hypo_now=10.0,
    )
    assert result == 0.0


def test_vertical_dispersion_selects_form_by_retention_time():
    """Manual 3.4: retention <= 180 d uses the discharge-based form (20);
    otherwise the temperature-based form (19)."""
    short = vertical_dispersion(
        retention_days=90.0, thick=5.0, hyp_volume=1e6, thermocl_area=1e5,
        delta_t=1.0, t_hypo_prev=5.0, t_hypo_next=5.4, t_epi_now=15.0, t_hypo_now=5.0,
    )
    assert short == pytest.approx(vertical_dispersion_from_retention(90.0))

    long = vertical_dispersion(
        retention_days=365.0, thick=5.0, hyp_volume=1e6, thermocl_area=1e5,
        delta_t=1.0, t_hypo_prev=5.0, t_hypo_next=5.4, t_epi_now=15.0, t_hypo_now=5.0,
    )
    assert long == pytest.approx(vertical_dispersion_from_temperature(
        thick=5.0, hyp_volume=1e6, thermocl_area=1e5, delta_t=1.0,
        t_hypo_prev=5.0, t_hypo_next=5.4, t_epi_now=15.0, t_hypo_now=5.0,
    ))


def test_bulk_mix_coefficient_matches_hand_computation():
    assert bulk_mix_coefficient(vert_dispersion=2.0, thermocl_area=100.0, thick=10.0) == pytest.approx(20.0)


def test_turbulent_diffusion_moves_toward_the_other_zones_concentration():
    # Hypolimnion (5.0) more concentrated than epilimnion (1.0): the
    # epilimnion's diffusion term is positive (gaining), the hypolimnion's
    # is negative (losing), by the same coefficient/volume-scaled amount.
    epi_diff = turbulent_diffusion(bulk_mix_coeff=10.0, volume_zone=1000.0, conc_other=5.0, conc_zone=1.0)
    hypo_diff = turbulent_diffusion(bulk_mix_coeff=10.0, volume_zone=1000.0, conc_other=1.0, conc_zone=5.0)
    assert epi_diff == pytest.approx(0.04)
    assert hypo_diff == pytest.approx(-0.04)


def test_turbulent_diffusion_is_zero_without_volume():
    assert turbulent_diffusion(bulk_mix_coeff=10.0, volume_zone=0.0, conc_other=5.0, conc_zone=1.0) == 0.0


# ---- Environment: epilimnion/hypolimnion volume and thermocline area ------

def test_epilimnion_and_hypolimnion_volumes_sum_to_the_total():
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "LakePyhajarviFinland.txt"))
    assert env.epilimnion_volume() + env.hypolimnion_volume() == pytest.approx(env.volume)
    assert 0.0 < env.epilimnion_volume() < env.volume


def test_thermocline_area_is_between_zero_and_the_surface_area():
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "LakePyhajarviFinland.txt"))
    assert 0.0 < env.thermocline_area() < env.area


def test_epilimnion_volume_falls_back_to_the_full_volume_without_a_shape():
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "LakePyhajarviFinland.txt"))
    env.max_zmix = None
    assert env.epilimnion_volume() == pytest.approx(env.volume)
    assert env.hypolimnion_volume() == pytest.approx(0.0)
