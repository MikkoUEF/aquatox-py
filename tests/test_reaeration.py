# tests/test_reaeration.py
"""Reaeration coefficient, manual 5.5 (eq. 191-198), written to unblock
E4's volatilization (KLiq, eq. 328). See aquatox/reaeration.py's module
docstring: eq. (199)/O2Sat (needs Altitude, absent from this project) and
ice-cover zeroing (the caller's job, reusing aquatox.light) are out of
scope here.
"""
import math

import pytest

from aquatox import reaeration as re


def test_k_reaer_standing_matches_figure_114s_plotted_value():
    """Figure 114 (manual p.188) plots KReaer ~= 9 (1/d) at wind=16 m/s,
    depth=1 m."""
    value = re.k_reaer_standing(wind=16.0, thick=1.0)
    assert value == pytest.approx(9.19296)
    assert 8.5 < value < 9.5


def test_k_reaer_standing_matches_the_defining_algebra():
    assert re.k_reaer_standing(wind=0.0, thick=1.0) == pytest.approx((4e-4) * 864.0)


def test_k_reaer_standing_increases_with_wind():
    calm = re.k_reaer_standing(wind=1.0, thick=1.0)
    windy = re.k_reaer_standing(wind=10.0, thick=1.0)
    assert calm < windy


def test_k_reaer_standing_decreases_with_thickness():
    shallow = re.k_reaer_standing(wind=5.0, thick=1.0)
    deep = re.k_reaer_standing(wind=5.0, thick=10.0)
    assert deep < shallow


def test_k_reaer_standing_is_zero_with_no_thickness():
    assert re.k_reaer_standing(wind=5.0, thick=0.0) == 0.0


def test_transition_depth_is_zero_below_the_velocity_threshold():
    assert re.transition_depth(vel=0.3) == 0.0


def test_transition_depth_matches_the_defining_algebra_above_threshold():
    value = re.transition_depth(vel=1.0)
    assert value == pytest.approx(4.411 * 1.0 ** 2.9135)
    assert value > 0.0


def test_k_reaer_stream_uses_owens_for_shallow_depth():
    value = re.k_reaer_stream(vel=0.5, depth=0.3)
    assert value == pytest.approx(5.349 * 0.5 ** 0.67 * 0.3 ** -1.85)


def test_k_reaer_stream_uses_oconnor_dobbins_above_transition_depth():
    # At vel=0.3 (below TRANSITION_VELOCITY), transition_depth=0, so any
    # depth > 0.61 is "> transition depth" and uses O'Connor-Dobbins.
    value = re.k_reaer_stream(vel=0.3, depth=2.0)
    assert value == pytest.approx(3.93 * 0.3 ** 0.50 * 2.0 ** -1.50)


def test_k_reaer_stream_uses_churchill_at_or_below_transition_depth():
    # At vel=1.0, transition_depth = 4.411 m; depth=2.0 m is below that
    # and above the 0.61 m Owens cutoff, so Churchill applies.
    vel = 1.0
    td = re.transition_depth(vel)
    assert td > 2.0
    value = re.k_reaer_stream(vel=vel, depth=2.0)
    assert value == pytest.approx(5.049 * vel ** 0.97 * 2.0 ** -1.67)


def test_k_reaer_stream_uses_krenkel_orlob_in_extremely_shallow_water():
    """eq. 197 needs channel Slope, which no bundled scenario provides
    (same missing-geometry gap as B1/B2's Manning method) -- so this
    branch always evaluates to 0 with Slope=0, not a special case."""
    value = re.k_reaer_stream(vel=0.2, depth=0.03)
    assert value == 0.0


def test_k_reaer_stream_is_zero_with_no_depth():
    assert re.k_reaer_stream(vel=0.5, depth=0.0) == 0.0


def test_k_reaer_20_falls_back_to_standing_water_with_no_current_data():
    value = re.k_reaer_20(wind=5.0, thick=1.0, vel=None, depth=None)
    assert value == pytest.approx(re.k_reaer_standing(5.0, 1.0))


def test_k_reaer_20_uses_the_larger_of_wind_and_stream_estimates():
    """'If reaeration due to wind exceeds that due to current velocity,
    the equation for standing water is used' (manual p.187) -- i.e. take
    the max of the two estimates."""
    # Strong wind, weak current: standing water should win.
    strong_wind = re.k_reaer_20(wind=15.0, thick=1.0, vel=0.05, depth=2.0)
    assert strong_wind == pytest.approx(re.k_reaer_standing(15.0, 1.0))
    # No wind, strong current: stream estimate should win.
    strong_current = re.k_reaer_20(wind=0.0, thick=1.0, vel=1.5, depth=0.3)
    assert strong_current == pytest.approx(re.k_reaer_stream(1.5, 0.3))
    assert strong_current > re.k_reaer_standing(0.0, 1.0)


def test_k_reaer_temperature_corrected_matches_the_defining_algebra():
    value = re.k_reaer_temperature_corrected(k_reaer_20_value=2.0, temperature=30.0)
    assert value == pytest.approx(2.0 * 1.024 ** 10.0)


def test_k_reaer_temperature_corrected_is_unchanged_at_the_reference_temperature():
    assert re.k_reaer_temperature_corrected(2.0, temperature=20.0) == pytest.approx(2.0)


def test_k_reaer_assembles_selection_and_temperature_correction():
    value = re.k_reaer(wind=10.0, thick=1.0, temperature=25.0, vel=None, depth=None)
    expected = re.k_reaer_temperature_corrected(re.k_reaer_standing(10.0, 1.0), 25.0)
    assert value == pytest.approx(expected)
    assert math.isfinite(value)
    assert value > 0.0
