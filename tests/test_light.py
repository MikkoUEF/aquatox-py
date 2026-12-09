# tests/test_light.py
"""Temperature, light and photoperiod, manual 3.5 and 3.6."""
import math
from datetime import datetime
from pathlib import Path

import pytest

from aquatox.io_utils import ScenarioIO
from aquatox.light import (
    canopy_transmission,
    daylight_amplitude,
    hourly_light,
    ice_cover_transmission,
    photoperiod,
    seasonal_light,
    seasonal_temperature,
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


# ---- eq. 25: default temperature -------------------------------------------

def test_seasonal_temperature_matches_hand_computation():
    # day=1, phase_shift=90 (default): angle_deg = 0.987*(1+90)-30 = 59.837
    expected = 12.0 - (18.0 / 2.0) * math.sin(math.radians(0.987 * 91 - 30))
    assert seasonal_temperature(12.0, 18.0, 1) == pytest.approx(expected)


def test_seasonal_temperature_spans_mean_minus_and_plus_half_range():
    days = range(1, 366)
    values = [seasonal_temperature(12.0, 18.0, d) for d in days]
    assert max(values) <= 12.0 + 9.0 + 1e-9
    assert min(values) >= 12.0 - 9.0 - 1e-9


# ---- eq. 26: default light, canopy shading ---------------------------------

def test_canopy_transmission_matches_the_manuals_worked_value():
    """The manual states a closed canopy transmits 2% of light; this is the
    number the OCR'd equation was cross-checked against to resolve whether
    "0.98(Canopy)" meant multiplication or exponentiation (it is
    multiplication -- verified against the PDF's rendered page, not just
    machine-extracted text)."""
    assert canopy_transmission(0.0) == pytest.approx(1.0)     # no shading
    assert canopy_transmission(1.0) == pytest.approx(0.02)    # closed canopy


def test_seasonal_light_matches_hand_computation():
    angle = 0.0174533 * 50 - 1.76
    expected = (258.0 + (430.0 / 2.0) * math.sin(angle)) * 0.5
    assert seasonal_light(258.0, 430.0, 50, frac_light=0.5) == pytest.approx(expected)


def test_seasonal_light_shading_scales_the_whole_light_as_the_source_does():
    """TLight.CalculateLoad multiplies the whole light by the shade factor
    (after flooring it at 0); the manual's eq. 26 reads as shading only the
    amplitude, and 5.15 followed the manual. No bundled study has a canopy
    (CLAUDE.md 5.56)."""
    unshaded = seasonal_light(258.0, 430.0, 1, frac_light=1.0)
    shaded = seasonal_light(258.0, 430.0, 1, frac_light=0.02)
    assert shaded == pytest.approx(unshaded * 0.02)
    # Floored at 0 before shading: a range larger than twice the mean.
    assert seasonal_light(100.0, 400.0, 1, frac_light=1.0) == 0.0


# ---- eq. 27-28: photoperiod -------------------------------------------------

def test_daylight_amplitude_matches_hand_computation():
    # Northern hemisphere: A = 0.1414*61 - 2.413
    assert daylight_amplitude(61.0) == pytest.approx(0.1414 * 61.0 - 2.413)


def test_daylight_amplitude_flips_sign_south_of_the_equator():
    north = daylight_amplitude(40.0)
    south = daylight_amplitude(-40.0)
    assert north > 0.0
    assert south < 0.0
    assert south == pytest.approx(0.1414 * -40.0 - (-1.0) * 2.413)


def test_photoperiod_is_bounded_by_twelve_plus_or_minus_a():
    a = daylight_amplitude(43.0)
    for day in range(1, 366, 7):
        p = photoperiod(day, 43.0)
        assert (12.0 - abs(a)) / 24.0 - 1e-9 <= p <= (12.0 + abs(a)) / 24.0 + 1e-9


def test_photoperiod_peaks_near_the_solstice():
    """AQUATOX's source adds eq. (27)'s 248 in radians (CLAUDE.md 5.47).
    The earlier degrees reading peaked around day 108 instead."""
    values = [(d, photoperiod(d, 40.0)) for d in range(1, 366)]
    peak_day, _ = max(values, key=lambda item: item[1])
    assert 178 <= peak_day <= 188


def test_photoperiod_at_61n_matches_day_length():
    """the optional Finnish study, 61N: close to astronomical day length (6 h in January,
    18 h at midsummer)."""
    assert photoperiod(15, 61.0) == pytest.approx(0.242, abs=0.002)
    assert photoperiod(183, 61.0) == pytest.approx(0.759, abs=0.002)


@pytest.mark.parametrize("name", SCENARIOS)
def test_environment_latitude_is_parsed(name):
    """Latitude is real and present in all six bundled scenarios, unlike
    B1's Manning geometry and B2's XSecArea."""
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / name))
    assert env.latitude is not None
    assert -90.0 <= env.latitude <= 90.0


# ---- eq. 29: hourly light ---------------------------------------------------

def test_hourly_light_integrates_back_to_the_daily_total():
    """Riemann-sum cross-check: summing Solar_hourly over 24 hourly bins
    should recover roughly Solar_daily (energy conservation), not just
    match the formula's own algebra."""
    daily_solar = 400.0
    pp = 0.6  # 14.4 h of daylight
    n_bins = 24 * 100
    total = 0.0
    for i in range(n_bins):
        frac_day_passed = i / n_bins
        total += hourly_light(daily_solar, pp, frac_day_passed) / n_bins
    assert total == pytest.approx(daily_solar, rel=0.02)


def test_hourly_light_is_zero_before_sunrise_and_after_sunset():
    pp = 0.5  # 12 h of daylight, centred on the day (sunrise at 0.25, sunset at 0.75)
    assert hourly_light(400.0, pp, frac_day_passed=0.1) == 0.0
    assert hourly_light(400.0, pp, frac_day_passed=0.9) == 0.0
    assert hourly_light(400.0, pp, frac_day_passed=0.5) > 0.0


def test_hourly_light_is_zero_without_daylight():
    assert hourly_light(400.0, photoperiod_frac=0.0, frac_day_passed=0.5) == 0.0


# ---- ice cover --------------------------------------------------------------

def test_ice_cover_transmission_standing_water_threshold():
    assert ice_cover_transmission(3.1) == 1.0
    assert ice_cover_transmission(2.9) == 0.15
    assert ice_cover_transmission(3.0) == 1.0   # "drops below 3", not "at 3"


def test_ice_cover_transmission_flowing_water_threshold():
    assert ice_cover_transmission(0.1, is_flowing=True) == 1.0
    assert ice_cover_transmission(-0.1, is_flowing=True) == 0.15
    # Flowing water needs colder conditions than standing water for ice.
    assert ice_cover_transmission(1.0, is_flowing=True) == 1.0
    assert ice_cover_transmission(1.0, is_flowing=False) == 0.15


# ---- Environment wiring -----------------------------------------------------

def test_environment_mean_range_temperature_uses_eq_25_not_the_old_placeholder():
    """Lake George has no observed temperature series, only TempMean/Range,
    so it exercises the default formula directly."""
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "Lake George NY.txt"))
    assert env.temp_forcing_mode == "mean_range"
    day = datetime(1999, 6, 15)
    epi, _, _ = env.get_temperature_pair(day)
    expected = seasonal_temperature(env.temp_epi_mean, env.temp_epi_range, day.timetuple().tm_yday)
    assert epi == pytest.approx(expected)


def test_environment_mean_range_light_uses_eq_26_not_the_old_placeholder():
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "Lake George NY.txt"))
    assert env.light_forcing_mode == "mean_range"
    assert env.canopy_fraction == pytest.approx(0.0)  # no Shade key in this file
    day = datetime(1999, 6, 15)
    light = env.get_light(day)
    expected = seasonal_light(env.light_mean, env.light_range, day.timetuple().tm_yday, frac_light=1.0)
    assert light == pytest.approx(expected)


def test_environment_photoperiod_matches_the_module_function():
    env, _ = ScenarioIO.load_initial_conditions(str(ROOT / "LakePyhajarviFinland.txt"))
    day = datetime(1992, 6, 15)
    expected = photoperiod(day.timetuple().tm_yday, env.latitude)
    assert env.photoperiod(day) == pytest.approx(expected)
