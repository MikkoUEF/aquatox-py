# aquatox/light.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Temperature, light and photoperiod, manual 3.5 and 3.6.

``seasonal_temperature`` (eq. 25) and ``seasonal_light`` (eq. 26) are the
manual's *default* sine approximations, used when a scenario supplies only
``TempMean``/``TempRange`` or ``LightMean``/``LightRange`` rather than an
observed time series (manual 2.3's read-and-interpolate rule already covers
the observed-series case; see ``Environment._get_series_value``). The
previous code used a single unlabelled cosine with an assumed peak on day
200 for *both* quantities, which is neither formula: it had the right shape
but the wrong day-of-year alignment and constants. These two replace it,
verified digit-by-digit against the manual's rendered equations (not just
the machine-extracted text, which garishly reflows fraction layouts).

``photoperiod``/``daylight_amplitude`` (eq. 27, 28): ``Latitude`` is
present in all six bundled scenarios. The printed eq. (27) is ambiguous
about the units of its 248; AQUATOX's source adds it in radians, which
peaks near the solstice (CLAUDE.md 5.47).

``hourly_light`` (eq. 29) has no caller: every bundled scenario reports on
a daily grid (``StoreStepSize`` >= 1 day in all six), so nothing sub-divides
a day. Implemented and tested standalone, the established pattern from
``aquatox.hydraulics``/``aquatox.stratification``.

``ice_cover_transmission`` implements the light reduction under ice
(manual 3.6): 15% transmission below 3 deg C for standing water, or below
0 deg C for streams (moving water); the estuarine -1.8 deg C threshold is
out of this project's scope (chapter 10).
"""
from __future__ import annotations

import math


def seasonal_temperature(mean: float, temp_range: float, day_of_year: float, phase_shift: float = 90.0) -> float:
    """Temperature (eq. 25), deg C: the default seasonal sine approximation."""
    amplitude = temp_range / 2.0
    angle_deg = 0.987 * (day_of_year + phase_shift) - 30.0
    # TTemperature.CalculateLoad floors the curve at 0 deg C.
    return max(mean - amplitude * math.sin(math.radians(angle_deg)), 0.0)


def canopy_transmission(canopy_fraction: float) -> float:
    """FracLight from canopy shading (eq. 26): 1.0 - 0.98*Canopy.

    Verified against the manual's own worked value rather than trusted from
    the equation alone: a fully closed canopy (Canopy=1.0) transmits 2% of
    light, i.e. FracLight=0.02, which 1.0 - 0.98*1.0 reproduces exactly.
    """
    return 1.0 - 0.98 * canopy_fraction


def seasonal_light(mean: float, light_range: float, day_of_year: float, frac_light: float = 1.0) -> float:
    """Solar (eq. 26), Ly/d: the default seasonal sine approximation.

    ``frac_light`` is ``canopy_transmission`` (or 1.0 for no shading, the
    manual's own stated default when the site has no canopy input).
    """
    amplitude = light_range / 2.0
    angle_rad = 0.0174533 * day_of_year - 1.76
    # TLight.CalculateLoad: floored at 0, then the whole value shaded
    # (the port had shaded only the amplitude; CLAUDE.md 5.56).
    return max(mean + amplitude * math.sin(angle_rad), 0.0) * frac_light


def daylight_amplitude(latitude: float) -> float:
    """A (eq. 28): hours of daylight at the summer solstice, minus 12.

    Negative in the southern hemisphere, matching a negative ``latitude``.
    """
    sign = -1.0 if latitude < 0 else 1.0
    return 0.1414 * latitude - sign * 2.413


def photoperiod(day_of_year: float, latitude: float) -> float:
    """Photoperiod (eq. 27), fraction of the day with daylight.

    ``(12 + A*cos(380*Day/365 + 248)) / 24`` with the day term in radians
    *and 248 added as radians*, as AQUATOX's own source does it
    (``TStates.Photoperiod``: ``COS(380.0 * Radians(X)/365.0 + 248)``). 248
    rad is 169.4 deg, so the curve peaks at day ~183, near the solstice,
    as the manual's Figure 46 shows. Reading 248 as degrees (this port's
    earlier choice) put the peak in mid-April. Checked against Windows:
    with this form the optional Finnish study's Phyto Greens ``Lt_LIM`` is reproduced to a
    median 0.7 % over 729 days (CLAUDE.md 5.47).
    """
    a = daylight_amplitude(latitude)
    angle_rad = 380.0 * math.radians(day_of_year) / 365.0 + 248.0
    return (12.0 + a * math.cos(angle_rad)) / 24.0


def hourly_light(daily_solar: float, photoperiod_frac: float, frac_day_passed: float, frac_light: float = 1.0) -> float:
    """Solar_hourly (eq. 29), Ly/d: daily solar distributed over daylight
    hours in a semi-sinusoidal pattern (Figure 47).

    Returns 0.0 outside the sunlit portion of the day (a negative sine
    argument means the sun has not risen or has already set), rather than
    the small negative value the raw formula would give there.
    """
    if photoperiod_frac <= 0:
        return 0.0
    inner = (frac_day_passed - (1.0 - photoperiod_frac) / 2.0) / photoperiod_frac
    value = (math.pi / 2.0) * (daily_solar / photoperiod_frac) * math.sin(math.pi * inner) * frac_light
    return max(value, 0.0)


def ice_cover_transmission(water_temp: float, is_flowing: bool = False) -> float:
    """Fraction of incident light transmitted through ice cover (manual 3.6).

    1.0 (no reduction) above the threshold; 0.15 below it. The threshold is
    0 deg C for moving water (streams and rivers) and 3 deg C for standing
    water. The -1.8 deg C estuarine threshold is chapter 10, out of scope.
    """
    return 0.15 if water_temp < ice_cover_temperature(is_flowing) else 1.0


def ice_cover_temperature(is_flowing: bool = False) -> float:
    """Ice_Cover_Temp: 0 deg C in moving water, 3 deg C in standing water."""
    return 0.0 if is_flowing else 3.0
