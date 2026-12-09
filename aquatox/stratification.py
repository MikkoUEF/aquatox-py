# aquatox/stratification.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Stratification and mixing, manual 3.4.

Two vertical zones only (epilimnion and hypolimnion; the metalimnion is
ignored), separated by the thermocline. This module implements:

- ``max_mixing_depth`` (eq. 18): thermocline depth from fetch (``SiteLength``,
  present in all six bundled scenarios -- unlike the channel geometry
  missing for B1's Manning method and B2's velocity, this input is real and
  usable everywhere).
- ``stratification_transition`` (manual 3.4, prose, not a numbered
  equation): the onset/overturn hysteresis. This is genuinely stateful --
  the manual's "winter stratification is not modeled" behaviour falls out
  of remembering whether the site is *already* stratified, not from a fresh
  per-day check, so it cannot be a pure function of today's temperatures
  alone.
- ``retention_time`` (eq. 21) and the two alternative ``vertical_dispersion_*``
  forms (eq. 19, 20), ``bulk_mix_coefficient`` (eq. 22), and
  ``turbulent_diffusion`` (eq. 23-24).

Retention time needs only volume and discharge, which every scenario
already supplies. The two vertical-dispersion forms and what follows from
them need HypVolume and ThermoclArea, i.e. the volume and area on either
side of the thermocline -- exactly what ``Environment.volume_fraction`` and
``area_fraction`` (manual eq. 10-11, packet B1) compute, once the
thermocline depth from eq. (18) is fed in as Z. Wiring that up is real,
tested against the six bundled scenarios' real geometry (see
``tests/test_stratification.py``), not synthetic-only.

``turbulent_diffusion`` (eq. 23-24) has no caller, because splitting a
compartment into separate epilimnion and hypolimnion concentrations is a
two-zone state representation nothing in this codebase has yet -- chapters
4 and 5 are still single-zone placeholders. Implemented and tested
standalone now, the same "equation before caller" pattern as
``aquatox.hydraulics``'s ``washout_rate``.
"""
from __future__ import annotations

import math


def max_mixing_depth(fetch_km: float) -> float:
    """MaxZMix (eq. 18), m: thermocline depth from Hanna (1990)'s fetch fit.

    ``fetch_km`` is the site's maximum effective length for wave setup
    (``SiteLength`` in the file, km). Returns 0.0 for a non-positive fetch
    rather than raising on ``log(0)``.
    """
    if fetch_km <= 0:
        return 0.0
    length_m = fetch_km * 1000.0
    log_max_zmix = 0.336 * math.log10(length_m) - 0.245
    return 10.0 ** log_max_zmix


def stratification_transition(
    currently_stratified: bool,
    epi_temp: float,
    hypo_temp: float,
    max_epi_thick: float | None = None,
    z_max: float | None = None,
) -> bool:
    """Onset and overturn of thermal stratification as AQUATOX's source
    decides them (TStates.Check_Stratification, ``StratAutomatically``):

    - overturn when stratified and ``epi - hypo < 3`` deg C;
    - onset when not stratified, the epilimnion is warmer than 4 deg C,
      ``epi - hypo > 3`` deg C, and the hypolimnion would be at least 1 m
      thick (``MaxEpiThick + 1 < ZMax``).

    The manual (3.4) states the overturn as "epilimnion below 3 deg C";
    the source uses the gradient, and Windows follows the source: its
    the optional Finnish study 1992 run is stratified only 25.05-22.06 (CLAUDE.md 5.54).
    Between the two thresholds the state holds.
    """
    difference = epi_temp - hypo_temp
    if currently_stratified:
        return difference >= 3.0
    if max_epi_thick is not None and z_max is not None and max_epi_thick + 1.0 >= z_max:
        return False
    return epi_temp > 4.0 and difference > 3.0


def retention_time(volume: float, total_discharge: float) -> float:
    """Retention (eq. 21), days: Volume / TotDischarge."""
    if total_discharge <= 0:
        return float("inf")
    return volume / total_discharge


def vertical_dispersion_from_retention(retention_days: float) -> float:
    """VertDispersion (eq. 20), m2/d, for short-retention sites (<= 180 d).

    Represents stratification breaking down under high throughflow, as a
    function of retention time rather than temperature difference.
    """
    if retention_days <= 0:
        return 0.0
    return 1.37e4 * retention_days ** -2.269


def vertical_dispersion_from_temperature(
    thick: float,
    hyp_volume: float,
    thermocl_area: float,
    delta_t: float,
    t_hypo_prev: float,
    t_hypo_next: float,
    t_epi_now: float,
    t_hypo_now: float,
) -> float:
    """VertDispersion (eq. 19), m2/d, from the day-to-day change in
    hypolimnetic temperature relative to the epi/hypo gradient.

    ``t_hypo_prev``/``t_hypo_next`` are the hypolimnion temperature one
    reporting step before and after the current one -- a centred
    difference, so this needs the temperature series looked up one step
    ahead as well as behind, which ``Environment``'s pre-loaded series
    supports.
    """
    gradient = t_epi_now - t_hypo_now
    if thermocl_area <= 0 or delta_t <= 0 or gradient == 0:
        return 0.0
    return thick * (hyp_volume / (thermocl_area * delta_t)) * (
        (t_hypo_next - t_hypo_prev) / gradient
    )


def vertical_dispersion(
    retention_days: float,
    thick: float,
    hyp_volume: float,
    thermocl_area: float,
    delta_t: float,
    t_hypo_prev: float,
    t_hypo_next: float,
    t_epi_now: float,
    t_hypo_now: float,
) -> float:
    """VertDispersion, choosing eq. (20) or eq. (19) by retention time.

    Manual 3.4: high-throughflow sites (retention <= 180 d) use the
    discharge-based form (20); otherwise the temperature-based form (19).
    """
    if retention_days <= 180.0:
        return vertical_dispersion_from_retention(retention_days)
    return vertical_dispersion_from_temperature(
        thick, hyp_volume, thermocl_area, delta_t,
        t_hypo_prev, t_hypo_next, t_epi_now, t_hypo_now,
    )


def bulk_mix_coefficient(vert_dispersion: float, thermocl_area: float, thick: float) -> float:
    """BulkMixCoeff (eq. 22), m3/d."""
    if thick <= 0:
        return 0.0
    return vert_dispersion * thermocl_area / thick


def turbulent_diffusion(bulk_mix_coeff: float, volume_zone: float, conc_other: float, conc_zone: float) -> float:
    """TurbDiff (eq. 23-24), g/m3.d: diffusion of one compartment toward the
    other zone's concentration, for the zone with ``volume_zone`` and
    ``conc_zone``."""
    if volume_zone <= 0:
        return 0.0
    return bulk_mix_coeff / volume_zone * (conc_other - conc_zone)
