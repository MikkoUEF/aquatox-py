# aquatox/morphometry.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: site.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Bathymetric approximations and habitat disaggregation, manual 3.1.

Idealized geometry (Junge, 1966): a water body's shape is characterized by
one parameter P, derived from the ratio of mean to maximum depth (eq. 9).
From P, the fraction of surface area or volume above any given depth can be
found (eq. 10-11) without needing the true bathymetry, and the same formula
gives the fraction of the site within the euphotic zone (eq. 12-13).

All six bundled scenarios write their own already-computed ``P_Shape`` in the
SiteRecord, and ``shape_parameter()`` here reproduces it exactly (to 1e-9) in
every one of them -- see ``tests/test_morphometry.py`` -- which is why
``aquatox.io_utils`` reads the file's own value rather than recomputing it:
the file is the authority the manual eq. 9 was checked against, not the
other way round.

Habitat disaggregation (eq. 14) is for streams: riverine habitat is split
into riffle, run and pool, and an organism's habitat preference limits its
photosynthesis or consumption to the fraction of the site it can reach. None
of chapters 4-9 are implemented yet, so ``habitat_limit`` has no caller in
this codebase yet; it is tested here against Skensved's real percentages
(the only bundled stream) so it is ready when a rate() needs it, exactly as
``aquatox.solver``'s Cash-Karp step was written and tested before anything
called ``ODESolver.integrate``.
"""
from __future__ import annotations

from typing import Dict, Mapping


def shape_parameter(z_mean: float, z_max: float) -> float:
    """P (eq. 9), constrained to [-1.0, 1.0]."""
    if z_max <= 0:
        return 0.0
    p = 6.0 * (z_mean / z_max) - 3.0
    return max(-1.0, min(1.0, p))


def area_fraction(z: float, z_max: float, p: float) -> float:
    """AreaFrac (eq. 10): fraction of surface area at or above depth Z --
    the ring between the shore and depth Z (site.inc TAQTSite.AreaFrac):
    1 below the maximum depth and held within [0, 1]. Without the bounds a
    euphotic depth beyond ZMax gave a negative littoral fraction and a
    negative macrophyte photosynthesis (Skensved; CLAUDE.md 5.81)."""
    if z_max <= 0:
        return 0.0
    if z > z_max:
        return 1.0
    frac = z / z_max
    return min(1.0, max(0.0, (1.0 - p) * frac + p * frac * frac))


def volume_fraction(z: float, z_max: float, p: float) -> float:
    """VolFrac (eq. 11): fraction of site volume above depth Z."""
    if z_max <= 0:
        return 0.0
    if p == -3.0:
        p = -2.99   # TVolume.VolFrac: "to avoid zero divide"
    frac = z / z_max
    numerator = (
        6.0 * frac
        - 3.0 * (1.0 - p) * frac * frac
        - 2.0 * p * frac * frac * frac
    )
    return numerator / (3.0 + p)


def littoral_fraction(z_euphotic: float, z_max: float, p: float) -> float:
    """FracLit (eq. 12): fraction of site area within the euphotic zone."""
    return area_fraction(z_euphotic, z_max, p)


def littoral_fraction_with_enclosure(
    frac_lit: float, area: float, encl_wall_area: float
) -> float:
    """FracLittoral (eq. 13): FracLit, enlarged for an enclosure's walls."""
    if encl_wall_area and area:
        return frac_lit * (area + encl_wall_area) / area
    return frac_lit


def habitat_limit(preferences: Mapping[str, float], percent_habitat: Mapping[str, float]) -> float:
    """HabitatLimit (eq. 14).

    ``preferences`` and ``percent_habitat`` are both keyed by habitat name
    ("riffle", "run", "pool"); only the habitats where ``preferences`` is
    greater than zero contribute their site percentage (as a 0-1 fraction).
    """
    return sum(
        percent_habitat.get(habitat, 0.0) / 100.0
        for habitat, preference in preferences.items()
        if preference > 0
    )
