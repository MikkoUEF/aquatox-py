# aquatox/macrophytes.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Macrophytes, manual 4.2 (packet D3): eq. (85)-(89).

Macrophytes share most of algae's constructs (light limitation via Steele,
eq. 38; TCorr, eq. 58-63; respiration/excretion, eq. 64-66;
``photosynthesis.production_limitation`` and ``algae_losses`` cover those
already) with three differences this module adds:

- Mortality (eq. 88) is a function of *low as well as high* temperature --
  the inverse of TCorr itself, not algae's nutrient/light stress (eq. 69) --
  representing winter die-back.
- Free-floating macrophytes wash out by a density-dependent formula (eq.
  87) driven by a carrying capacity, not phytoplankton's constant-rate
  washout (eq. 72).
- All macrophyte types are subject to breakage from current (eq. 89), which
  phytoplankton and periphyton are not.

Table 5 (manual 4.1) differentiates by ``Macrophyte_Type``
("benthic"/"rooted-floating"/"free-floating"/"bryophyte") which of these,
plus nutrient and light limitation, actually apply -- see
``aquatox.algae.macrophyte_net_rate`` for how ``PlantParams.macrophyte_type``
selects them, and CLAUDE.md 5.23 for what the six bundled scenarios actually
exercise (only "benthic", checked directly, not assumed).
"""
from __future__ import annotations

import math

GRADUAL_VELOCITY_SCALING = 20.0  # cm/s, manual's own fixed constant, eq. (89)
UNIT_TIME_DAYS = 1.0


def macrophyte_mortality(kmort: float, emort: float, t_corr: float, biomass: float, poisoned: float = 0.0) -> float:
    """Mortality (eq. 88): the inverse of TCorr -- both low and high
    temperature increase mortality (winter die-back), unlike algae's
    high-temperature-only ExcessT (eq. 68)."""
    return (kmort + (1.0 - math.exp(-emort * (1.0 - t_corr)))) * biomass + poisoned


def free_float_washout(state: float, k_cap: float, z_mean: float, discharge: float, volume: float) -> float:
    """Washout_freefloat (eq. 87): density-dependent loss driven by a
    carrying capacity ``k_cap`` (g/m2), converted to a volumetric
    concentration via ``z_mean`` -- rises toward the plain
    Discharge/Volume*State rate as ``state`` approaches the capacity, and
    toward 0 well below it (unlike phytoplankton's constant-rate eq. 72)."""
    if volume <= 0 or z_mean <= 0:
        return 0.0
    capacity = k_cap / z_mean
    if capacity <= 0:
        return 0.0
    return (state / capacity) * (discharge / volume) * state


def breakage(velocity_cm_s: float, vel_max: float, biomass: float, gradual: float = GRADUAL_VELOCITY_SCALING, unit_time: float = UNIT_TIME_DAYS) -> float:
    """Breakage (eq. 89): loss of live material from current, applying to
    every macrophyte type (Table 5). Floored at 0 -- the printed formula
    goes negative below ``vel_max``, which Figure 69's own plotted curve
    never does (it is flat at ~0 for low velocity, not negative); the floor
    also matches this project's established "an out-of-domain negative
    physical rate is floored at zero" precedent
    (``aquatox.nitrogen.denitrification_rate``)."""
    if gradual <= 0:
        return 0.0
    return max(0.0, (velocity_cm_s - vel_max) / (gradual * unit_time)) * biomass
