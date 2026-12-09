# aquatox/recruitment.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: animal.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Recruitment and movement, manual 4.3 continued (packet D6): gamete
loss and recruitment (eq. 126-129), washout and drift (eq. 130-133),
vertical migration (eq. 134), and cross-segment/anadromous migration
(eq. 135-136, 135b-135c).

Every function here is implemented and tested against the manual's own
algebra, the established "equation before caller" pattern (B2's
``washout_rate``/velocity constructs before B2 had a caller, D2's
``upstream_loading``, D3's free-floating branch, etc.). **Most of this
packet is not wired into any live ``rate()``, and that is a checked,
evidence-based finding, not an oversight** -- see CLAUDE.md 5.25 for the
investigation behind each:

- GameteLoss/Recruit (eq. 126-129) need a *different* state variable to
  credit Recruit to (the small size class of the same species) than the
  one GameteLoss debits (the large size class). No bundled scenario's raw
  export carries an explicit field linking two state variables this way
  (checked directly: no "Promot"/"Recruit"-named key exists anywhere in
  any of the six files), and every bundled "fish" is a single compartment,
  not a genuine linked small/large pair -- wiring only the loss side would
  destroy mass with no corresponding gain anywhere, which is worse than
  not wiring it. Kept as pure, tested functions for whenever a scenario
  with real linked size classes exists to verify wiring against.
- Entrainment (eq. 133) needs a real current velocity, blocked on the
  same missing channel geometry as B1/B2 (5.11/5.13) and D1/D3's current
  limitation (5.20/5.23).
- Vertical migration (eq. 134) needs the two-zone (epilimnion/hypolimnion)
  state representation B3 flagged as not built (5.14).
- Cross-segment and anadromous migration (eq. 135-136, 135b-135c) need
  multi-segment model support, which does not exist anywhere in this
  codebase (single-segment scenarios only, by construction) -- structurally
  out of scope, not a data gap.

Washout and drift for zooplankton and zoobenthos (eq. 130-132) **are**
wireable and wired (``aquatox.animals.animal_net_rate``): they need only a
real discharge/volume or an ``AvgDrift`` fraction, both real data.
"""
from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Gamete loss and recruitment, eq. (126)-(129) -- implemented, not wired
# (see the module docstring)
# ---------------------------------------------------------------------------

def spawning_window(temperature: float, t_opt: float) -> bool:
    """Whether ``temperature`` falls in eq. (126)'s spawning window,
    ``0.6*TOpt < Temperature < TOpt - 1.0``."""
    return (0.6 * t_opt) < temperature < (t_opt - 1.0)


def fraction_adults(biomass: float, k_cap: float, z_mean: float) -> float:
    """FracAdults (eq. 128): the fraction of biomass that is adult, at its
    maximum when the population is at carrying capacity (reduced
    reproduction under crowding stress, Figure 94)."""
    if k_cap <= 0 or z_mean <= 0:
        return 0.0
    capacity_gap = max(0.0, k_cap / z_mean - biomass)
    return 1.0 - capacity_gap / (k_cap / z_mean)


def gamete_loss(
    temperature: float,
    t_opt: float,
    g_mort: float,
    frac_adults: float,
    pct_gamete: float,
    biomass: float,
    incr_mort: float = 0.0,
    o2_effect_frac: float = 0.0,
    salt_mort: float = 1.0,
) -> float:
    """GameteLoss (eq. 127): only nonzero within the spawning temperature
    window (eq. 126); 0.0 outside it, per the manual's own if/else."""
    if not spawning_window(temperature, t_opt):
        return 0.0
    return (g_mort + incr_mort + o2_effect_frac) * frac_adults * pct_gamete * salt_mort * biomass


def recruit(g_mort: float, frac_adults: float, pct_gamete: float, biomass: float, incr_mort: float = 0.0) -> float:
    """Recruit (eq. 129): the gain credited to the *linked* small size
    class of the same species -- see the module docstring for why this is
    not wired to any bundled scenario's state variables."""
    return (1.0 - (g_mort + incr_mort)) * frac_adults * pct_gamete * biomass


# ---------------------------------------------------------------------------
# Washout and drift, eq. (130)-(132) -- wired (see the module docstring)
# ---------------------------------------------------------------------------

def zoobenthos_drift(dislodge: float, biomass: float) -> float:
    """Washout_Zoobenthos = Drift (eq. 131-132): ``dislodge`` is
    ``AvgDrift`` (eq. 132), a per-animal fraction subject to normal
    (nocturnal) drift each day -- unlike eq. (130)'s plain
    Discharge/Volume rate for zooplankton (reuses
    ``aquatox.hydraulics.washout_rate`` directly, not reimplemented here)."""
    return dislodge * biomass


# ---------------------------------------------------------------------------
# Entrainment, eq. (133) -- wired in animals.animal_net_rate (CLAUDE.md 5.87)
# ---------------------------------------------------------------------------

def entrainment(biomass: float, max_rate: float, velocity_cm_s: float, vel_max: float, gradual: float = 25.0) -> float:
    """Entrainment (eq. 133, TAnimal.Scour_Entrainment, animal.inc
    :2226-2238): exponential loss to flood-driven downstream transport,
    ``MaxRate x Biomass`` once the velocity reaches ``vel_max``."""
    if velocity_cm_s >= vel_max:
        return biomass * max_rate
    return biomass * max_rate * math.exp((velocity_cm_s - vel_max) / gradual)


# ---------------------------------------------------------------------------
# Vertical migration, eq. (134) -- implemented, not wired (blocked on the
# two-zone state gap, B3, CLAUDE.md 5.14)
# ---------------------------------------------------------------------------

def vertical_migration(hyp_volume: float, biomass_pred_hypo: float, epi_volume: float) -> float:
    """Migration (eq. 134): biomass added to the epilimnion from an
    anoxic hypolimnion, normalised by the epilimnion's own volume."""
    if epi_volume <= 0:
        return 0.0
    return hyp_volume * biomass_pred_hypo / epi_volume


# ---------------------------------------------------------------------------
# Cross-segment and anadromous migration, eq. (135)-(136), (135b)-(135c) --
# implemented, not wired (no multi-segment support anywhere in this
# codebase; structurally out of scope, not a data gap)
# ---------------------------------------------------------------------------

def migration_from_segment(conc_source: float, frac_moving: float) -> float:
    """Migration_FromSeg (eq. 135)."""
    return conc_source * frac_moving


def migration_to_segment(conc_source: float, volume_source: float, frac_moving: float, volume_destination: float) -> float:
    """Migration_ToSeg (eq. 136): normalised to the destination segment's
    own volume, not the source's."""
    if volume_destination <= 0:
        return 0.0
    return conc_source * volume_source * frac_moving / volume_destination


def anadromous_return_biomass(biomass_departing_juvenile: float, mortality_frac: float, mean_weight_adult: float, mean_weight_juvenile: float) -> float:
    """Biomass_Loading,Adult (eq. 135b): biomass returning to freshwater
    from anadromous fish that survived their time at sea, scaled from
    juvenile to adult mean weight."""
    if mean_weight_juvenile <= 0:
        return 0.0
    return biomass_departing_juvenile * (1.0 - mortality_frac) * mean_weight_adult / mean_weight_juvenile


def anadromous_return_concentration(
    conc_departing_juvenile: float,
    depuration: float,
    days_offsite: float,
    mean_weight_juvenile: float,
    mean_weight_adult: float,
) -> float:
    """Conc_Loading,Adult (eq. 135c): chemical concentration in returning
    anadromous fish, depurated over their time off-site and diluted by
    growth."""
    if mean_weight_adult <= 0:
        return 0.0
    return (
        conc_departing_juvenile
        * (1.0 - depuration) ** days_offsite
        * mean_weight_juvenile
        / mean_weight_adult
    )
