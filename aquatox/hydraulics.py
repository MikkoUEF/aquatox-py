# aquatox/hydraulics.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Velocity and washout, manual 3.2 and 3.3.

Velocity (eq. 15-16) needs a cross-sectional area (``XSecArea``) that none of
the six bundled scenarios supply, under that name or any other -- the manual
gives a closed form for it only for estuaries (eq. 449, ``Depth * Width``,
chapter 10, out of scope for this project), and general streams are left to
whatever the GUI's channel geometry inputs would have produced. Those are
the same ``CLength``/``Width``/``Slope`` fields already found missing for
Skensved's Manning volume method (CLAUDE.md 5.11) -- this is not a new,
separate gap, it is the same one surfacing in a second equation. So
``run_velocity`` takes ``xsec_area`` as a plain argument rather than reading
it from ``Environment``: there is no scenario field to read it from yet, and
inventing one would violate CLAUDE.md rule 1.

Washout (eq. 17) needs no such missing input -- only discharge and volume,
which every scenario already supplies -- so it is fully usable today. It has
no caller yet, because the state-variable ``rate()`` methods that would use
it (nutrients, floating biota, dissolved toxicants -- chapters 4, 5 and 8)
are still placeholders. Implemented and tested standalone now, the same way
``aquatox.solver``'s Cash-Karp step predated ``ODESolver.integrate`` calling
it, and ``aquatox.morphometry``'s ``habitat_limit`` predates chapter 4.
"""
from __future__ import annotations

from typing import Tuple

# Table 4: (discharge upper bound m3/d, run factor, riffle factor, pool
# factor). Run's factor is always 1.0: eq. 15 computes the run velocity
# directly, and Table 4 only converts it to riffle and pool velocities.
_TABLE_4: Tuple[Tuple[float, float, float, float], ...] = (
    (2.59e5, 1.0, 1.6, 0.36),
    (5.18e5, 1.0, 1.3, 0.46),
    (7.77e5, 1.0, 1.1, 0.56),
    (float("inf"), 1.0, 1.0, 0.66),
)


def average_flow(inflow: float, discharge: float) -> float:
    """AvgFlow (eq. 16), m3/d: the mean of inflow and discharge."""
    return (inflow + discharge) / 2.0


def run_velocity(avg_flow: float, xsec_area: float) -> float:
    """Velocity (eq. 15), cm/s, for the run of the reach.

    ``avg_flow`` is m3/d (eq. 16), ``xsec_area`` is m2. Zero or negative
    cross-sectional area returns 0.0 rather than dividing by it.
    """
    if xsec_area <= 0:
        return 0.0
    return (avg_flow / xsec_area) * (1.0 / 86400.0) * 100.0


def habitat_velocity_factors(discharge: float) -> Tuple[float, float, float]:
    """Table 4: (run, riffle, pool) conversion factors for this discharge.

    ``discharge`` is m3/d. Factors convert the run velocity (eq. 15) to the
    riffle or pool velocity: riffles are relatively faster at low flow and
    pools relatively slower, converging as discharge increases.
    """
    for upper_bound, run_f, riffle_f, pool_f in _TABLE_4:
        if discharge < upper_bound:
            return run_f, riffle_f, pool_f
    return _TABLE_4[-1][1:]


def habitat_weighted_velocity(
    run_vel: float,
    discharge: float,
    pct_run: float,
    pct_riffle: float,
    pct_pool: float,
) -> float:
    """Site-wide velocity, weighted by riffle/run/pool habitat percentages.

    Manual 3.2: "Each animal and plant is exposed to a weighted average
    water velocity depending on its location within the three habitats."
    ``pct_run``/``pct_riffle``/``pct_pool`` are percentages (0-100), from
    ``Environment.pct_run`` etc. (manual 3.1's habitat disaggregation).
    """
    run_f, riffle_f, pool_f = habitat_velocity_factors(discharge)
    return (
        pct_run / 100.0 * run_vel * run_f
        + pct_riffle / 100.0 * run_vel * riffle_f
        + pct_pool / 100.0 * run_vel * pool_f
    )


def washout_rate(state_value: float, discharge: float, volume: float) -> float:
    """Washout (eq. 17): loss to downstream transport, same units as
    ``state_value`` per day. ``discharge`` and ``volume`` are m3/d and m3.
    A zero or negative discharge washes nothing out (TStateVariable.Washout:
    ``If Disch < Small then Washout := 0``); the constant-volume method can
    derive a negative discharge from a negative inflow (CLAUDE.md 5.34),
    which used to add biomass."""
    if volume <= 0 or discharge <= 0:
        return 0.0
    return (discharge / volume) * state_value


def record_washout(env, name: str, value: float) -> float:
    """Keep a state's Washout of this derivative evaluation in
    ``env.washout`` (what a linked segment hands downstream, CLAUDE.md
    5.86); returns ``value``. Environments without the ledger are left
    alone."""
    ledger = getattr(env, "washout", None)
    if isinstance(ledger, dict):
        ledger[name] = value
    return value
