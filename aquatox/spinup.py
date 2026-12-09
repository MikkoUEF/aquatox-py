# aquatox/spinup.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Spin-up: start a run from the model's own state after running its period
(or part of it) again, instead of from the study's initial conditions.

A study's initial conditions (sediment stocks, diagenesis layers, organisms)
are often far from what the forcing sustains, and the first years of a run
are then a drift towards it. Spin-up runs the period's own forcing for
``years`` years before the evaluation run, on the same simulation objects,
so every state carries over exactly as in a continuous run: the water
column, the hypolimnion while it exists, the sediment layers, the
diagenesis layers, organisms and the water volume. Each spin-up pass starts
again at the study's first day; a pass shorter than the period ends on an
anniversary of the first day, so the season continues across the jump.

The forcing of the evaluation run is the period's own, unchanged. What a
fresh run initialises at its first day (the 60-day sediment and oxygen
histories, MaxDailyLight and ZOpt, the mean discharge, layer 1's first-row
SOD) is initialised again at the start of every pass, as at a normal start.

The N and P budget (``aquatox.budget``) is off during spin-up and covers
the evaluation run only; ``on_pass(i, end, "start"|"end")`` lets a caller
look at each pass (e.g. start a budget of its own; at "end" the pass's rows
are still there).

Default 0 years: no spin-up, results unchanged.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Callable, List, Optional


def _anniversary(first: datetime, years: int) -> datetime:
    try:
        return first.replace(year=first.year + years)
    except ValueError:            # 29 February
        return first.replace(year=first.year + years, day=28)


def spinup_days(first: datetime, years: float) -> int:
    """Days of spin-up: whole years by the calendar from ``first``,
    a fraction of a year as 365.25 days."""
    if years < 0:
        raise ValueError(f"spin-up years must be >= 0, got {years}")
    whole = int(years)
    days = (_anniversary(first, whole) - first).days
    return days + int(round((years - whole) * 365.25))


def spinup_passes(first: datetime, last: datetime, years: float) -> List[datetime]:
    """The end date of each spin-up pass: whole passes of the period
    ``first``..``last`` while they fit, then a shorter one from ``first``.
    When the period and ``years`` are whole years the passes are counted in
    calendar years, so the shorter pass ends on an anniversary of ``first``
    (a leap day does not shift it); otherwise in days (``spinup_days``)."""
    if last <= first:
        raise ValueError(f"spin-up needs a period: {first:%d.%m.%Y} .. {last:%d.%m.%Y}")
    if years < 0:
        raise ValueError(f"spin-up years must be >= 0, got {years}")
    period_years = last.year - first.year
    if float(years).is_integer() and period_years > 0 and _anniversary(first, period_years) == last:
        whole, rest = divmod(int(years), period_years)
        return [last] * whole + ([_anniversary(first, rest)] if rest else [])
    left = spinup_days(first, years)
    period = (last - first).days
    ends = []
    while left > 0:
        n = min(left, period)
        ends.append(first + timedelta(days=n))
        left -= n
    return ends


@contextmanager
def budget_paused():
    """No N/P budget (aquatox.budget / p_audit) while spinning up; the one
    active before is restored afterwards. A caller's ``on_pass`` may start
    its own inside."""
    from . import p_audit as _pa
    saved = _pa.ACTIVE
    _pa.ACTIVE = None
    try:
        yield
    finally:
        _pa.ACTIVE = saved


def clear_outputs(sim) -> None:
    """Forget a simulation's recorded rows (the spin-up's), keep its state."""
    for name in ("_outputs", "_instant_outputs", "hypo_outputs", "algal_diagnostics", "animal_diagnostics"):
        getattr(sim, name).clear()


def spin_up(sim, years: float, last_day: Optional[datetime] = None,
            on_pass: Optional[Callable[[int, datetime, str], None]] = None,
            first_day: Optional[datetime] = None) -> List[datetime]:
    """Spin up one ``Simulation`` in place: run its period (``first_day`` ..
    ``last_day``, default the file's FirstDay and LastDay) for ``years``
    years, then clear the recorded rows. ``on_pass(i, end, "start"|"end")``
    around each pass. Returns the passes' end dates."""
    if not years:
        return []
    setup = sim.env.setup
    first = first_day or setup.first_day
    last = last_day or setup.last_day
    ends = spinup_passes(first, last, years)
    with budget_paused():
        for i, end in enumerate(ends):
            if on_pass is not None:
                on_pass(i, end, "start")
            sim.run(time_end=end, time_start=first)
            if on_pass is not None:        # before the rows are cleared
                on_pass(i, end, "end")
            clear_outputs(sim)
    return ends
