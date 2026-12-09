# aquatox/nitrogen.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Nitrogen: nitrification, denitrification, ammonia ionization, manual 5.2.

``nitrification_rate`` (eq. 175) and ``denitrification_rate`` (eq. 176) both
cite "TCorr, see (59)" -- chapter 4's full Stroganov/O'Neill temperature
response (eq. 58-63), which needs ``Q10`` and a reference/acclimation
temperature ``TRef`` in addition to ``TOpt``/``TMax``. But the scenario
files' own appendix marks both of those "not utilized as a parameter by the
code" (``Q10_NotUsed``, ``TRef_NotUsed`` in every bundled ``ReminRecord``),
so the real, used parameter set only supports the simpler eq. (157) already
implemented in ``aquatox.remineralization`` for decomposition -- reused
here rather than the unimplementable eq. (58-63). This is the same kind of
manual-vs-data inconsistency as B4's Photoperiod (CLAUDE.md 5.15): resolved
by what the file can actually supply, not guessed, and documented in
CLAUDE.md 5.17 rather than silently picked.

Both rates also reuse ``do_correction`` (eq. 161-162), substituting each
process's own maximum rate (``KNitri``/``KDenitri``) the same way
decomposition substitutes ``DecayMax``. For denitrification the manual
itself states ``DOCorrection`` can exceed 1 (some substances decompose
*faster* anaerobically), which would make ``1 - DOCorrection`` in eq. (176)
negative -- physically, a rate cannot be, so ``denitrification_rate``
floors it at zero rather than propagating a negative rate.

``KDenitri`` in the file is two separate calibrated constants,
``KDenitri_Bot`` (sediment-water interface) and ``KDenitri_Wat`` (water
column), which the manual says are combined into "a bulk process" without
giving the combining formula. Summing them is this module's assumption,
not a documented one -- flagged in CLAUDE.md, not hidden.
"""
from __future__ import annotations

import math


def nitrification_rate(ammonia: float, k_nitri: float, do_corr: float, temp_corr: float, ph_corr: float) -> float:
    """Nitrify (eq. 175): ammonia -> nitrate, g/m3.d."""
    return k_nitri * do_corr * temp_corr * ph_corr * ammonia


def denitrification_rate(nitrate: float, k_denitri: float, do_corr: float, temp_corr: float, ph_corr: float) -> float:
    """Denitrify (eq. 176): nitrate -> free nitrogen (lost), g/m3.d.

    Low oxygen enhances denitrification, hence ``(1 - do_corr)`` rather than
    ``do_corr``; floored at 0.0 because the manual allows ``do_corr`` (eq.
    161-162) to exceed 1.0 for some substances, which would otherwise make
    this negative.
    """
    return max(0.0, k_denitri * (1.0 - do_corr) * temp_corr * ph_corr * nitrate)


def ammonia_ionization_fraction(temp_c: float, ph: float) -> float:
    """FracNH3 (eq. 177, 179): fraction of total ammonia that is un-ionized."""
    t_kelvin = temp_c + 273.15
    pkh = 0.09018 + 2729.92 / t_kelvin
    return 1.0 / (1.0 + 10.0 ** (pkh - ph))


def un_ionized_ammonia(ammonia: float, frac_nh3: float) -> float:
    """NH3 (eq. 178): the un-ionized portion of total ammonia."""
    return frac_nh3 * ammonia
