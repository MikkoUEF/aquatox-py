# aquatox/remineralization.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Detritus: colonization and decomposition, manual 5.1.

Refractory detritus does not decompose directly; microbes colonize it
(converting it to labile detritus) at a nitrogen-, temperature-, pH- and
oxygen-limited rate (eq. 156-159). Labile detritus then decomposes at a
similarly limited rate (eq. 160-164), releasing the nutrients chapters
5.2-5.4 (nitrogen, phosphorus, oxygen) account for -- not yet implemented,
so this module only removes mass from detritus, it does not yet credit it
to Ammonia/Phosphorus/Oxygen. That is packets C2-C4's job.

``temperature_correction`` (eq. 157), ``do_correction`` (eq. 161-162) and
``ph_correction`` (eq. 163-164) are written for reuse: the manual says
temperature and DO correction are "also used for colonization" with the
same formula as decomposition, just substituting ``ColonizeMax`` for
``DecayMax``, and pH correction is a generic suboptimal-range curve chapter
8's chemical-fate equations reuse too (not implemented yet, but the
function is generic on purpose).

All constants and site parameters are cross-checked against real scenario
data, not invented: the manual states some as fixed defaults (``MinN``,
``HalfSatN``, ``KAnaerobic``, ``HalfSatO``) rather than file-configurable
site parameters, and the file-configurable ones (``DecayMax_Lab``,
``DecayMax_Refr``/``ColonizeMax``, ``TOpt``, ``TMax``, ``pHMin``, ``pHMax``)
come from each scenario's own ``ReminRecord`` block.
"""
from __future__ import annotations

import math

# Manual-stated fixed defaults, not file-configurable site parameters.
MIN_N = 0.1          # g/m3, eq. 158
HALF_SAT_N = 0.15    # g/m3, eq. 158
K_ANAEROBIC = 0.3    # g/m3.d, eq. 161-162 -- "set to 0.3 for microbial degradation of sediments"
HALF_SAT_O_WATER = 0.5      # g/m3, eq. 162
HALF_SAT_O_SEDIMENT = 8.0   # g/m3, eq. 162


def temperature_correction(temp: float, t_opt: float, t_max: float) -> float:
    """DecTCorr (eq. 157): the ambient-temperature correction shared by
    colonization and decomposition. 0.0 above ``t_max``."""
    if temp > t_max:
        return 0.0
    theta = 1.047 if temp >= 19.0 else 1.185 - 0.00729 * temp
    return theta ** (temp - t_opt)


def nitrogen_limitation(ammonia: float, nitrate: float, min_n: float = MIN_N, half_sat_n: float = HALF_SAT_N) -> float:
    """NLimit (eq. 158-159): nitrogen limitation on colonization only, as
    printed. Not called: AQUATOX's source comments it out (NLimit = 1 in
    TDetritus.Colonization), and Windows follows the source. CLAUDE.md 5.48."""
    n = ammonia + nitrate
    denominator = n - min_n + half_sat_n
    if denominator <= 0:
        return 0.0
    return max(0.0, (n - min_n) / denominator)


def ph_correction(ph: float, ph_min: float, ph_max: float) -> float:
    """pHCorr (eq. 163-164): 1.0 within [pHMin, pHMax], decaying
    exponentially outside it."""
    if ph < ph_min:
        return math.exp(ph - ph_min)
    if ph > ph_max:
        return math.exp(ph_max - ph)
    return 1.0


def do_correction(oxygen: float, max_rate: float, k_anaerobic: float = K_ANAEROBIC, half_sat_o: float = HALF_SAT_O_WATER) -> float:
    """DOCorrection (eq. 161-162). ``max_rate`` is DecayMax for
    decomposition or ColonizeMax for colonization -- the manual reuses this
    same formula for both, substituting the rate in question. Use
    ``HALF_SAT_O_SEDIMENT`` for sedimented/buried detritus."""
    if max_rate <= 0 or oxygen < 0:
        return 1.0
    factor = oxygen / (half_sat_o + oxygen)
    return factor + (1.0 - factor) * (k_anaerobic / max_rate)


def colonization_rate(
    refr_detr: float,
    colonize_max: float,
    temp_corr: float,
    n_limit: float,
    ph_corr: float,
    do_corr: float,
) -> float:
    """Colonization (eq. 156): refractory -> labile, g/m3.d."""
    return colonize_max * temp_corr * n_limit * ph_corr * do_corr * refr_detr


def decomposition_rate(
    detritus: float,
    decay_max: float,
    do_corr: float,
    temp_corr: float,
    ph_corr: float,
) -> float:
    """Decomposition (eq. 160): microbial loss of labile detritus, g/m3.d."""
    return decay_max * do_corr * temp_corr * ph_corr * detritus
