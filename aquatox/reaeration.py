# aquatox/reaeration.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Reaeration coefficient, manual 5.5 -- eq. (191)-(198). Written to
unblock packet E4's volatilization (eq. 328's ``KReaer``), which needed
this and had no other caller in the project yet.

Only ``KReaer`` itself (eq. 192-198) is implemented here, not eq. (187)-
(190) (the ``Oxygen`` state variable's own mass balance, still a Stage-1
placeholder, `aquatox.state.Oxygen`) or eq. (199) (``O2Sat``, oxygen
saturation) -- eq. (199) needs ``Altitude``, a driver that does not exist
anywhere in this project (checked directly: no `Environment` field, no
parser, zero grep hits), so it is left out rather than guessed. Neither
``Oxygen.rate()`` nor ``O2Sat`` block volatilization's use of ``KReaer``.

Ice-cover zeroing ("Reaeration is set to zero if ice cover is expected")
is not implemented here either -- this project already has a working
ice-cover signal (`aquatox.light.ice_cover_transmission`, applied at
`aquatox.core.Simulation.run` to zero the wind driver under ice,
CLAUDE.md 5.19) and the caller is expected to reuse that existing
signal rather than duplicate it inside this pure equation library.
"""
from __future__ import annotations


def k_reaer_standing(wind: float, thick: float) -> float:
    """KReaer for standing water (eq. 192): minimum transfer velocity
    plus the effect of wind, divided by mixed-layer thickness."""
    if thick <= 0:
        return 0.0
    return (4e-4 + 4e-5 * wind ** 2) * 864.0 / thick


TRANSITION_VELOCITY = 0.518  # m/s, eq. 193's own stated threshold


def transition_depth(vel: float) -> float:
    """TransitionDepth (eq. 193-194): the depth above which streams use
    the O'Connor-Dobbins equation, below which they use Churchill's."""
    if vel < TRANSITION_VELOCITY:
        return 0.0
    return 4.411 * vel ** 2.9135


def k_reaer_stream(vel: float, depth: float) -> float:
    """KReaer for streams (eq. 195-197): the WASP5 decision rules
    (Covar 1978, cited in Bowie et al. 1985) selecting among Owens et
    al. (1964), O'Connor and Dobbins (1958), Churchill et al. (1962),
    and Krenkel and Orlob (1962) by depth and the eq. (193)-(194)
    transition depth. ``vel`` in m/s, ``depth`` in m."""
    if depth <= 0:
        return 0.0
    if depth < 0.06:
        # eq. (197): Krenkel and Orlob, extremely shallow (flume) data.
        # U in ft/s, H in ft, Slope defaults to 0 (no channel-slope
        # driver exists in this project, same gap as B1/B2's Manning
        # method -- CLAUDE.md 5.11/5.13), so this branch always
        # evaluates to 0 until that data exists.
        u_fps = vel * 3.28084
        h_ft = depth * 3.28084
        slope = 0.0
        return 234.0 * (u_fps * slope) ** 0.408 / h_ft ** 0.66
    if depth < 0.61:
        # eq. (195): Owens et al. (1964).
        return 5.349 * vel ** 0.67 * depth ** -1.85
    td = transition_depth(vel)
    if depth > td:
        # eq. (195b, unlabeled in the manual between 195 and 196):
        # O'Connor and Dobbins (1958).
        return 3.93 * vel ** 0.50 * depth ** -1.50
    # eq. (196): Churchill et al. (1962).
    return 5.049 * vel ** 0.97 * depth ** -1.67


def k_reaer_20(wind: float, thick: float, vel: float | None, depth: float | None) -> float:
    """KReaer at 20 deg C (eq. 192, 195-197): the standing-water (wind)
    estimate, or the stream (velocity/depth) estimate when current data
    is available and its reaeration exceeds the wind-driven estimate --
    "if reaeration due to wind exceeds that due to current velocity, the
    equation for standing water is used" (manual, p.187)."""
    standing = k_reaer_standing(wind, thick)
    if vel is None or depth is None:
        return standing
    stream = k_reaer_stream(vel, depth)
    return max(standing, stream)


REAERATION_THETA = 1.024  # eq. 198's own stated temperature coefficient


def k_reaer_temperature_corrected(k_reaer_20_value: float, temperature: float) -> float:
    """KReaer_T (eq. 198): adjusted from the 20 deg C reference to
    ambient water temperature."""
    return k_reaer_20_value * REAERATION_THETA ** (temperature - 20.0)


def k_reaer(wind: float, thick: float, temperature: float, vel: float | None = None, depth: float | None = None) -> float:
    """KReaer (eq. 192-198), fully assembled: the standing-water/stream
    selection followed by the eq. (198) temperature correction. Ice-cover
    zeroing is the caller's responsibility (see module docstring)."""
    k20 = k_reaer_20(wind, thick, vel, depth)
    return k_reaer_temperature_corrected(k20, temperature)
