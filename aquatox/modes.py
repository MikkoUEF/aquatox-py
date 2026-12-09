# aquatox/modes.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""The model mode (packet H13, CLAUDE.md 5.102).

``"aquatox"`` (the default) reproduces AQUATOX 3.2 as Windows runs it,
including its stoichiometric draws on dissolved N and P (5.99). ``"corrected"``
keeps nutrients conserved: no process takes dissolved N or P from the water to
make up the difference between two compartments' nutrient-to-organic ratios
(``nutrient_cycling``, ``foodweb``, ``state``, ``photosynthesis``). Corrected
behaviour is reachable only through this switch; a result in it is not
comparable with Windows and should not be written back to a Windows study
without saying so (``scenario_writer`` warns).
"""
from __future__ import annotations

import warnings

AQUATOX = "aquatox"
CORRECTED = "corrected"
MODES = (AQUATOX, CORRECTED)


class CorrectedModeWarning(UserWarning):
    """A Corrected-mode result is being written where Windows will read it."""


def check(mode: str | None) -> str:
    """``mode`` validated (None is the default, ``"aquatox"``)."""
    if mode is None:
        return AQUATOX
    if mode not in MODES:
        raise ValueError(f"model mode must be one of {MODES}, not {mode!r}")
    return mode


def is_corrected(env) -> bool:
    return getattr(env, "model_mode", AQUATOX) == CORRECTED


def set_mode(sim, mode: str | None) -> None:
    """Set ``mode`` on a ``Simulation``'s environment (and its hypolimnion's,
    when one exists; a hypolimnion made later copies the epilimnion's)."""
    mode = check(mode)
    if mode == AQUATOX and vertical_dispersion_of(sim.env) != VD_AQUATOX:
        raise ValueError(_VD_AQUATOX_ONLY.format(vertical_dispersion_of(sim.env)))
    sim.env.model_mode = mode
    hypo = getattr(sim, "hypo_env", None)
    if hypo is not None:
        hypo.model_mode = mode


#: Packet R4: the dynamic diagenesis layer 1's integration method
#: (``diagenesis.LAYER1_SOLVERS``). "explicit" is the default in both modes.
EXPLICIT, EXPONENTIAL = "explicit", "exponential"
LAYER1_SOLVERS = (EXPLICIT, EXPONENTIAL)


def check_layer1_solver(name: str | None) -> str:
    name = EXPLICIT if name is None else name
    if name not in LAYER1_SOLVERS:
        raise ValueError(f"layer1_solver must be one of {LAYER1_SOLVERS}, not {name!r}")
    return name


def set_layer1_solver(sim, name: str | None) -> None:
    """Set the layer-1 method on a ``Simulation``'s diagenesis model (and its
    hypolimnion's; a hypolimnion made later copies the epilimnion's model).
    Has no effect on a study without diagenesis or with a steady layer 1."""
    name = check_layer1_solver(name)
    for env in (sim.env, getattr(sim, "hypo_env", None)):
        if env is None:
            continue
        env.layer1_solver = name
        diag = getattr(env, "diagenesis", None)
        if diag is not None:
            diag.layer1_solver = name


def layer1_solver_of(env) -> str:
    diag = getattr(env, "diagenesis", None)
    return getattr(diag, "layer1_solver", EXPLICIT) if diag is not None else getattr(env, "layer1_solver", EXPLICIT)


#: Packet VD1: the epilimnion-hypolimnion dispersion of a dynamically
#: stratified single segment (``hypolimnion.vertical_dispersion``).
#: "aquatox" (the default): Windows' CalcVertDispersion, the retention-time
#: formula up to 180 d, else eq. 19; "temperature": eq. 19 whatever the
#: retention time; a positive number: that constant, m2/d, while stratified.
#: Anything but "aquatox" is Corrected mode only.
VD_AQUATOX, VD_TEMPERATURE = "aquatox", "temperature"
VERTICAL_DISPERSIONS = (VD_AQUATOX, VD_TEMPERATURE)
_VD_AQUATOX_ONLY = ("vertical_dispersion {!r} is Corrected mode only (--mode corrected); "
                    "Aquatox mode keeps Windows' CalcVertDispersion (\"aquatox\")")


def check_vertical_dispersion(value) -> "str | float":
    """``value`` validated: "aquatox" (also for None), "temperature", or a
    positive, finite number of m2/d (a numeric string is read as one)."""
    import math

    if value is None:
        return VD_AQUATOX
    if isinstance(value, bool):
        raise ValueError(f"vertical_dispersion must be one of {VERTICAL_DISPERSIONS} or a positive "
                         f"number of m2/d, not {value!r}")
    if isinstance(value, str):
        name = value.strip().lower()
        if name in VERTICAL_DISPERSIONS:
            return name
        try:
            value = float(name)
        except ValueError:
            raise ValueError(f"vertical_dispersion must be one of {VERTICAL_DISPERSIONS} or a positive "
                             f"number of m2/d, not {value!r}") from None
    if isinstance(value, (int, float)):
        value = float(value)
        if math.isfinite(value) and value > 0:
            return value
    raise ValueError(f"vertical_dispersion must be one of {VERTICAL_DISPERSIONS} or a positive "
                     f"number of m2/d, not {value!r}")


def vertical_dispersion_text(value) -> str:
    """The setting as written in headers, manifests and cache keys:
    "aquatox", "temperature" or the number with ``:g`` ("1", "0.3")."""
    value = check_vertical_dispersion(value)
    return value if isinstance(value, str) else f"{value:g}"


def set_vertical_dispersion(sim, value) -> None:
    """Set the dispersion on a ``Simulation``'s environment (and its
    hypolimnion's, when one exists). ``ValueError`` for anything but
    "aquatox" in Aquatox mode: set the mode first."""
    value = check_vertical_dispersion(value)
    if value != VD_AQUATOX and not is_corrected(sim.env):
        raise ValueError(_VD_AQUATOX_ONLY.format(vertical_dispersion_text(value)))
    for env in (sim.env, getattr(sim, "hypo_env", None)):
        if env is not None:
            env.vertical_dispersion_setting = value


def vertical_dispersion_of(env) -> "str | float":
    return getattr(env, "vertical_dispersion_setting", VD_AQUATOX)


def header_line(mode: str | None) -> str:
    """The first line of an output file: ``# model_mode: <mode>``."""
    return f"# model_mode: {check(mode)}"


def warn_if_corrected(mode: str | None, target) -> None:
    if check(mode) == CORRECTED:
        warnings.warn(
            f"writing a Corrected-mode result to {target}: Windows AQUATOX runs it in its own "
            "(Aquatox) mode and will not reproduce it",
            CorrectedModeWarning, stacklevel=3,
        )
