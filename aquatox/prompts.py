# aquatox/prompts.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Interactive-prompt gate.

The scenario file written by the Windows AQUATOX GUI already contains the
model, the parameters, the forcing-mode flags and the run control, so a run
needs no answers from a human. Unattended runs -- batch jobs, the test suite,
and the parameter optimization this project exists for -- cannot supply any.

Prompting is therefore off by default. ``enable()`` turns it back on for
someone driving the model by hand.
"""
from __future__ import annotations

INTERACTIVE = False


class MissingScenarioData(RuntimeError):
    """A value was needed that the scenario file does not provide.

    Raised instead of prompting when running non-interactively, so a missing
    input fails loudly at the point of need rather than silently becoming a
    default or hanging on a read from a closed stdin.
    """


def enable(flag: bool = True) -> None:
    global INTERACTIVE
    INTERACTIVE = bool(flag)


def ask(prompt: str, default: str = "") -> str:
    """Read an answer, or return ``default`` when not interactive.

    The callers treat an empty answer as "accept the default derived from the
    scenario file", so the non-interactive path reproduces exactly what
    pressing Enter would have done.
    """
    if not INTERACTIVE:
        return default
    return input(prompt)


def note(*args, **kwargs) -> None:
    """Print, but only when a human is there to read it."""
    if INTERACTIVE:
        print(*args, **kwargs)


def require(what: str):
    """Fail with a message naming the value the scenario file is missing."""
    raise MissingScenarioData(
        f"{what.strip().rstrip(':')} is not present in the scenario file. "
        "Run with --interactive to supply it by hand, or fix the scenario export."
    )
