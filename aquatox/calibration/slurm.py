# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Packet RO1.2: time limits of batch jobs (Slurm).

A campaign longer than one job's time limit runs as a chain of jobs on the
same folder. Each job must stop *between* generations, so that no finished
work is lost and the next job continues where it left off:

* ``Deadline.may_start(gen)`` is polled before each generation. It allows
  the generation when the time left minus a safety margin covers
  ``factor`` x the longest of the last three generations (the first
  generation of a job is allowed while any time beyond the margin is left).
* ``Deadline.should_stop()`` is the hard brake inside a generation: a
  signal (Slurm's ``--signal=B:USR1@<s>`` forwarded by the batch script, or
  SIGTERM) or less than ``hard_margin`` seconds left. The engine then kills
  its workers; runs already finished stay in ``evaluations.jsonl``.

``EXIT_RESUME`` (75, EX_TEMPFAIL) is the exit code of a job that stopped
early on purpose: the batch script resubmits on it, never on another code.
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from typing import List, Optional

EXIT_DONE = 0
EXIT_FAILED = 1
EXIT_SPEC = 2
EXIT_REFUSED = 3
EXIT_RESUME = 75


def parse_slurm_time(text: str) -> Optional[float]:
    """Seconds of a Slurm duration: ``D-HH:MM:SS``, ``HH:MM:SS``, ``MM:SS``
    or ``SS``. None for ``UNLIMITED``, ``NOT_SET``, ``INVALID`` or empty."""
    t = (text or "").strip()
    if not t or not re.fullmatch(r"(\d+-)?\d+(:\d+){0,2}", t):
        return None
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
    parts = [int(x) for x in t.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts
    return float(days * 86400 + h * 3600 + m * 60 + s)


def slurm_time_left(job_id: Optional[str] = None) -> Optional[float]:
    """The running job's time left from ``squeue -o %L`` (None outside Slurm
    or when it cannot be read)."""
    job_id = job_id or os.environ.get("SLURM_JOB_ID")
    if not job_id:
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", str(job_id), "-o", "%L"], capture_output=True,
                             text=True, timeout=60).stdout
    except Exception:
        return None
    return parse_slurm_time(out.strip().splitlines()[0] if out.strip() else "")


def default_stop_signals() -> tuple:
    """SIGUSR1 and SIGTERM, those of them this platform defines."""
    return tuple(getattr(signal, n) for n in ("SIGUSR1", "SIGTERM") if hasattr(signal, n))


class Deadline:
    """See the module docstring. ``end`` is an epoch time or None (no limit)."""

    def __init__(self, end: Optional[float], *, margin: float = 300.0, factor: float = 1.3,
                 hard_margin: float = 60.0, clock=time.time, log=print):
        self.end, self.margin, self.factor, self.hard_margin = end, margin, factor, hard_margin
        self.clock, self.log = clock, log
        self.signalled: Optional[str] = None
        self.durations: List[float] = []
        self._last_start: Optional[float] = None
        self.stopped_for: Optional[str] = None

    @classmethod
    def from_time_left(cls, seconds: Optional[float], **kw) -> "Deadline":
        clock = kw.get("clock", time.time)
        return cls(None if seconds is None else clock() + seconds, **kw)

    # -- signals -----------------------------------------------------------
    def install_signal_handlers(self, signals=None) -> None:
        """Stop at the next safe point on ``signals``; by default SIGUSR1 (Slurm's
        warning) and SIGTERM, those of them the platform has (Windows has no
        SIGUSR1, so the default is read here, not when the module is imported)."""
        def on_signal(signum, frame):
            self.signalled = signal.Signals(signum).name
            self.log(f"received {self.signalled}: stopping at the next safe point")
        if signals is None:
            signals = default_stop_signals()
        for s in signals:
            signal.signal(s, on_signal)

    # -- decisions ---------------------------------------------------------
    def left(self) -> Optional[float]:
        return None if self.end is None else self.end - self.clock()

    def estimate(self) -> Optional[float]:
        """The time the next generation is budgeted for (None before the
        first finished one)."""
        if not self.durations:
            return None
        return self.factor * max(self.durations[-3:])

    def may_start(self, gen: int) -> bool:
        now = self.clock()
        if self._last_start is not None:
            self.durations.append(now - self._last_start)
            self._last_start = None
        if self.signalled:
            self.stopped_for = f"signal {self.signalled}"
            return False
        left = self.left()
        if left is not None:
            need = self.margin + (self.estimate() or 0.0)
            if left < need:
                self.stopped_for = (f"generation {gen} needs ~{need:.0f} s with the margin, "
                                    f"{left:.0f} s left in this job")
                return False
        self._last_start = now
        return True

    def should_stop(self) -> bool:
        if self.signalled:
            self.stopped_for = self.stopped_for or f"signal {self.signalled}"
            return True
        left = self.left()
        if left is not None and left < self.hard_margin:
            self.stopped_for = self.stopped_for or f"hard margin: {left:.0f} s left"
            return True
        return False
