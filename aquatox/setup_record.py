# aquatox/setup_record.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Run control read from the scenario file's SetupRecord block.

The Windows AQUATOX GUI writes the whole model to one .txt file, and that
includes how the run itself should be performed: the simulation period, the
reporting interval and the solver settings. Nothing here needs to be supplied
on the command line or in a separate configuration file -- see
AQUATOX 3.2 Technical Documentation section 2.1.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, Optional

# Pascal/Delphi TDateTime day zero. Delphi counts days from 1899-12-30, so
# serial 33604 is 1992-01-01.
PASCAL_EPOCH = datetime(1899, 12, 30)

# Defaults used only when the scenario file omits a field. These are fallbacks
# taken from the values the bundled scenarios carry, NOT values the manual
# prescribes: section 2.1 gives no default for StoreStepSize, MinStepSize or
# FixStepSize, and the relative error it mentions is "usually between 0.005 and
# 0.01", which is looser than the 0.001 used here. A scenario's own SetupRecord
# always overrides these.
DEFAULT_RELATIVE_ERROR = 0.001
DEFAULT_STORE_STEP_SIZE = 1.0
DEFAULT_MIN_STEP_SIZE = 1e-10
DEFAULT_FIX_STEP_SIZE = 0.1


def pascal_to_datetime(serial: float) -> datetime:
    """Convert a Delphi TDateTime serial number to a datetime."""
    return PASCAL_EPOCH + timedelta(days=float(serial))


def datetime_to_pascal(when: datetime) -> float:
    """Inverse of :func:`pascal_to_datetime`."""
    return (when - PASCAL_EPOCH).total_seconds() / 86400.0


@dataclass
class SetupRecord:
    """The contents of the scenario file's ``SetupRecord`` block.

    Attributes mirror the field names in the file. ``first_day`` and
    ``last_day`` are converted from Pascal serials to datetimes; everything
    else is kept in the units the file uses (days, or a bare flag).
    """

    first_day: Optional[datetime] = None
    last_day: Optional[datetime] = None
    store_step_size: float = DEFAULT_STORE_STEP_SIZE   # reporting interval, days
    min_step_size: float = DEFAULT_MIN_STEP_SIZE       # smallest integrator step, days
    relative_error: float = DEFAULT_RELATIVE_ERROR     # RK45 error tolerance
    fix_step_size: float = DEFAULT_FIX_STEP_SIZE       # used when use_fix_step_size
    use_fix_step_size: bool = False                    # TRUE -> constant step
    step_size_in_days: bool = True
    average_output: bool = False
    spinup_mode: bool = False
    flags: Dict[str, bool] = field(default_factory=dict)
    numbers: Dict[str, float] = field(default_factory=dict)

    @property
    def duration_days(self) -> Optional[float]:
        if self.first_day is None or self.last_day is None:
            return None
        return (self.last_day - self.first_day).total_seconds() / 86400.0


_BLOCK_RE = re.compile(r'"SetupRecord":\s*\{')
_NUMBER_RE = re.compile(r'"([A-Za-z_][A-Za-z0-9_]*)":\s*(-?\d+\.?\d*[eE][-+]?\d+|-?\d+\.\d*|-?\d+)\s*$')
_FLAG_RE = re.compile(r'"([A-Za-z_][A-Za-z0-9_]*)":\s*(TRUE|FALSE)\s*$')


def _extract_setup_block(text: str) -> Optional[str]:
    """Return the raw text of the ``SetupRecord`` block, or None."""
    match = _BLOCK_RE.search(text)
    if match is None:
        return None
    lines = text[match.start():].splitlines()
    depth = 0
    buffer: list[str] = []
    for line in lines:
        buffer.append(line)
        depth += line.count("{") - line.count("}")
        if depth <= 0 and len(buffer) > 1:
            break
    return "\n".join(buffer)


def parse_setup_record(text: str) -> SetupRecord:
    """Parse the ``SetupRecord`` block out of a scenario file's text.

    Unknown numeric and boolean fields are retained in ``numbers`` and
    ``flags`` rather than discarded, so later phases can use them without
    another parser change. A missing block yields a SetupRecord of defaults.
    """
    record = SetupRecord()
    block = _extract_setup_block(text)
    if block is None:
        return record

    numbers: Dict[str, float] = {}
    flags: Dict[str, bool] = {}
    for line in block.splitlines():
        stripped = line.strip()
        flag_match = _FLAG_RE.match(stripped)
        if flag_match:
            # The file can repeat a key; the first occurrence wins.
            flags.setdefault(flag_match.group(1), flag_match.group(2) == "TRUE")
            continue
        number_match = _NUMBER_RE.match(stripped)
        if number_match:
            try:
                numbers.setdefault(number_match.group(1), float(number_match.group(2)))
            except ValueError:
                continue

    if "FirstDay" in numbers:
        record.first_day = pascal_to_datetime(numbers["FirstDay"])
    if "LastDay" in numbers:
        record.last_day = pascal_to_datetime(numbers["LastDay"])

    record.store_step_size = numbers.get("StoreStepSize", DEFAULT_STORE_STEP_SIZE)
    record.min_step_size = numbers.get("MinStepSize", DEFAULT_MIN_STEP_SIZE)
    record.relative_error = numbers.get("RelativeError", DEFAULT_RELATIVE_ERROR)
    record.fix_step_size = numbers.get("FixStepSize", DEFAULT_FIX_STEP_SIZE)
    record.use_fix_step_size = flags.get("UseFixStepSize", False)
    record.step_size_in_days = flags.get("StepSizeInDays", True)
    record.average_output = flags.get("AverageOutput", False)
    record.spinup_mode = flags.get("Spinup_Mode", False)
    record.numbers = numbers
    record.flags = flags
    return record
