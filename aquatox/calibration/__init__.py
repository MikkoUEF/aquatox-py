# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Calibration tools: campaign specs (``spec``), the engine (``engine``: Morris screening,
Latin hypercube, NSGA-II, differential evolution) and a resumable batch runner
(``batch``; ``python -m aquatox.calibration.batch check|run``). Every run can be stored in an
evaluation database (``aquatox.evaldb``). Install with ``pip install aquatox-py[calibration]``."""

#: The default worker limit a spec is checked against (``batch check --workers`` raises it).
MAX_WORKERS = 32
