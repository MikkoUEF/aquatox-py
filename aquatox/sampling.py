# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Sampling designs for the calibration tools: the Latin hypercube."""
from __future__ import annotations

import random
from typing import List, Sequence, Tuple


def latin_hypercube(ranges: Sequence[Tuple[float, float]], n: int, rng: random.Random) -> List[List[float]]:
    """n points, each coordinate's n strata hit once (uniform inside the
    stratum), coordinates paired by independent random permutations."""
    cols = []
    for lo, hi in ranges:
        perm = list(range(n))
        rng.shuffle(perm)
        cols.append([lo + (k + rng.random()) / n * (hi - lo) for k in perm])
    return [list(row) for row in zip(*cols)]
