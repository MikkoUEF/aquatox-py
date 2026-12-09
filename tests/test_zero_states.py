"""Packet "H8 zero states / KPO4" (docs/packet_H8_zero_states_kpo4.md,
CLAUDE.md 5.66): Windows' nutrient-limit rules, its error-test threshold
and its zero-state clamps, checked against the AQUATOX 3.2 source."""
import time
from datetime import datetime
from pathlib import Path

import pytest

from aquatox import photosynthesis as ps
from aquatox import solver as sv
from aquatox.core import Simulation

ROOT = Path(__file__).resolve().parent.parent


def test_windows_constants():
    assert sv.TINY == 5e-19
    assert sv.STAGE_TINY == 5e-19
    assert sv.VSMALL == 1e-10
    assert ps.SMALL == 1e-6


def test_limit_below_small_is_zero():
    assert ps.nutrient_limit(1e-9, 0.01) == 0.0
    assert ps.nutrient_limit(0.0, 0.01) == 0.0
    assert ps.nutrient_limit(0.005, 0.005) == pytest.approx(0.5)


def test_co2_limit_below_small_is_zero():
    assert ps.co2_limit(5e-7, 0.5) == 0.0
    assert ps.co2_limit(1.0, 0.5) == pytest.approx(0.27 / 0.77)


def test_component_with_tiny_scale_is_not_error_tested():
    """AdaptiveStep tests a component only when |YScale| > VSmall. A state
    near 1e-12 whose rate swings within the step would otherwise force the
    step down to ~0.06 d (checked by setting VSMALL to 0); with the rule,
    the full step is accepted."""
    import math

    def f(t, y):
        return [-0.1 * y[0], 1e-11 * math.sin(40 * t)]

    result = sv.adaptive_step(f, 0.0, [1.0, 1e-12], 1.0, 1e-3, 1e-10, h_max=1.0)
    assert result.step_used == pytest.approx(1.0)


def test_negative_state_is_zeroed_before_the_step():
    """Integrate's CheckZeroState before each step's first derivative sets a
    negative state to 0.0 (Numerical.inc; its Tiny is commented out there,
    unlike the stage clamp in TryRKStep)."""
    seen = []

    def f(t, y):
        seen.append(list(y))
        return [0.0, 0.0]

    sv.adaptive_step(f, 0.0, [-1e-12, 2.0], 1.0, 1e-3, 1e-10)
    assert seen[0][0] == 0.0


def test_stage_states_below_tiny_are_zeroed():
    """TryRKStep's CheckZeroStateAllSVs: a trial state below Tiny is 0.0
    when stages 2-6 evaluate the derivative."""
    seen = []

    def f(t, y):
        seen.append(y[0])
        return [-1.0]

    sv.cash_karp_step(f, 0.0, [1e-19], 1.0, zero_floor=True)
    assert all(v == 0.0 for v in seen[1:])


