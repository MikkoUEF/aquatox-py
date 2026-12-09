"""Loading slots, oxygen's NoLoadOrWash and a segment whose water runs out
(CLAUDE.md 5.86)."""
from datetime import datetime
from pathlib import Path

import pytest

from aquatox.loadings import LoadingSlot

ROOT = Path(__file__).resolve().parent.parent


def _env():
    from aquatox.core import Environment
    return Environment(volume=1.0, area=1.0, depth_mean=1.0, depth_max=2.0, inflow_series={}, outflow_series={})


def test_an_empty_series_under_use_constant_false_reads_zero():
    """ReturnAltLoad / GetInflowLoad: UseConstant FALSE reads the series,
    and a series of Count 0 gives 0 whatever constant the file keeps."""
    env = _env()
    unused = LoadingSlot(slot="point_source", use_constant=False, const_load=1.062e6)
    used = LoadingSlot(slot="point_source", use_constant=True, const_load=5.0)
    assert env._loading_slot_value(unused, datetime(2021, 1, 1)) == 0.0
    assert env._loading_slot_value(used, datetime(2021, 1, 1)) == 5.0


def test_water_volume_zero_freezes_everything_but_the_volume():
    """Perform_Dilute_or_Concentrate / TakeDerivative: at or below
    Min_Vol_Frac of its initial volume a segment's other derivatives are
    zero and nothing is diluted, until the volume recovers."""
    from types import SimpleNamespace
    from aquatox.solver import ODESolver

    class _Sv(SimpleNamespace):
        def rate(self, t, dt, env, state_vars):
            return self.slope

    env = SimpleNamespace(water_vol_zero=False, min_vol_frac=0.01, split=False, segment_states=None,
                          food_web=None, diagenesis=None, sed_layers=None, chemicals=[], setup=None)
    volume = _Sv(name="Water Volume", value=100.0, initial_condition=100.0, slope=-99.5, structure=None)
    env.volume_sv = volume
    other = _Sv(name="X", value=1.0, initial_condition=1.0, slope=-0.1, structure=None)
    solver = ODESolver(method="FixedStep", fix_step_size=0.5)
    solver.integrate_blocks([([volume, other], env)], datetime(2021, 1, 1), 1.0)
    assert env.water_vol_zero and volume.value <= 1.0
    frozen = other.value
    solver.integrate_blocks([([volume, other], env)], datetime(2021, 1, 2), 1.0)
    assert other.value == frozen
