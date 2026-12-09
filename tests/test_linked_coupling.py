"""The feedback set's coupling (washin between segments) reaches the
integrated states in every integration method. A statistics variable once
rebound the name the coupled rate function reads, so with the adaptive
method (RK45, every study's default) no segment received any washin."""
from datetime import datetime
from types import SimpleNamespace

import pytest

from aquatox.solver import ODESolver
from aquatox.state import StateVariable


class _Tracer(StateVariable):
    def rate(self, t, dt, env, state_vars):
        return 0.0


def _env():
    return SimpleNamespace(volume_sv=None, split=False, segment_states=None, diagenesis=None,
                           p_ledger=None, cascade_recorder=None)


@pytest.mark.parametrize("method", ["RK45", "FixedStep", "Euler"])
def test_washin_from_the_coupling_is_integrated(monkeypatch, method):
    def zero_rates(state_vars, env, dt_hint, epoch, relative_error=0.001):
        return lambda t, y: [0.0] * len(y)
    monkeypatch.setattr(ODESolver, "_make_rate_fn", staticmethod(zero_rates))
    a = [_Tracer("Nitrate as N", 1.0, "mg/L"), _Tracer("Oxygen", 8.0, "mg/L")]
    b = [_Tracer("Nitrate as N", 0.0, "mg/L"), _Tracer("Oxygen", 8.0, "mg/L")]
    solver = ODESolver(method=method)
    # segment 1 receives 0.25 g/m3/d of nitrate from segment 0, which loses it
    coupling = lambda t_days: {0: {"Nitrate as N": -0.25}, 1: {"Nitrate as N": 0.25}}
    solver.integrate_blocks([(a, _env()), (b, _env())], datetime(2021, 6, 1), 1.0,
                            coupling=coupling)
    assert b[0].value == pytest.approx(0.25, rel=1e-6)
    assert a[0].value == pytest.approx(0.75, rel=1e-6)
    assert a[1].value == pytest.approx(8.0) and b[1].value == pytest.approx(8.0)
