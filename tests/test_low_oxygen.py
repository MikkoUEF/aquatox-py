"""Low-oxygen effects on animals (TAnimal.O2EffectFrac, animal.inc
:1808-1892) and periphyton sloughing's velocity (TStates.Velocity);
CLAUDE.md 5.78-5.79."""
import math
from types import SimpleNamespace

import pytest

from aquatox import low_oxygen as lo


def _params(**kw):
    base = dict(o2_ec50_growth=2.0, o2_ec50_repro=3.0, o2_lethal_conc=0.5, o2_lethal_pct=5.0)
    base.update(kw)
    return SimpleNamespace(**base)


def _pct(max_o2, hours, conc, pct):
    h = math.log(hours)
    value = (((max_o2 - 0.204 + 0.064 * h) / (0.191 * h + 0.392)) - (conc + 0.007 * pct)) / -0.007
    return min(max(value, 0.0), 100.0) / 100.0


def test_no_history_no_effect():
    assert lo.effect_fraction(_params(), lo.GROWTH, [], 100.0, 0.1) == 0.0


def test_the_effect_uses_the_highest_oxygen_of_each_window():
    history = [(99.5, 0.3), (99.0, 0.4), (98.0, 3.0), (97.0, 0.2)]
    frac = lo.effect_fraction(_params(), lo.GROWTH, history, 100.0, 0.2)
    expected = max(_pct(0.4, 24.0, 2.0, 50.0), _pct(3.0, 48.0, 2.0, 50.0), _pct(3.0, 96.0, 2.0, 50.0))
    assert frac == pytest.approx(expected)
    assert frac > 0.5


def test_an_unset_concentration_has_no_effect():
    history = [(99.5, 0.0), (98.5, 0.0), (96.5, 0.0)]
    assert lo.effect_fraction(_params(o2_ec50_growth=0.0), lo.GROWTH, history, 100.0, 0.0) == 0.0


def test_history_keeps_four_days():
    env = SimpleNamespace(o2_history=[])
    for day in range(10):
        lo.record(env, float(day), 5.0)
    assert [d for d, _ in env.o2_history] == [9.0, 8.0, 7.0, 6.0, 5.0]


def test_lake_velocity_is_mean_flow_over_the_cross_section():
    from aquatox.algae import site_velocity
    env = SimpleNamespace(site_type=3, site_length_km=2.0, volume=4.0e6,
                          seg_inflow=lambda t: 1.0e5, seg_discharge=lambda t, dt: 3.0e5)
    xsec = 4.0e6 / 2000.0
    run = 2.0e5 / xsec / 86400.0 * 100.0
    # 50 % riffle at a flow below 2.59e5 m3/d: factor 1.6.
    assert site_velocity(env, None, 1.0, 50.0, 0.0) == pytest.approx(0.5 * run + 0.5 * 1.6 * run)
