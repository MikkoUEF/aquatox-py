"""TVolume flows, driver MultLdg and the integrator's zero floor
(CLAUDE.md 5.57-5.58)."""
from datetime import datetime
from pathlib import Path

import pytest

from aquatox.core import Environment
from aquatox.io_utils import ScenarioIO
from aquatox.solver import adaptive_step, zero_negative_states

REF = Path(__file__).parent / "references"
T0 = datetime(2000, 1, 1)


def _env(**kw):
    base = dict(volume=100.0, area=10.0, depth_mean=10.0, depth_max=20.0,
                inflow_series={T0: 5.0}, outflow_series={T0: 5.0})
    base.update(kw)
    return Environment(**base)


def test_constant_volume_discharge_below_evaporation_refills_with_inflow():
    env = _env(volume_method="constant", evap_m3_per_day=8.0)
    assert env.water_flows(T0) == (8.0, 0.0)
    env = _env(volume_method="constant", evap_m3_per_day=2.0)
    assert env.water_flows(T0) == (5.0, 3.0)


def test_known_values_deficit_is_added_to_inflow():
    env = _env(volume_method="known_values", known_volume_series={T0: 110.0})
    # Discharge = 5 - 0 + (100 - 110) = -5 -> inflow 10, discharge 0.
    assert env.water_flows(T0) == (10.0, 0.0)
    env = _env(volume_method="known_values", known_volume_series={T0: 97.0})
    assert env.water_flows(T0) == (5.0, 8.0)


def test_driver_mult_scales_every_driver_mode():
    env = _env(wind_constant=4.0, ph_constant=8.0, tss_constant=10.0,
               tss_forcing_mode="constant", light_mean=400.0, light_range=200.0,
               light_forcing_mode="mean_range",
               driver_mult={"Wind Loading": 0.5, "TSS": 0.0, "Light": 2.0})
    assert env.get_wind(T0) == pytest.approx(2.0)
    assert env.get_ph(T0) == pytest.approx(8.0)
    assert env.get_tss(T0) == 0.0
    plain = _env(light_mean=400.0, light_range=200.0, light_forcing_mode="mean_range")
    assert env.get_light(T0) == pytest.approx(2.0 * plain.get_light(T0))


@pytest.mark.needs_file("tests/references/Lake Jesup FL.txt",
                         "tests/references/Onondaga Lake NY Sed Diagenesis.txt")
def test_driver_mults_parsed_from_the_studies():
    jesup = (REF / "Lake Jesup FL.txt").read_text(encoding="latin-1")
    onondaga = (REF / "Onondaga Lake NY Sed Diagenesis.txt").read_text(encoding="latin-1")
    assert ScenarioIO._parse_driver_mults(jesup) == {"TSS": 0.0}
    assert ScenarioIO._parse_driver_mults(onondaga) == {"Wind Loading": pytest.approx(0.82)}


def test_zero_negative_states_floors_at_the_given_level():
    assert zero_negative_states([-1.0, 1e-20, 2.0]) == [0.0, 1e-20, 2.0]
    assert zero_negative_states([-1.0, 1e-20, 2.0], 5e-19) == [0.0, 0.0, 2.0]


def test_a_drained_state_is_held_at_zero_by_the_integrator():
    # A constant sink on a small pool: plain RK would go negative.
    def f(t, y):
        return [-1.0, 0.0] if y[0] > 0 else [0.0, 0.0]
    y = [0.5, 1.0]
    t = 0.0
    while t < 2.0:
        result = adaptive_step(f, t, y, 0.25, 1e-3, 1e-10, h_max=2.0 - t)
        y, t = zero_negative_states(result.values), result.t_end
    assert y[0] == 0.0
