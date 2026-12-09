# tests/test_scenario_reuse.py
"""Separating parsing from running (packet F1): a sweep that runs the
same scenario many times should parse the underlying ~800 kB Windows
export once and clone independent runs from it, rather than re-parsing
for every run. See CLAUDE.md's Phase F entry for the motivation.
"""
from datetime import timedelta
from pathlib import Path

import pytest

from aquatox.core import Simulation

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = str(ROOT / "LakePyhajarviFinland.txt")


def test_parse_scenario_and_from_parsed_reproduce_load_scenario():
    """The two-step path (parse once, instantiate) should build a
    Simulation equivalent to the one-step load_scenario convenience."""
    direct = Simulation.load_scenario(FINNISH_STUDY)
    env, state_vars = Simulation.parse_scenario(FINNISH_STUDY)
    cloned = Simulation.from_parsed(env, state_vars)

    assert direct.env.volume == pytest.approx(cloned.env.volume)
    assert len(direct.state_vars) == len(cloned.state_vars)
    assert [sv.name for sv in direct.state_vars] == [sv.name for sv in cloned.state_vars]
    assert [sv.value for sv in direct.state_vars] == pytest.approx(
        [sv.value for sv in cloned.state_vars]
    )


def test_from_parsed_returns_independent_simulations_sharing_one_parse():
    """Two Simulations built from the same parsed template must not
    share mutable state -- this is the whole point of F1: cloning must
    be safe for a sweep, not just cheap."""
    env, state_vars = Simulation.parse_scenario(FINNISH_STUDY)
    sim_a = Simulation.from_parsed(env, state_vars)
    sim_b = Simulation.from_parsed(env, state_vars)

    assert sim_a.state_vars is not sim_b.state_vars
    assert sim_a.state_vars[0] is not sim_b.state_vars[0]
    assert sim_a.env is not sim_b.env

    original_value = sim_b.state_vars[0].value
    sim_a.state_vars[0].value = original_value + 999.0
    assert sim_b.state_vars[0].value == pytest.approx(original_value)


def test_from_parsed_does_not_mutate_the_shared_template():
    """The parsed (env, state_vars) passed to from_parsed must stay a
    clean, reusable template -- instantiating a run and then running it
    must not leak state back into the template for the next clone."""
    env, state_vars = Simulation.parse_scenario(FINNISH_STUDY)
    original_values = [sv.value for sv in state_vars]

    sim = Simulation.from_parsed(env, state_vars)
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=2))

    assert [sv.value for sv in state_vars] == pytest.approx(original_values)

    fresh_clone = Simulation.from_parsed(env, state_vars)
    assert [sv.value for sv in fresh_clone.state_vars] == pytest.approx(original_values)


def test_repeated_instantiation_from_one_parse_is_faster_than_repeated_parsing():
    """Not a strict correctness test, but the actual point of this
    packet: cloning from an already-parsed template should be
    meaningfully cheaper than re-parsing the file each time."""
    import time

    t0 = time.perf_counter()
    Simulation.parse_scenario(FINNISH_STUDY)
    parse_time = time.perf_counter() - t0

    env, state_vars = Simulation.parse_scenario(FINNISH_STUDY)
    t1 = time.perf_counter()
    for _ in range(5):
        Simulation.from_parsed(env, state_vars)
    clone_time_each = (time.perf_counter() - t1) / 5

    assert clone_time_each < parse_time
