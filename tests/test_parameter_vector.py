# tests/test_parameter_vector.py
"""Packet F2: read/perturb/write a named parameter subset on a live
Simulation as a flat vector, built on A2's addressable containers and
F1's cheap Simulation cloning. See aquatox/parameter_vector.py's module
docstring for the key format and why the 59 generic TParameter values
are not addressable here (not parsed into any live object today).
"""
from pathlib import Path

import pytest

from aquatox.core import Simulation
from aquatox import parameter_vector as pv

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = str(ROOT / "LakePyhajarviFinland.txt")
SKENSVED = str(ROOT / "Skensved Denmark TCE.txt")


def test_list_available_keys_finds_real_plant_and_animal_parameters():
    sim = Simulation.load_scenario(FINNISH_STUDY)
    keys = pv.list_available_keys(sim)
    assert any(k.startswith("plant:") and k.endswith(":q10") for k in keys)
    assert any(k.startswith("animal:") and k.endswith(":c_max") for k in keys)
    # the optional Finnish study has no chemicals.
    assert not any(k.startswith("chemical") for k in keys)


def test_list_available_keys_finds_real_chemical_parameters_on_skensved():
    sim = Simulation.load_scenario(SKENSVED)
    keys = pv.list_available_keys(sim)
    assert "chemical:1:log_kow" in keys
    assert "chemical_params:1:km_degr_anaerobic" in keys


def test_get_values_reads_a_real_plants_real_q10():
    sim = Simulation.load_scenario(FINNISH_STUDY)
    value = pv.get_values(sim, ["plant:Cyclotella nana:q10"])
    assert value[0] > 0.0


def test_set_values_mutates_the_live_object_in_place():
    sim = Simulation.load_scenario(FINNISH_STUDY)
    key = "plant:Cyclotella nana:q10"
    original = pv.get_values(sim, [key])[0]
    pv.set_values(sim, [key], [original + 1.0])
    assert pv.get_values(sim, [key])[0] == pytest.approx(original + 1.0)

    plant_sv = pv._find_plant(sim, "Cyclotella nana")
    assert plant_sv.params.q10 == pytest.approx(original + 1.0)


def test_set_values_on_a_chemical_params_field():
    sim = Simulation.load_scenario(SKENSVED)
    key = "chemical_params:1:km_degr_anaerobic"
    pv.set_values(sim, [key], [0.999])
    assert pv.get_values(sim, [key])[0] == pytest.approx(0.999)


def test_set_values_raises_before_writing_anything_on_a_bad_key():
    sim = Simulation.load_scenario(FINNISH_STUDY)
    good_key = "plant:Cyclotella nana:q10"
    original = pv.get_values(sim, [good_key])[0]
    with pytest.raises(KeyError):
        pv.set_values(sim, [good_key, "plant:Nonexistent Species:q10"], [original + 5.0, 1.0])
    # The good key must be untouched -- all-or-nothing.
    assert pv.get_values(sim, [good_key])[0] == pytest.approx(original)


def test_set_values_raises_on_mismatched_lengths():
    sim = Simulation.load_scenario(FINNISH_STUDY)
    with pytest.raises(ValueError):
        pv.set_values(sim, ["plant:Cyclotella nana:q10"], [1.0, 2.0])


def test_get_values_raises_a_descriptive_key_error_for_an_unknown_species():
    sim = Simulation.load_scenario(FINNISH_STUDY)
    with pytest.raises(KeyError, match="Nonexistent"):
        pv.get_values(sim, ["plant:Nonexistent Species:q10"])


def test_perturbed_returns_an_independent_simulation():
    """The natural unit of work for a calibration sweep (F1+F2
    together): perturb a clone, leave the template/original untouched."""
    sim = Simulation.load_scenario(FINNISH_STUDY)
    key = "plant:Cyclotella nana:q10"
    original = pv.get_values(sim, [key])[0]

    clone = pv.perturbed(sim, [key], [original + 10.0])

    assert pv.get_values(sim, [key])[0] == pytest.approx(original)
    assert pv.get_values(clone, [key])[0] == pytest.approx(original + 10.0)
    assert clone is not sim
    assert clone.state_vars is not sim.state_vars


def test_perturbed_parameter_actually_changes_simulation_behavior():
    """A perturbed parameter vector must reach the live equations, not
    just sit on a detached copy -- run a couple of days and confirm the
    perturbed clone diverges from the baseline."""
    from datetime import timedelta

    sim = Simulation.load_scenario(FINNISH_STUDY)
    key = "plant:Cyclotella nana:p_max"
    original = pv.get_values(sim, [key])[0]

    baseline = pv.perturbed(sim, [key], [original])
    perturbed_run = pv.perturbed(sim, [key], [original * 5.0])

    t0 = baseline.env.setup.first_day
    baseline.run(time_start=t0, time_end=t0 + timedelta(days=5))
    perturbed_run.run(time_start=t0, time_end=t0 + timedelta(days=5))

    def _diatom_value(s):
        from aquatox.state import Plant
        return next(sv.value for sv in s.state_vars if isinstance(sv, Plant) and sv.params and sv.params.name == "Cyclotella nana")

    assert _diatom_value(baseline) != pytest.approx(_diatom_value(perturbed_run))
