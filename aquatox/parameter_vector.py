# aquatox/parameter_vector.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Packet F2: read, perturb and write a named subset of a live
``Simulation``'s parameters as a flat vector, so a calibration optimizer
needs no knowledge of the scenario file format -- only a list of keys
and a list of floats.

Builds on A2's addressable containers (``aquatox.parameters``) but
targets the *live* objects a ``Simulation`` actually computes with
(``Plant.params``, ``Animal.params``, ``Chemical``/``ChemicalParams`` on
``env.chemicals``), not the parsed-inventory snapshot A2 reports on --
perturbing a ``ParameterVector`` entry and rerunning the same
``Simulation`` must change its behaviour. Addresses are per *instance*
(a specific species' ``q10``, not "every plant's q10"), since a scenario
usually has several plants/animals with the same field name and a
calibration run needs to target one at a time.

The 59 generic ``TParameter`` (diagenesis) values A2 also reports are not
F2 keys: since chapter 7 is wired (CLAUDE.md 5.61) they live on
``env.diagenesis.params`` and the calibration evaluator addresses them as
``diagenesis:<symbol>`` (``aquatox.evaluator``, Phase J).

Key format: ``"<family>:<instance>:<field>"``, e.g.
``"plant:Cyclotella nana:q10"``, ``"animal:Daphnia:c_max"``,
``"chemical:1:log_kow"`` (the base ``Chemical`` record) or
``"chemical_params:1:km_degrdn"`` (its ``ChemicalParams``, 1-based
index matching the file's own chemical numbering), or
``"remin:site:k_denitri_wat"`` (the site's remineralization record, packet
CAL1.1; the instance is always ``site`` here, since a ``Simulation`` is one
segment -- a linked study's writer takes the SegNumber instead).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    from .core import Simulation

_PLANT_FIELDS = (
    "light_sat", "min_light_sat", "max_light_sat", "kp", "kn", "kco2",
    "q10", "t_opt", "t_max", "t_ref", "p_max", "ecoeff_phyto",
    "red_still_water", "n_half_sat_internal", "p_half_sat_internal",
    "max_n_uptake", "max_p_uptake", "min_n_ratio", "min_p_ratio",
    "resp20", "kresp", "kmort", "emort", "ksed", "esed",
    "frac_sloughed", "f_crit", "k_cap", "macro_vel_max",
)
_ANIMAL_FIELDS = (
    "f_half_sat", "c_max", "b_min", "q10", "t_opt", "t_max", "t_ref",
    "endog_resp", "k_resp", "k_excr", "pct_gamete", "g_mort", "k_mort",
    "k_cap", "mean_weight", "life_span", "ave_drift", "ca", "cb",
    "ra", "rb", "rq", "rto", "rtm", "rtl", "rk1", "rk4", "act", "bact",
    "frac_in_water_col", "pref_riffle", "pref_pool", "vel_max",
    "fishing_frac", "p2org", "n2org", "wet2dry", "burrow_index",
)
_CHEMICAL_FIELDS = ("mol_weight", "solubility", "henry", "vapor_pressure", "log_kow")
_CHEMICAL_PARAMS_FIELDS = (
    "pka", "k_uncat", "k_acid", "k_base", "en", "photolysis_rate",
    "km_degrdn", "km_degr_anaerobic", "k_p_sed", "k1_detritus",
)

#: The remineralization record's rate constants (packet CAL1.1): field ->
#: the ``Environment`` attribute the parser fills. Only constants read as
#: they stand and not used at load time, so setting one on a loaded
#: ``Simulation`` equals writing it to the file and reparsing. The
#: stoichiometric ratios are left out: TN_IC/TP_IC use them to split the
#: initial nutrients at load (5.50).
REMIN_FIELDS = {
    "k_denitri_wat": "k_denitri",
    "k_denitri_bot": "k_denitri_bot",
    "k_nitri": "k_nitri",
    "decay_max_lab": "decay_max_lab",
    "decay_max_refr": "colonize_max",
    "k_sed": "k_sed",
}
#: The instance of a ``remin`` key on a (single-segment) ``Simulation``.
REMIN_INSTANCE = "site"


def _find_plant(sim: "Simulation", name: str):
    from .state import Plant
    for sv in sim.state_vars:
        if isinstance(sv, Plant) and sv.params is not None and sv.params.name == name:
            return sv
    return None


def _find_animal(sim: "Simulation", name: str):
    from .state import Animal
    for sv in sim.state_vars:
        if isinstance(sv, Animal) and sv.params is not None and sv.params.name == name:
            return sv
    return None


def _find_chemical(sim: "Simulation", index: int):
    for chem in sim.env.chemicals or []:
        if chem.index == index:
            return chem
    return None


def list_available_keys(sim: "Simulation") -> List[str]:
    """Every addressable key on this specific, already-loaded
    ``Simulation`` -- for discovery, so a caller does not have to guess
    species names or chemical indices."""
    from .state import Animal, Chemical, Plant

    keys: List[str] = []
    for sv in sim.state_vars:
        if isinstance(sv, Plant) and sv.params is not None:
            for field_name in _PLANT_FIELDS:
                if getattr(sv.params, field_name) is not None:
                    keys.append(f"plant:{sv.params.name}:{field_name}")
        elif isinstance(sv, Animal) and sv.params is not None:
            for field_name in _ANIMAL_FIELDS:
                if getattr(sv.params, field_name) is not None:
                    keys.append(f"animal:{sv.params.name}:{field_name}")
    for chem in sim.env.chemicals or []:
        for field_name in _CHEMICAL_FIELDS:
            if getattr(chem, field_name) is not None:
                keys.append(f"chemical:{chem.index}:{field_name}")
        if chem.params is not None:
            for field_name in _CHEMICAL_PARAMS_FIELDS:
                if getattr(chem.params, field_name) is not None:
                    keys.append(f"chemical_params:{chem.index}:{field_name}")
    for field_name, attr in REMIN_FIELDS.items():
        if getattr(sim.env, attr, None) is not None:
            keys.append(f"remin:{REMIN_INSTANCE}:{field_name}")
    return keys


def _resolve(sim: "Simulation", key: str):
    """(container, field_name) for one key, or raises KeyError with the
    key itself so a caller can tell which of several keys was bad."""
    parts = key.split(":")
    if len(parts) != 3:
        raise KeyError(f"malformed parameter key {key!r}, expected 'family:instance:field'")
    family, instance, field_name = parts

    if family == "plant":
        sv = _find_plant(sim, instance)
        if sv is None:
            raise KeyError(f"no plant named {instance!r} in this simulation ({key!r})")
        container = sv.params
    elif family == "animal":
        sv = _find_animal(sim, instance)
        if sv is None:
            raise KeyError(f"no animal named {instance!r} in this simulation ({key!r})")
        container = sv.params
    elif family == "chemical":
        chem = _find_chemical(sim, int(instance))
        if chem is None:
            raise KeyError(f"no chemical with index {instance!r} in this simulation ({key!r})")
        container = chem
    elif family == "chemical_params":
        chem = _find_chemical(sim, int(instance))
        if chem is None or chem.params is None:
            raise KeyError(f"no ChemicalParams for chemical index {instance!r} ({key!r})")
        container = chem.params
    elif family == "remin":
        if instance != REMIN_INSTANCE:
            raise KeyError(f"a remin key's instance is {REMIN_INSTANCE!r} on a simulation ({key!r})")
        attr = REMIN_FIELDS.get(field_name)
        if attr is None:
            raise KeyError(f"remin has no field {field_name!r} ({key!r})")
        return sim.env, attr
    else:
        raise KeyError(f"unknown parameter family {family!r} in key {key!r}")

    if not hasattr(container, field_name):
        raise KeyError(f"{family} has no field {field_name!r} ({key!r})")
    return container, field_name


def get_values(sim: "Simulation", keys: List[str]) -> List[float]:
    """The current value of each key, in order -- a flat vector an
    optimizer can read without knowing the underlying object model."""
    values = []
    for key in keys:
        container, field_name = _resolve(sim, key)
        values.append(getattr(container, field_name))
    return values


def set_values(sim: "Simulation", keys: List[str], values: List[float]) -> None:
    """Writes each value onto its key's live object, in place, on this
    ``Simulation`` -- the next ``sim.run(...)`` call uses the new
    values. Raises before writing anything if any key or length is bad,
    so a failed call never leaves the simulation half-perturbed."""
    if len(keys) != len(values):
        raise ValueError(f"{len(keys)} keys but {len(values)} values")
    resolved = [_resolve(sim, key) for key in keys]
    for (container, field_name), value in zip(resolved, values):
        setattr(container, field_name, value)


def perturbed(sim: "Simulation", keys: List[str], values: List[float]) -> "Simulation":
    """A fresh, independent ``Simulation`` (via ``Simulation.from_parsed``,
    packet F1) with the given parameter vector applied -- the natural
    unit of work for a calibration sweep: get a template once, perturb-
    and-run repeatedly without either re-parsing the file or mutating a
    shared simulation between runs."""
    from .core import Simulation

    clone = Simulation.from_parsed(sim.env, sim.state_vars)
    set_values(clone, keys, values)
    return clone
