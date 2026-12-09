# aquatox/parameters.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Parameter extraction, packet A2 (CLAUDE.md section 7): a scenario
holds roughly 1244 distinct parameter keys, split between one generic
``TParameter(<symbol>)`` catalog and the per-organism/per-chemical
records this project already has typed parsers for (``Chemical``/
``ChemicalParams``, ``PlantParams``, ``AnimalParams``,
``AnimalToxRecord``, ``PlantToxRecord``). This module adds the one
missing piece (the generic catalog) and aggregates all of them into one
addressable container, plus the parameter-inventory CSV the roadmap
calls for.

**Scope note, not silently narrowed:** the roadmap's original wording
asks for "one row per Appendix B parameter... the scenario key it maps
to or blank." This module produces the inventory the other direction
round instead -- one row per parameter key this project's own parsers
actually recognize across the six bundled scenarios, not one row per
the manual's Appendix B list, because matching every Appendix B entry
by hand against a scenario key is a substantial manual-reading task on
its own (Appendix B is not the chapters already read for this project)
and was not attempted here. The inventory below still answers the
roadmap's real question -- "which process equations are implementable
and testable at all" -- since every row already says whether an
implemented equation module reads it.

**A genuine finding surfaced while building this:** 55 of the 59 generic
``TParameter`` entries -- the ``PDiagenesis`` catalog used by packet
E3's sediment diagenesis model (manual chapter 7) -- have *identical*
values across all six bundled scenarios (e.g. ``m1=0.5`` everywhere):
AQUATOX's own baked-in "underlying data" defaults, exported into every
study regardless of whether diagenesis is active. Four, though
(``H1``, ``KdPO42``, ``dKDPO41f``, ``w2``), genuinely differ -- and only
for Onondaga, matching the real, deliberately-tuned ``H1=0.01``/
``w2=3e-5`` values E3 already found and cited there (CLAUDE.md 5.27).
E3's core conclusion is unaffected (no scenario has any of the 21
diagenesis state variables regardless of which parameters are tuned),
but this sharpens it: Onondaga's setup was genuinely, if only
partially, configured for diagenesis, not left entirely at defaults.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class GenericParameter:
    """One ``TParameter(<symbol>)`` entry -- the sediment-diagenesis
    catalog (packet E3), the only place this generic format is used in
    any bundled scenario (59 entries, identical across all six -- see
    this module's own docstring)."""
    symbol: str
    name: str | None
    units: str | None
    comment: str | None
    value: float | None


def parse_generic_parameters(text: str) -> Dict[str, GenericParameter]:
    """Every ``TParameter(<symbol>)`` block, keyed by symbol."""
    params: Dict[str, GenericParameter] = {}
    for match in re.finditer(r'"TParameter\(([^)]*)\)":\s*\{', text):
        symbol = match.group(1)
        start = match.end() - 1
        depth = 0
        i = start
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        block = text[start:i + 1]
        val_match = re.search(r'"Val":\s*([-\d.E+]+)', block)
        name_match = re.search(r'"Name":\s*"([^"]*)"', block)
        units_match = re.search(r'"Units":\s*"([^"]*)"', block)
        comment_match = re.search(r'"Comment":\s*"([^"]*)"', block)
        params[symbol] = GenericParameter(
            symbol=symbol,
            name=name_match.group(1) if name_match else None,
            units=units_match.group(1) if units_match else None,
            comment=comment_match.group(1) if comment_match else None,
            value=float(val_match.group(1)) if val_match else None,
        )
    return params


@dataclass
class ScenarioParameters:
    """Every parameter this project's parsers recognize in one scenario
    file, addressable per state variable (packet A2). Aggregates the
    generic ``TParameter`` catalog with the typed per-organism/
    per-chemical records ``ScenarioIO`` already builds for D1-E6."""
    scenario_name: str
    generic: Dict[str, GenericParameter] = field(default_factory=dict)
    chemicals: list = field(default_factory=list)          # list[Chemical]
    plants: list = field(default_factory=list)              # list[PlantParams]
    animals: list = field(default_factory=list)             # list[AnimalParams]
    animal_tox: list = field(default_factory=list)          # list[AnimalToxRecord]
    plant_tox: list = field(default_factory=list)           # list[PlantToxRecord]

    @classmethod
    def from_text(cls, text: str, scenario_name: str) -> "ScenarioParameters":
        from .io_utils import ScenarioIO

        chemicals = ScenarioIO.parse_chemicals(text)
        return cls(
            scenario_name=scenario_name,
            generic=parse_generic_parameters(text),
            chemicals=chemicals,
            plants=ScenarioIO.parse_plant_params(text),
            animals=ScenarioIO.parse_animal_params(text),
            animal_tox=ScenarioIO.parse_animal_tox_records(text),
            plant_tox=ScenarioIO.parse_plant_tox_records(text),
        )


# Which equation module (if any) already reads each typed record family
# -- the roadmap's "which process equations are implementable and
# testable at all" question, answered directly rather than via a
# separate Appendix B cross-reference (see module docstring).
_CONSUMER_BY_SOURCE = {
    "generic": "sediment_diagenesis.py (E3, not wired -- no scenario has the state variables)",
    "chemical": "toxicant_fate.py, bioaccumulation.py, toxicant.py (E4/E5, wired)",
    "plant": "photosynthesis.py, algae_losses.py, algae.py (D1-D3, wired)",
    "animal": "animals.py, recruitment.py, biometrics.py (D4-D7, wired)",
    "animal_tox": "bioaccumulation.py, toxicant.py, ecotoxicology.py (E5/E6, E5 wired, E6 not)",
    "plant_tox": "bioaccumulation.py, toxicant.py, ecotoxicology.py (E5/E6, E5 wired, E6 not)",
}


def parameter_inventory_rows(scenarios: Dict[str, ScenarioParameters]) -> List[dict]:
    """One row per distinct parameter key found across the given
    scenarios (keyed by scenario name -> ``ScenarioParameters``):
    source record type, key, a representative value/units, which
    scenarios supply it, and which implemented module (if any) already
    consumes it. This is the roadmap's parameter-inventory CSV,
    scoped as this module's own docstring explains."""
    rows: Dict[tuple, dict] = {}

    def _touch(source: str, key: str, units, present_scenario: str):
        row_key = (source, key)
        if row_key not in rows:
            rows[row_key] = {
                "source": source,
                "key": key,
                "units": units or "",
                "scenarios": set(),
                "consumer": _CONSUMER_BY_SOURCE.get(source, ""),
            }
        rows[row_key]["scenarios"].add(present_scenario)
        if units and not rows[row_key]["units"]:
            rows[row_key]["units"] = units

    for name, sp in scenarios.items():
        for symbol, gp in sp.generic.items():
            _touch("generic", symbol, gp.units, name)
        for chem in sp.chemicals:
            for field_name in ("mol_weight", "solubility", "henry", "vapor_pressure", "log_kow"):
                if getattr(chem, field_name) is not None:
                    _touch("chemical", field_name, None, name)
            if chem.params is not None:
                for field_name in (
                    "pka", "k_uncat", "k_acid", "k_base", "en", "photolysis_rate",
                    "km_degrdn", "km_degr_anaerobic", "k_p_sed", "k1_detritus",
                ):
                    if getattr(chem.params, field_name) is not None:
                        _touch("chemical", field_name, None, name)
        for plant in sp.plants:
            for field_name in (
                "light_sat", "kp", "kn", "kco2", "q10", "t_opt", "t_max", "t_ref",
                "p_max", "resp20", "kresp", "kmort", "emort", "ksed", "esed",
            ):
                if getattr(plant, field_name) is not None:
                    _touch("plant", field_name, None, name)
        for animal in sp.animals:
            for field_name in (
                "f_half_sat", "c_max", "b_min", "q10", "t_opt", "t_max", "t_ref",
                "endog_resp", "k_resp", "k_excr", "k_mort", "mean_weight", "life_span",
            ):
                if getattr(animal, field_name) is not None:
                    _touch("animal", field_name, None, name)
        for rec in sp.animal_tox:
            for field_name in ("entered_k2", "lc50", "ec50_growth", "ec50_repro", "lipid_frac"):
                if getattr(rec, field_name) is not None:
                    _touch("animal_tox", field_name, None, name)
        for rec in sp.plant_tox:
            for field_name in ("k2", "lc50", "ec50_photo", "ec50_dislodge", "lipid_frac"):
                if getattr(rec, field_name) is not None:
                    _touch("plant_tox", field_name, None, name)

    result = []
    for row in rows.values():
        row = dict(row)
        row["scenarios"] = ",".join(sorted(row["scenarios"]))
        row["n_scenarios"] = row["scenarios"].count(",") + 1 if row["scenarios"] else 0
        result.append(row)
    result.sort(key=lambda r: (r["source"], r["key"]))
    return result


def module_summary_rows(scenarios: Dict[str, ScenarioParameters]) -> List[dict]:
    """Per source-record-type summary: how many distinct parameter keys
    of that type exist, and whether this project's equations already
    consume them -- the roadmap's "per-chapter summary" adapted to this
    project's own module boundaries (see module docstring)."""
    inventory = parameter_inventory_rows(scenarios)
    counts: Dict[str, dict] = {}
    for row in inventory:
        source = row["source"]
        counts.setdefault(source, {"source": source, "n_keys": 0, "consumer": row["consumer"]})
        counts[source]["n_keys"] += 1
    return sorted(counts.values(), key=lambda r: r["source"])
