# tests/test_parameters.py
"""Parameter extraction, packet A2. See aquatox/parameters.py's module
docstring for scope: a parameter inventory built from this project's own
typed parsers plus the one missing generic TParameter catalog, not a
row-by-row Appendix B cross-reference.
"""
from pathlib import Path

import pytest

from aquatox.parameters import (
    GenericParameter,
    ScenarioParameters,
    module_summary_rows,
    parameter_inventory_rows,
    parse_generic_parameters,
)

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = ROOT / "LakePyhajarviFinland.txt"
SKENSVED = ROOT / "Skensved Denmark TCE.txt"
ALL_SCENARIOS = [
    "LakePyhajarviFinland.txt",
    "Lake George NY.txt",
    "Lake Jesup FL.txt",
    "Lake Ontario PCBs.txt",
    "Onondaga Lake NY Sed Diagenesis.txt",
    "Skensved Denmark TCE.txt",
]


# ---------------------------------------------------------------------------
# Generic TParameter catalog, eq. (261)-(300)'s own parameters
# ---------------------------------------------------------------------------

def test_parse_generic_parameters_finds_all_59_entries_in_every_scenario():
    for stem in ALL_SCENARIOS:
        text = (ROOT / stem).read_text(encoding="utf-8", errors="ignore")
        params = parse_generic_parameters(text)
        assert len(params) == 59, stem


def test_parse_generic_parameters_gets_real_values_and_units():
    text = FINNISH_STUDY.read_text(encoding="utf-8", errors="ignore")
    params = parse_generic_parameters(text)
    m1 = params["m1"]
    assert isinstance(m1, GenericParameter)
    assert m1.value == pytest.approx(0.5)
    assert m1.units == "kg/L"
    assert m1.name == "Solids concentration in layer 1"

    dd = params["Dd"]
    assert dd.value == pytest.approx(0.001)
    assert dd.units == "m2/d"


def test_generic_parameters_are_mostly_identical_with_onondaga_the_one_real_exception():
    """The finding this module's docstring documents: 55 of the 59
    generic TParameter entries are AQUATOX's own baked-in diagenesis
    defaults, byte-for-byte identical across all six scenarios -- but
    four (H1, KdPO42, dKDPO41f, w2) are genuinely different, and only
    for Onondaga, matching the real, deliberately-tuned H1=0.01/w2=3e-5
    values E3 already found there (CLAUDE.md 5.27). Confirmed by direct
    comparison, not assumed."""
    all_params = {
        stem: parse_generic_parameters((ROOT / stem).read_text(encoding="utf-8", errors="ignore"))
        for stem in ALL_SCENARIOS
    }
    onondaga = "Onondaga Lake NY Sed Diagenesis.txt"
    reference = all_params["LakePyhajarviFinland.txt"]
    tuned_only_in_onondaga = {"H1", "KdPO42", "dKDPO41f", "w2"}

    for stem, params in all_params.items():
        if stem == onondaga:
            continue
        for symbol, gp in reference.items():
            assert params[symbol].value == pytest.approx(gp.value), (stem, symbol)

    for symbol in reference:
        if symbol in tuned_only_in_onondaga:
            assert all_params[onondaga][symbol].value != pytest.approx(reference[symbol].value), symbol
        else:
            assert all_params[onondaga][symbol].value == pytest.approx(reference[symbol].value), symbol

    assert all_params[onondaga]["H1"].value == pytest.approx(0.01)
    assert all_params[onondaga]["w2"].value == pytest.approx(3e-5)


# ---------------------------------------------------------------------------
# Aggregated ScenarioParameters
# ---------------------------------------------------------------------------

def test_scenario_parameters_from_text_aggregates_every_typed_record_family():
    text = SKENSVED.read_text(encoding="utf-8", errors="ignore")
    sp = ScenarioParameters.from_text(text, "Skensved")
    assert sp.scenario_name == "Skensved"
    assert len(sp.generic) == 59
    assert len(sp.chemicals) == 1
    assert sp.chemicals[0].name == "TCE"
    assert len(sp.plants) > 0
    assert len(sp.animals) > 0
    assert len(sp.animal_tox) == 7
    assert len(sp.plant_tox) == 4


def test_scenario_parameters_from_text_on_a_scenario_with_no_chemicals():
    text = FINNISH_STUDY.read_text(encoding="utf-8", errors="ignore")
    sp = ScenarioParameters.from_text(text, "the optional Finnish study")
    assert sp.chemicals == []
    assert sp.animal_tox == []
    assert sp.plant_tox == []
    assert len(sp.plants) > 0
    assert len(sp.animals) > 0


# ---------------------------------------------------------------------------
# Inventory and per-source summary
# ---------------------------------------------------------------------------

def test_parameter_inventory_rows_covers_every_source_type_across_all_scenarios():
    scenarios = {
        stem: ScenarioParameters.from_text((ROOT / stem).read_text(encoding="utf-8", errors="ignore"), stem)
        for stem in ALL_SCENARIOS
    }
    rows = parameter_inventory_rows(scenarios)
    sources = {row["source"] for row in rows}
    assert sources == {"generic", "chemical", "plant", "animal", "animal_tox", "plant_tox"}
    # Every generic key appears with all six scenarios listed, matching
    # the "identical everywhere" finding above.
    generic_rows = [r for r in rows if r["source"] == "generic"]
    assert len(generic_rows) == 59
    for row in generic_rows:
        assert row["n_scenarios"] == 6


def test_parameter_inventory_rows_only_lists_chemical_keys_where_chemicals_exist():
    scenarios = {
        "the optional Finnish study": ScenarioParameters.from_text(FINNISH_STUDY.read_text(encoding="utf-8", errors="ignore"), "the optional Finnish study"),
        "Skensved": ScenarioParameters.from_text(SKENSVED.read_text(encoding="utf-8", errors="ignore"), "Skensved"),
    }
    rows = parameter_inventory_rows(scenarios)
    chemical_rows = [r for r in rows if r["source"] == "chemical"]
    assert all(r["scenarios"] == "Skensved" for r in chemical_rows)


def test_module_summary_rows_reports_a_consumer_for_every_source():
    scenarios = {
        "Skensved": ScenarioParameters.from_text(SKENSVED.read_text(encoding="utf-8", errors="ignore"), "Skensved"),
    }
    summary = module_summary_rows(scenarios)
    assert all(row["consumer"] for row in summary)
    assert all(row["n_keys"] > 0 for row in summary)


def test_module_summary_flags_e3_and_e6_as_the_unwired_consumers():
    """The inventory's own point: which process equations are
    implementable and testable at all (roadmap's wording) -- generic
    (E3) and the ecotox halves of animal_tox/plant_tox (E6) should be
    flagged as not wired, distinct from the wired D/E4/E5 families."""
    scenarios = {
        "Skensved": ScenarioParameters.from_text(SKENSVED.read_text(encoding="utf-8", errors="ignore"), "Skensved"),
    }
    summary = {row["source"]: row["consumer"] for row in module_summary_rows(scenarios)}
    assert "not wired" in summary["generic"]
    assert "E6 not" in summary["animal_tox"]
    assert "E6 not" in summary["plant_tox"]
    assert "wired" in summary["chemical"] and "not wired" not in summary["chemical"]
