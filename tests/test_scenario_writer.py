# tests/test_scenario_writer.py
"""Packet G7: write calibrated parameters back into a scenario .txt,
preserving everything else byte-for-byte. See aquatox/scenario_writer.py's
module docstring for the design (surgical text editing, not reparse-and-
regenerate) and CLAUDE.md's G7 entry for why this cannot be fully verified
from inside this project -- only reopening a written file in the Windows
AQUATOX GUI proves it round-trips in practice.
"""
import re
from pathlib import Path

import pytest

from aquatox.io_utils import ScenarioIO
from aquatox.scenario_writer import (
    ScenarioWriteError,
    apply_changes,
    format_scenario_float,
    write_scenario,
)

ROOT = Path(__file__).resolve().parent.parent
ALL_SCENARIOS = [
    "LakePyhajarviFinland.txt",
    "Lake George NY.txt",
    "Lake Jesup FL.txt",
    "Lake Ontario PCBs.txt",
    "Onondaga Lake NY Sed Diagenesis.txt",
    "Skensved Denmark TCE.txt",
]
FINNISH_STUDY = ROOT / "LakePyhajarviFinland.txt"


# ---- The file's own numeric format ----------------------------------------

@pytest.mark.parametrize("value,expected", [
    (3.4, "  3.40000000000000E+0000"),
    (0.0, "  0.00000000000000E+0000"),
    (1e-4, "  1.00000000000000E-0004"),
    (-1.0, " -1.00000000000000E+0000"),
    (-0.46, " -4.60000000000000E-0001"),
    (20.0, "  2.00000000000000E+0001"),
])
def test_format_scenario_float_matches_the_files_own_real_values(value, expected):
    """Every expected string here is a real value copied verbatim out of
    LakePyhajarviFinland.txt (PMax, Fishing_Frac, GMort, and real negative
    Direct-Precip loading values), not derived from the general Pascal
    convention alone."""
    assert format_scenario_float(value) == expected


# ---- Unmodified round-trip: byte-identical, not just "close" --------------

@pytest.mark.parametrize("stem", ALL_SCENARIOS)
def test_unmodified_round_trip_is_byte_identical(stem, untracked_file):
    path = untracked_file(stem)
    raw = path.read_bytes()
    text = raw.decode("latin-1")
    out = apply_changes(text, {})
    assert out.encode("latin-1") == raw


def test_write_scenario_unmodified_round_trip(tmp_path):
    """The public entry point, not just apply_changes directly."""
    out_path = tmp_path / "roundtrip.txt"
    write_scenario(FINNISH_STUDY, out_path, {})
    assert out_path.read_bytes() == FINNISH_STUDY.read_bytes()


# ---- No field this module can write is ambiguous within its block --------

@pytest.mark.parametrize("stem", ALL_SCENARIOS)
def test_no_writable_field_appears_twice_in_any_block(stem, untracked_file):
    """Real verification, not an assumed invariant: every (family, field)
    pair this module maps to a file key must name exactly one thing in
    its block, on every bundled scenario -- a duplicate would mean
    apply_changes silently guesses which occurrence to write, which it
    instead refuses to do (ScenarioWriteError). This test confirms the
    refusal is never actually needed on real bundled data.
    """
    from aquatox.scenario_writer import _BLOCK_MARKER, _FILE_KEYS, _block_spans

    path = untracked_file(stem)
    text = path.read_bytes().decode("latin-1")

    for family in ("plant", "animal", "chemical"):
        marker = _BLOCK_MARKER[family]
        for start, end in _block_spans(text, marker):
            block = text[start:end]
            for file_key in _FILE_KEYS[family].values():
                n = len(re.findall(rf'"{re.escape(file_key)}":\s*[-\d.E+]+', block))
                assert n <= 1, f"{stem}: {file_key!r} appears {n} times in one {marker} block"


# ---- Single-parameter change: only that one value moves -------------------

def test_single_plant_parameter_change_moves_only_that_value():
    text = FINNISH_STUDY.read_bytes().decode("latin-1")
    plants_before = ScenarioIO.parse_plant_params(text)

    changed = apply_changes(text, {"plant:Cyclotella nana:p_max": 9.87654321})

    # Exactly one line differs.
    before_lines = text.splitlines()
    after_lines = changed.splitlines()
    assert len(before_lines) == len(after_lines)
    diffs = [
        (i, b, a) for i, (b, a) in enumerate(zip(before_lines, after_lines)) if b != a
    ]
    assert len(diffs) == 1
    assert '"PMax":  9.87654321000000E+0000' in diffs[0][2]

    # Reparsing confirms the new value, and every other field of every
    # other plant (including this one's own other fields) is untouched.
    plants_after = ScenarioIO.parse_plant_params(changed)
    assert len(plants_after) == len(plants_before)
    for before, after in zip(plants_before, plants_after):
        if before.name == "Cyclotella nana":
            assert after.p_max == pytest.approx(9.87654321)
            assert dataclasses_equal_except(before, after, {"p_max"})
        else:
            assert before == after


def dataclasses_equal_except(before, after, except_fields):
    import dataclasses
    for f in dataclasses.fields(before):
        if f.name in except_fields:
            continue
        if getattr(before, f.name) != getattr(after, f.name):
            return False
    return True


def test_single_animal_parameter_change_moves_only_that_value():
    text = FINNISH_STUDY.read_bytes().decode("latin-1")
    animals_before = ScenarioIO.parse_animal_params(text)

    changed = apply_changes(text, {"animal:Daphnia:g_mort": 123.456})
    animals_after = ScenarioIO.parse_animal_params(changed)

    assert len(animals_after) == len(animals_before)
    for before, after in zip(animals_before, animals_after):
        if before.name == "Daphnia":
            assert after.g_mort == pytest.approx(123.456)
            assert dataclasses_equal_except(before, after, {"g_mort"})
        else:
            assert before == after


def test_single_chemical_and_chemical_params_change_on_skensved():
    """chemical/chemical_params share the same ChemicalRecord block, index
    addressed by the same 1-based number aquatox.parameter_vector uses
    (file order, matching parse_chemicals's own numbering)."""
    path = ROOT / "Skensved Denmark TCE.txt"
    text = path.read_bytes().decode("latin-1")
    chems_before = ScenarioIO.parse_chemicals(text)
    assert len(chems_before) == 1

    changed = apply_changes(
        text, {"chemical:1:log_kow": 3.33, "chemical_params:1:pka": 7.77}
    )
    chems_after = ScenarioIO.parse_chemicals(changed)
    assert chems_after[0].log_kow == pytest.approx(3.33)
    assert chems_after[0].params.pka == pytest.approx(7.77)
    # Everything else on the record (its own other fields) is untouched.
    assert chems_after[0].name == chems_before[0].name
    assert chems_after[0].mol_weight == chems_before[0].mol_weight
    assert chems_after[0].params.k_uncat == chems_before[0].params.k_uncat


def test_sign_crossing_writes_the_files_canonical_whitespace():
    """The file marks sign with whitespace, not just a character: two
    spaces before a non-negative value, one space then '-' before a
    negative one (format_scenario_float's own docstring). A write that
    crosses zero must replace that whitespace too, not just the digits --
    this is the bug the leading-whitespace-inclusive span exists to avoid.
    """
    text = FINNISH_STUDY.read_bytes().decode("latin-1")

    to_negative = apply_changes(text, {"plant:Cyclotella nana:p_max": -2.5})
    assert '"PMax": -2.50000000000000E+0000' in to_negative
    assert ScenarioIO.parse_plant_params(to_negative)[
        [p.name for p in ScenarioIO.parse_plant_params(to_negative)].index("Cyclotella nana")
    ].p_max == pytest.approx(-2.5)

    back_to_positive = apply_changes(to_negative, {"plant:Cyclotella nana:p_max": 4.2})
    assert '"PMax":  4.20000000000000E+0000' in back_to_positive


# ---- Error handling: a bad key raises and changes nothing -----------------

def test_unknown_plant_name_raises():
    text = FINNISH_STUDY.read_bytes().decode("latin-1")
    with pytest.raises(ScenarioWriteError, match="no plant named"):
        apply_changes(text, {"plant:Not A Real Species:p_max": 1.0})


def test_non_writable_field_raises():
    text = FINNISH_STUDY.read_bytes().decode("latin-1")
    with pytest.raises(ScenarioWriteError, match="not writable"):
        apply_changes(text, {"plant:Cyclotella nana:frac_sloughed": 1.0})


def test_unknown_family_raises():
    text = FINNISH_STUDY.read_bytes().decode("latin-1")
    with pytest.raises(ScenarioWriteError, match="unknown parameter family"):
        apply_changes(text, {"bogus:1:x": 1.0})


def test_malformed_key_raises():
    text = FINNISH_STUDY.read_bytes().decode("latin-1")
    with pytest.raises(ScenarioWriteError, match="malformed parameter key"):
        apply_changes(text, {"plant:p_max": 1.0})


def test_unknown_chemical_index_raises():
    text = (ROOT / "Skensved Denmark TCE.txt").read_bytes().decode("latin-1")
    with pytest.raises(ScenarioWriteError, match="no chemical at index"):
        apply_changes(text, {"chemical:99:log_kow": 1.0})


def test_a_bad_key_among_several_leaves_the_file_unmodified():
    """apply_changes resolves every key before writing anything, so one
    bad key in a batch must not silently apply the good ones first."""
    text = FINNISH_STUDY.read_bytes().decode("latin-1")
    with pytest.raises(ScenarioWriteError):
        apply_changes(text, {
            "plant:Cyclotella nana:p_max": 1.0,
            "plant:Not A Real Species:p_max": 1.0,
        })
    # (nothing to assert on `text` itself -- apply_changes never mutates its
    # input string in place; this test documents the guarantee for a caller
    # who might otherwise assume partial application on error.)


# ---- Round-trips through parse_scenario, not just the typed parsers -------

def test_written_scenario_still_loads_as_a_runnable_simulation(tmp_path):
    """The change must not just satisfy PlantParams's own parser -- the
    whole scenario must still parse and run, the way it would after a
    real calibration pass."""
    from aquatox.core import Simulation

    out_path = tmp_path / "calibrated.txt"
    write_scenario(FINNISH_STUDY, out_path, {"plant:Cyclotella nana:p_max": 5.0})

    env, state_vars = Simulation.parse_scenario(str(out_path))
    assert len(state_vars) == 35  # unchanged state-variable count


# ---- Packet I2: a linked study's global and site values -------------------


def _changed_spans(a: str, b: str):
    """The one span of ``a`` that differs from ``b`` (common prefix and
    suffix stripped), or none."""
    if a == b:
        return []
    i = 0
    n = min(len(a), len(b))
    while i < n and a[i] == b[i]:
        i += 1
    j = 0
    while j < n - i and a[-1 - j] == b[-1 - j]:
        j += 1
    return [("replace", i, len(a) - j)]


def test_initial_condition_of_a_single_segment_file():
    text = FINNISH_STUDY.read_bytes().decode("latin-1")
    changed = apply_changes(text, {"initial:SuspFeeder5: [Daphnia]:initial_cond": 0.25})
    assert len(_changed_spans(text, changed)) >= 1
    block = changed[changed.index('"PName^": "SuspFeeder5: [Daphnia]"') - 400:
                    changed.index('"PName^": "SuspFeeder5: [Daphnia]"')]
    assert '"InitialCond":  2.50000000000000E-0001' in block


def test_linked_load_refuses_a_segment_carrying_global_data():
    from aquatox.linked import Segment, global_data_in_segments
    seg = Segment("X", "x", ' "TStates": {\n   "AnimalRecord": {\n   }\n "TResultsCollection"')
    assert global_data_in_segments({"X": seg}) == [("X", "AnimalRecord")]


# -- packet CAL2b B3: adding a state variable from a template study --------

def _text(rel):
    return (ROOT / rel).read_bytes().decode("latin-1")


def test_add_buried_detritus_changes_only_the_count_and_the_new_blocks():
    from aquatox import scenario_writer as w
    src, george = _text("LakePyhajarviFinland.txt"), _text("Lake George NY.txt")
    out = w.add_state_variables(src, george, {57: 3.5, 58: 0.0})
    assert ("\r\n" in out) == ("\r\n" in src)
    a, b = src.replace("\r\n", "\n").split("\n"), out.replace("\r\n", "\n").split("\n")
    assert len(b) - len(a) == 2 * 31                      # two 31-line objects (no "Hourly" in 3.97)
    objs = w._state_objects(out.replace("\r\n", "\n"))
    assert [n for *_, n in objs] == sorted(n for *_, n in objs)
    assert len(objs) == 37
    block = w.state_variable_block(george, 57, 3.97, 3.5)
    assert '"Hourly"' not in block and '"InitialCond":  3.50000000000000E+0000' in block
    assert '"Hourly": FALSE' in w.state_variable_block(george, 57, 3.972, 0.0)
    with pytest.raises(ScenarioWriteError):
        w.add_state_variables(out, george, {57: 0.0})


def test_added_buried_pool_parses_as_buried_detritus(tmp_path):
    from aquatox import scenario_writer as w
    from aquatox.core import Simulation
    from aquatox.state import Detritus
    p = tmp_path / "pyh_buried.txt"
    p.write_bytes(w.add_state_variables(_text("LakePyhajarviFinland.txt"), _text("Lake George NY.txt"),
                                        {57: 0.0, 58: 0.0}).encode("latin-1"))
    sim = Simulation.from_parsed(*Simulation.parse_scenario(str(p)))
    buried = [sv for sv in sim.state_vars if isinstance(sv, Detritus) and sv.layer == "buried"]
    assert sorted(sv.type for sv in buried) == ["labile", "refractory"]


def test_set_last_day_moves_only_lastday():
    from datetime import datetime
    from aquatox import scenario_writer as w
    src = _text("LakePyhajarviFinland.txt")
    out = w.set_last_day(src, datetime(2001, 12, 31))
    diff = [(a, b) for a, b in zip(src.splitlines(), out.splitlines()) if a != b]
    assert diff == [('  "LastDay":  3.43330000000000E+0004', '  "LastDay":  3.72560000000000E+0004')]


def test_p2org_refr_and_map_loading_touch_only_their_values():
    from aquatox import scenario_writer as w
    src = _text("LakePyhajarviFinland.txt")
    out = w.apply_changes(src, {"remin:site:p2org_refr": 5e-3})
    diff = [(a, b) for a, b in zip(src.splitlines(), out.splitlines()) if a != b]
    assert diff == [('   "P2Org_Refr":  2.00000000000000E-0004', '   "P2Org_Refr":  5.00000000000000E-0003')]
    out = w.map_loading(src, "inflow", lambda v: v - 1e-3, pname="Total Soluble P")
    a, b = [l for l in src.splitlines() if l != ""], [l for l in out.splitlines() if l != ""]
    changed = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(changed) == 2          # ConstLoad and the series line
    assert changed[0][1].endswith("8.40000000000000E-0002")
    vals = lambda l: [float(v) for v in re.findall(r"\d\d/\d\d/\d{4},\s*([-\d.E+]+);", l)]  # noqa: E731
    va, vb = vals(changed[1][0]), vals(changed[1][1])
    assert len(va) == 393 and all(abs(x - 1e-3 - y) < 1e-15 for x, y in zip(va, vb))
    out = w.map_loading(src, "nonpoint_source", lambda v: 0.5 * v, record="Susp&Diss LoadingsRecord")
    changed = [(x, y) for x, y in zip(src.splitlines(), out.splitlines()) if x != y]
    assert changed == [('     "Alt_ConstLoad":  2.26027300000000E+0006', '     "Alt_ConstLoad":  1.13013650000000E+0006')]


def test_r2_set_diagenesis_writes_one_value(tmp_path):
    from aquatox import scenario_writer as sw
    text = ('x\n  "TParameter(w2)": {\n   "Val":  1.50000000000000E-0005\n   "Symbol": "w2"\n   }\n'
            '  "TParameter(Dd)": {\n   "Val":  1.00000000000000E-0003\n   "Symbol": "Dd"\n   }\n')
    out = sw.set_diagenesis(text, {"w2": 3e-5})
    assert '"Val":  3.00000000000000E-0005' in out and out.count("1.00000000000000E-0003") == 1
    assert len(out) == len(text)
    with pytest.raises(sw.ScenarioWriteError):
        sw.set_diagenesis(text, {"nope": 1.0})


def test_r2_loading_slots_tolerates_an_inflow_only_record():
    from aquatox import scenario_writer as sw
    rec = (' LoadingsRecord": {\n "UseConstant": TRUE\n "ConstLoad":  7.00000000000000E-0001\n'
           ' Time Series Loadings: n=0;\n "MultLdg":  1.00000000000000E+0000\n }\n')
    text = '"Dummy": {\n "' + rec + '}\n'
    assert sw.loading_slots(text) == ["inflow"]
    assert "1.40000000000000E+0000" in sw.map_loading(text, "inflow", lambda v: 2 * v)
