# aquatox/scenario_writer.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: AQSTUDY.inc, loading.inc, StorLoad.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Packet G7: write calibrated parameter values back into a scenario ``.txt``,
preserving everything not being changed byte-for-byte.

This is the point of the whole project's design (CLAUDE.md section 1): build
a lake model in the Windows GUI, export a ``.txt``, calibrate parameters in
Python (packet F2's ``aquatox.parameter_vector``), then write the calibrated
values back into a ``.txt`` Windows can reopen -- for use, inspection and
further scenario work there. That is how a GUI is avoided at this stage.

Design: surgical text editing, not a reparse-and-regenerate. Every value this
module writes is located by the *exact same* file key
(``aquatox.io_utils.ScenarioIO``'s own parsers use, e.g. ``"PMax"`` for
``PlantParams.p_max``) inside the *exact same* block-finding rule
(``ScenarioIO._extract_blocks``'s brace-depth counting), so a write touches
precisely the bytes a read would have consumed and nothing else -- comments,
whitespace, unrelated fields, results blocks. An unmodified round-trip
(``changes={}``) is therefore not approximately identical to the source, it
IS the identical string, verified byte-for-byte by
``test_unmodified_round_trip_is_byte_identical``.

**This cannot be validated from inside this project.** Only re-opening a
written file in the Windows AQUATOX GUI proves the format round-trips in
practice -- the user has independently confirmed AQUATOX can read back a
``.txt`` it wrote itself, so the format round-trips in principle; whether
*this* writer's output does is the open question this packet exists to
settle. See ``docs/recipe_phase_G.md``'s G7 section.

Scope of this first pass, and why it stops here: the four families packet
F2's ``ParameterVector`` already addresses (``plant``, ``animal``,
``chemical``, ``chemical_params``) -- not F2's own explicit exclusion (the
59 generic ``TParameter`` diagenesis values, not parsed into any live
object, so F2 cannot address them either) and not yet the loading series,
run-control (``SetupRecord``) or site-geometry fields, which are real,
addressable text but have no F2 vector entry to drive this writer from yet.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

from . import modes as _modes
from . import series_text as _st
from .series_text import format_scenario_float  # one format for every writer (TL2.3); re-exported
from .linked import block_spans, is_linked_text, refuse_linked_study


class ScenarioWriteError(Exception):
    """A parameter key could not be resolved to a real, unique location in
    the file, or the key itself is malformed. Raised before any edit is
    applied, so a failed call never returns a partially-written file."""


def windows_study_text(text: str) -> str:
    """A study's text as it is written to disk: every series line that holds
    a ``d.m.yyyy`` date in Windows' ``dd/mm/yyyy`` form, all else unchanged
    (``series_text.dot_dates_to_windows``; packet P2 addendum 3). Every
    writer of a study file uses it, so a source saved by a Finnish-locale
    Windows never gives a written study that Windows refuses."""
    try:
        return _st.dot_dates_to_windows(text)[0]
    except (_st.SeriesFormatError, ValueError) as exc:
        raise ScenarioWriteError(f"a loading series with a dot date cannot be written in Windows' form: {exc}") from None


# Field name -> the file's own key, one table per aquatox.parameter_vector
# family. Copied from the exact regex each family's parser in
# aquatox/io_utils.py reads (ScenarioIO.parse_plant_params/
# parse_animal_params/parse_chemicals) -- a single source of truth for
# "what does this field mean in the file", not a second, independently
# maintained mapping that could silently drift from what the parser reads.
_PLANT_FILE_KEYS: Dict[str, str] = {
    "light_sat": "EnteredLightSat",
    "min_light_sat": "MinLightSat",
    "max_light_sat": "MaxLightSat",
    "kp": "KPO4",
    "kn": "KN",
    "kco2": "KCarbon",
    "q10": "Q10",
    "t_opt": "TOpt",
    "t_max": "TMax",
    "t_ref": "TRef",
    "p_max": "PMax",
    "ecoeff_phyto": "ECoeffPhyto",
    "red_still_water": "Red_Still_Water",
    "n_half_sat_internal": "NHalfSatInternal",
    "p_half_sat_internal": "PHalfSatInternal",
    "max_n_uptake": "MaxNUptake",
    "max_p_uptake": "MaxPUptake",
    "min_n_ratio": "Min_N_Ratio",
    "min_p_ratio": "Min_P_Ratio",
    "resp20": "Resp20",
    "kresp": "KResp",
    "kmort": "KMort",
    "emort": "EMort",
    "ksed": "KSed",
    "esed": "ESed",
    "f_crit": "FCrit",
    "k_cap": "KCap",
    "macro_vel_max": "Macro_VelMax",
    # frac_sloughed is NOT included: the parser stores PctSloughed/100 (a
    # unit conversion), so a plain value replacement would need the inverse
    # transform. Left out rather than writing a silently-wrong value.
}
_ANIMAL_FILE_KEYS: Dict[str, str] = {
    "f_half_sat": "FHalfSat",
    "c_max": "CMax",
    "b_min": "BMin",
    "q10": "Q10",
    "t_opt": "TOpt",
    "t_max": "TMax",
    "t_ref": "TRef",
    "endog_resp": "EndogResp",
    "k_resp": "KResp",
    "k_excr": "KExcr",
    "pct_gamete": "PctGamete",
    "g_mort": "GMort",
    "k_mort": "KMort",
    "k_cap": "KCap",
    "mean_weight": "MeanWeight",
    "life_span": "LifeSpan",
    "ave_drift": "AveDrift",
    "ca": "CA",
    "cb": "CB",
    "ra": "RA",
    "rb": "RB",
    "rq": "RQ",
    "rto": "RTO",
    "rtm": "RTM",
    "rtl": "RTL",
    "rk1": "RK1",
    "rk4": "RK4",
    "act": "ACT",
    "bact": "BACT",
    "frac_in_water_col": "FracInWaterCol",
    "pref_riffle": "PrefRiffle",
    "pref_pool": "PrefPool",
    "vel_max": "VelMax",
    "fishing_frac": "Fishing_Frac",
    "p2org": "P2Org",
    "n2org": "N2Org",
    "wet2dry": "Wet2Dry",
    "burrow_index": "Burrow_Index",
}
_CHEMICAL_FILE_KEYS: Dict[str, str] = {
    "mol_weight": "MolWt",
    "solubility": "Solubility",
    "henry": "Henry",
    "vapor_pressure": "VPress",
    "log_kow": "LogKow",
}
_CHEMICAL_PARAMS_FILE_KEYS: Dict[str, str] = {
    "pka": "pka",
    "k_uncat": "KUnCat",
    "k_acid": "KAcid",
    "k_base": "KBase",
    "en": "En",
    "photolysis_rate": "PhotolysisRate",
    "km_degrdn": "KMDegrdn",
    "km_degr_anaerobic": "KMDegrAnaerobic",
    "k_p_sed": "KPSed",
    "k1_detritus": "K1Detritus",
}
#: The remineralization record (packet CAL1.1); the same fields as
#: ``parameter_vector.REMIN_FIELDS``, by the key ``ScenarioIO`` reads.
_REMIN_FILE_KEYS: Dict[str, str] = {
    "k_denitri_wat": "KDenitri_Wat",
    "k_denitri_bot": "KDenitri_Bot",
    "k_nitri": "KNitri",
    "decay_max_lab": "DecayMax_Lab",
    "decay_max_refr": "DecayMax_Refr",
    "k_sed": "KSed",
    # writer only, no vector entry: the refractory particulate detritus P
    # ratio for sediment-P variants (packet CAL2c S1)
    "p2org_refr": "P2Org_Refr",
}

_BLOCK_MARKER: Dict[str, str] = {
    "plant": "PlantRecord",
    "animal": "AnimalRecord",
    # ChemicalRecord carries both the base Chemical fields and its nested
    # ChemicalParams fields in the same block -- there is no separate
    # marker for the latter, matching parse_chemicals's own single pass.
    "chemical": "ChemicalRecord",
    "chemical_params": "ChemicalRecord",
    "remin": "ReminRecord",
}
_NAME_KEY: Dict[str, str] = {
    "plant": "PlantName",
    "animal": "AnimalName",
}
_FILE_KEYS: Dict[str, Dict[str, str]] = {
    "plant": _PLANT_FILE_KEYS,
    "animal": _ANIMAL_FILE_KEYS,
    "chemical": _CHEMICAL_FILE_KEYS,
    "chemical_params": _CHEMICAL_PARAMS_FILE_KEYS,
    # A state variable's initial condition, by its PName (packet I2).
    "initial": {"initial_cond": "InitialCond"},
    "remin": _REMIN_FILE_KEYS,
}

#: The organisms' and chemicals' own data: global in a linked study, which
#: keeps it once, in its template (packet I2, CLAUDE.md 5.88).
GLOBAL_FAMILIES = frozenset({"plant", "animal", "chemical", "chemical_params"})
#: Site data: one value per segment of a linked study, addressed there as
#: ``"initial:<SegNumber>/<PName>:initial_cond"`` and
#: ``"remin:<SegNumber>:<field>"`` (``"remin:site:<field>"`` in a
#: single-segment file).
SITE_FAMILIES = frozenset({"initial", "remin"})


def _block_spans(text: str, marker: str) -> List[Tuple[int, int]]:
    """Character-offset ``(start, end)`` of every ``"<marker>": { ... }``
    block, in file order -- the same blocks ``ScenarioIO._extract_blocks``
    finds (identical brace-depth-counting rule), but as positions in the
    original string rather than a copied substring, since writing means
    splicing the original text, not reconstructing it from parsed pieces.

    Safe against this format's real data: no quoted string value in any
    bundled scenario contains a literal brace character (checked directly
    across all six), so plain brace-counting cannot be confused by one
    hiding inside a string -- the same assumption ``_extract_blocks``
    itself already relies on, just applied to character offsets instead of
    line buffers.
    """
    tag = f'"{marker}": {{'
    spans: List[Tuple[int, int]] = []
    pos = 0
    n = len(text)
    while True:
        start = text.find(tag, pos)
        if start == -1:
            break
        depth = 0
        i = start
        end = None
        while i < n:
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
            i += 1
        if end is None:
            break
        spans.append((start, end))
        pos = end
    return spans


def _find_field_value_span(block_text: str, block_start: int, file_key: str) -> Tuple[int, int]:
    """The ``(start, end)`` character offsets, in the ORIGINAL text, of the
    whitespace-plus-number for ``"<file_key>":`` within this block --
    deliberately including the leading whitespace ``ScenarioIO._find_float``
    itself skips over (``r'"<key>":\\s*([-\\d.E+]+)'``), not just its capture
    group: the file's own format uses that whitespace to carry the sign (two
    spaces for a non-negative value, one space then ``-`` for a negative
    one, see ``format_scenario_float``), so replacing only the digits and
    leaving stale whitespace behind would corrupt that convention whenever
    a write crosses the zero boundary. Every replacement therefore supplies
    its own complete, canonical prefix.

    Raises if the key is missing, or if it appears more than once in the
    block: a field name is only safe to locate this way when it names one
    thing in this block, and duplication would mean silently guessing
    which occurrence the caller meant -- rule 1 forbids that.
    """
    pattern = re.compile(rf'"{re.escape(file_key)}":(\s*[-\d.E+]+)')
    matches = list(pattern.finditer(block_text))
    if not matches:
        raise ScenarioWriteError(f'field "{file_key}" not found in this block')
    if len(matches) > 1:
        raise ScenarioWriteError(
            f'field "{file_key}" appears {len(matches)} times in this block -- '
            "ambiguous, refusing to guess which one to write"
        )
    match = matches[0]
    return block_start + match.start(1), block_start + match.end(1)


def _state_variable_spans(text: str, start: int, end: int) -> List[Tuple[int, int]]:
    return [(a + start, b + start) for a, b in _block_spans(text[start:end], "TStateVariable")]


def _resolve_initial(text: str, instance: str, key: str) -> Tuple[int, int]:
    """The TStateVariable block holding ``instance``'s InitialCond: by its
    PName in a single-segment file; in a linked one ``SegNumber/PName``,
    the segment's state variable at the position the template names (a
    segment carries no names, only the template's order)."""
    name_pattern = re.compile(r'"PName\^":\s*"([^"]*)"')
    if not is_linked_text(text):
        for a, b in _state_variable_spans(text, 0, len(text)):
            m = name_pattern.search(text, a, b)
            if m and m.group(1) == instance:
                return a, b
        raise ScenarioWriteError(f"no state variable named {instance!r} ({key!r})")
    seg_id, sep, name = instance.partition("/")
    if not sep:
        raise ScenarioWriteError(
            f"{key!r}: in a linked study an initial condition is a site value, "
            "addressed as 'initial:<SegNumber>/<PName>:initial_cond'")
    (t0, t1), segments, _ = block_spans(text)
    if seg_id not in segments:
        raise ScenarioWriteError(f"no segment {seg_id!r} in this linked study ({key!r})")
    names = []
    for a, b in _state_variable_spans(text, t0, t1):
        m = name_pattern.search(text, a, b)
        names.append(m.group(1) if m else None)
    if names.count(name) != 1:
        raise ScenarioWriteError(f"no single state variable named {name!r} in the template ({key!r})")
    spans = _state_variable_spans(text, *segments[seg_id])
    if len(spans) != len(names):
        raise ScenarioWriteError(
            f"segment {seg_id!r} has {len(spans)} state variables, the template {len(names)} ({key!r})")
    return spans[names.index(name)]


def _resolve_remin(text: str, instance: str, key: str) -> Tuple[int, int]:
    """The ReminRecord block: the file's one in a single-segment study
    (instance ``site``), the segment's own in a linked one (instance the
    SegNumber; the template's is never written)."""
    if not is_linked_text(text):
        if instance != "site":
            raise ScenarioWriteError(f"{key!r}: a single-segment study's remin instance is 'site'")
        lo, hi = 0, len(text)
    else:
        _, segments, _ = block_spans(text)
        if instance not in segments:
            raise ScenarioWriteError(f"no segment {instance!r} in this linked study ({key!r})")
        lo, hi = segments[instance]
    spans = [(a + lo, b + lo) for a, b in _block_spans(text[lo:hi], "ReminRecord")]
    if len(spans) != 1:
        raise ScenarioWriteError(f"{len(spans)} ReminRecord blocks where one was expected ({key!r})")
    return spans[0]


def _resolve_block(text: str, family: str, instance: str, key: str) -> Tuple[int, int]:
    if family == "initial":
        return _resolve_initial(text, instance, key)
    if family == "remin":
        return _resolve_remin(text, instance, key)
    marker = _BLOCK_MARKER[family]
    spans = _block_spans(text, marker)
    if family in ("plant", "animal"):
        name_key = _NAME_KEY[family]
        name_pattern = re.compile(rf'"{name_key}":\s*"([^"]*)"')
        for start, end in spans:
            m = name_pattern.search(text, start, end)
            if m and m.group(1) == instance:
                return start, end
        raise ScenarioWriteError(f"no {family} named {instance!r} found ({key!r})")
    # chemical / chemical_params: instance is the 1-based index
    # aquatox.parameter_vector uses, matching parse_chemicals's own file-order
    # numbering.
    try:
        idx = int(instance)
    except ValueError:
        raise ScenarioWriteError(
            f"a {family} instance must be a 1-based chemical index, got {instance!r} ({key!r})"
        )
    if not (1 <= idx <= len(spans)):
        raise ScenarioWriteError(
            f"no chemical at index {idx} ({key!r}); this scenario has {len(spans)}"
        )
    return spans[idx - 1]


def apply_changes(text: str, changes: Dict[str, float]) -> str:
    """Return ``text`` with every ``key: value`` in ``changes`` written in
    -- keys use F2's own ``"family:instance:field"`` addressing
    (``aquatox.parameter_vector``) -- and nothing else touched.

    Every key is resolved *before* any edit is applied, so a bad key raises
    ``ScenarioWriteError`` and returns the input unmodified rather than
    leaving a file half-written.
    """
    if not changes:
        return text

    edits: List[Tuple[int, int, str]] = []
    linked = is_linked_text(text)
    template = block_spans(text)[0] if linked else None
    for key, value in changes.items():
        parts = key.split(":")
        if len(parts) < 3:
            raise ScenarioWriteError(
                f"malformed parameter key {key!r}, expected 'family:instance:field'"
            )
        # A PName may itself hold a colon ("Diatoms1: [Cyclotella nana]").
        family, instance, field_name = parts[0], ":".join(parts[1:-1]), parts[-1]
        if family not in _FILE_KEYS:
            raise ScenarioWriteError(f"unknown parameter family {family!r} in key {key!r}")
        file_key = _FILE_KEYS[family].get(field_name)
        if file_key is None:
            raise ScenarioWriteError(
                f"field {field_name!r} is not writable for family {family!r} ({key!r})"
            )

        block_start, block_end = _resolve_block(text, family, instance, key)
        if linked and family in GLOBAL_FAMILIES and not (
                template[0] <= block_start and block_end <= template[1]):
            raise ScenarioWriteError(
                f"{key!r}: a global parameter found outside the linked study's template")
        value_start, value_end = _find_field_value_span(
            text[block_start:block_end], block_start, file_key
        )
        edits.append((value_start, value_end, format_scenario_float(value)))

    # Apply back-to-front so earlier, still-unprocessed offsets stay valid
    # regardless of how the replacement text's length differs from the
    # original's.
    edits.sort(key=lambda e: e[0], reverse=True)
    out = text
    for start, end, replacement in edits:
        out = out[:start] + replacement + out[end:]
    return out


def write_scenario(
    source_path: str | Path, output_path: str | Path, changes: Dict[str, float],
    model_mode: str | None = None, load_scales=None,
) -> None:
    """Read ``source_path``, apply ``changes``, write the result to
    ``output_path``.

    Reads and writes raw bytes, decoded/encoded as latin-1 -- a strict,
    lossless bijection over every byte value 0-255, so nothing about the
    source's actual bytes (its line endings included) can be altered by
    the decode/re-encode round-trip itself, only by an edit this module
    was explicitly asked to make. This sidesteps CLAUDE.md rule 3's CRLF
    trap by construction: there is no text-mode ``open()`` in this path for
    Python's own newline translation to interfere with. The one change not
    asked for: series lines with ``d.m.yyyy`` dates are written in Windows'
    ``dd/mm/yyyy`` form (``windows_study_text``, packet P2 addendum 3).

    ``model_mode`` is the mode the values were obtained in; "corrected"
    warns (``modes.CorrectedModeWarning``): Windows runs the file in its own
    mode and will not reproduce the result (packet H13).

    ``load_scales``: a ``Simulation`` parsed from ``source_path`` whose
    loads the port has scaled (scenario drivers, ``scale_p_load``); its
    ``LoadingSlot.scale`` factors are baked into the written values
    (``bake_load_scales``, packet MW1).
    """
    _modes.warn_if_corrected(model_mode, output_path)
    raw = Path(source_path).read_bytes()
    text = raw.decode("latin-1")
    refuse_linked_study(text, source_path)
    new_text = apply_changes(text, changes)
    if load_scales is not None:
        new_text = bake_load_scales(new_text, load_scales)
    Path(output_path).write_bytes(windows_study_text(new_text).encode("latin-1"))


def write_linked_study(
    source_path: str | Path, output_path: str | Path, changes: Dict[str, float],
    model_mode: str | None = None,
) -> None:
    """``write_scenario`` for a linked study (packet I2): a global parameter
    (``GLOBAL_FAMILIES``) is written once, in the template, which Windows
    applies to every segment; a site value (``SITE_FAMILIES``) only in its
    own segment's block. Everything else is left byte for byte, except that
    series lines with ``d.m.yyyy`` dates are written in Windows' form
    (``windows_study_text``). ``model_mode`` as in ``write_scenario``."""
    _modes.warn_if_corrected(model_mode, output_path)
    raw = Path(source_path).read_bytes()
    text = raw.decode("latin-1")
    if not is_linked_text(text):
        raise ScenarioWriteError(f"{Path(source_path).name} is not a linked study; use write_scenario")
    Path(output_path).write_bytes(windows_study_text(apply_changes(text, changes)).encode("latin-1"))


# -- adding a state variable (packet CAL2b B3) --------------------------------

_OBJECT_START = re.compile(r'\n   "ObjID": \d+\n')
_VERSION = re.compile(r'"VersionWrite":\s*"([0-9.]+)\s*"')
_COUNT_HEAD = ' "TStates": {\n  "TCollection": {\n   "Count": '
# solver scratch a saved study carries per state variable; a fresh block starts them at 0
_SCRATCH = ("yHold", "YOrig", "yout", "stepres[1]", "yError", "yScale")


def _version(text: str) -> float:
    m = _VERSION.search(text)
    if not m:
        raise ScenarioWriteError("no VersionWrite in the file")
    return float(m.group(1))


def _state_objects(text: str) -> List[Tuple[int, int, int]]:
    """``(start, end, nState)`` of every object in the TStates collection, in
    file order; ``start`` is the newline before its ``"ObjID"`` line."""
    head = text.index(_COUNT_HEAD)
    count = int(text[head + len(_COUNT_HEAD):text.index("\n", head + len(_COUNT_HEAD))])
    end = text.index("\n  }\n", head)               # the TCollection's closing brace
    starts = [m.start() for m in _OBJECT_START.finditer(text, head, end)] + [end]
    out = []
    for a, b in zip(starts, starts[1:]):
        m = re.search(r'"nState": (\d+)\n', text[a:b])
        out.append((a, b, int(m.group(1))))
    if len(out) != count:
        raise ScenarioWriteError(f"TStates Count {count}, {len(out)} objects found")
    return out


def state_variable_block(template: str, nstate: int, target_version: float, initial_cond: float) -> str:
    """The object of state variable ``nstate`` in ``template`` (LF line ends),
    rewritten for a file saved by AQUATOX ``target_version``: InitialCond and
    State set to ``initial_cond``, the solver scratch to 0, and the loadings
    record's ``"Hourly"`` line present only when the version reads it
    (loading.inc:413, ``ReadVersionNum > 3.971``; TStateVariable.Load,
    StorLoad.inc:1009-1140, has no other field gated between 3.9 and
    3.972)."""
    template = template.replace("\r\n", "\n")
    found = [(a, b) for a, b, n in _state_objects(template) if n == nstate]
    if len(found) != 1:
        raise ScenarioWriteError(f"template has {len(found)} objects with nState {nstate}")
    block = template[slice(*found[0])]
    if "\n    \"TStateVariable\": {" in block or "\n     \"TStateVariable\": {" in block:
        raise ScenarioWriteError(f"nState {nstate}: only a plain TStateVariable object can be copied")

    def put(key: str, value: float, s: str) -> str:
        s2, k = re.subn(rf'("{re.escape(key)}":)\s*\S+', lambda m: m.group(1) + format_scenario_float(value), s, count=1)
        if k != 1:
            raise ScenarioWriteError(f"nState {nstate}: no {key} field")
        return s2

    block = put("InitialCond", initial_cond, block)
    block = put("State", initial_cond, block)
    for key in _SCRATCH:
        block = put(key, 0.0, block)
    hourly = re.search(r'\n +"Hourly": (TRUE|FALSE)', block)
    if target_version > 3.971 and hourly is None:
        block = re.sub(r'(\n( +)"ConstLoad": [^\n]*)', r'\1\n\2"Hourly": FALSE', block, count=1)
    elif target_version <= 3.971 and hourly is not None:
        block = block[:hourly.start()] + block[hourly.end():]
    return block


def add_state_variables(text: str, template: str, initial: Dict[int, float]) -> str:
    """``text`` with the state variables ``initial`` names ({nState: initial
    condition}) copied from ``template`` (``state_variable_block``),
    each inserted in nState order after the last object with a lower one,
    and TStates' Count raised. Single-segment files; line ends kept."""
    refuse_linked_study(text, "source")
    eol = "\r\n" if "\r\n" in text[:4000] else "\n"
    text = text.replace("\r\n", "\n")
    template = template.replace("\r\n", "\n")
    version = _version(text)
    for nstate, ic in sorted(initial.items()):
        objs = _state_objects(text)
        if any(n == nstate for _, _, n in objs):
            raise ScenarioWriteError(f"the file already has nState {nstate}")
        block = state_variable_block(template, nstate, version, ic)
        at = max((b for _, b, n in objs if n < nstate), default=objs[0][0])
        text = text[:at] + block + text[at:]
        k = text.index(_COUNT_HEAD) + len(_COUNT_HEAD)
        e = text.index("\n", k)
        text = text[:k] + str(int(text[k:e]) + 1) + text[e:]
    return text.replace("\n", eol) if eol != "\n" else text


def set_last_day(text: str, last_day) -> str:
    """``text`` with the SetupRecord's ``"LastDay"`` (a Delphi TDateTime) set
    to ``last_day``, so Windows runs to that day without the user changing
    the period (packet CAL2b B3). Single-segment files."""
    from .setup_record import datetime_to_pascal
    refuse_linked_study(text, "source")
    k = text.index('"SetupRecord": {')
    m = re.compile(r'("LastDay":)\s*\S+').search(text, k)
    if m is None or text.find("}", k) < m.start():
        raise ScenarioWriteError("no LastDay in the SetupRecord")
    return text[:m.start()] + m.group(1) + format_scenario_float(datetime_to_pascal(last_day)) + text[m.end():]


#: A loadings record's slots, each from its marker line to the next
#: (TLoadingsRecord as StorLoad writes it); the inflow slot is the head.
_SLOT_MARKERS = (("inflow", None), ("point_source", "Point Source Loadings:"),
                 ("direct_precip", "Direct Precip Loadings:"), ("nonpoint_source", "NonPoint Source Loadings:"))


def map_loading(text: str, slot: str, fn, pname: str | None = None, record: str = " LoadingsRecord") -> str:
    """``text`` with ``fn`` applied to one loading slot's constant and to
    every value of its time series (packet CAL2c S1): the record of the state
    variable named ``pname``, or, without one, the file's single ``record``
    block (``"Susp&Diss LoadingsRecord"``: the detrital input's organic
    matter). Nothing else is touched. Single-segment files."""
    refuse_linked_study(text, "source")
    if slot not in [s for s, _ in _SLOT_MARKERS]:
        raise ScenarioWriteError(f"unknown loading slot {slot!r}")
    slots = _slot_spans(text, pname, record)
    if slot not in slots:
        raise ScenarioWriteError(f"no {slot} slot in this {record.strip()!r} block")
    lo, hi = slots[slot]
    section = text[lo:hi]
    const = "ConstLoad" if slot == "inflow" else "Alt_ConstLoad"
    m = re.compile(rf'"{const}":(\s*[-\d.E+]+)').search(section)
    if m is None:
        raise ScenarioWriteError(f'no "{const}" in the {slot} slot')
    section = section[:m.start(1)] + format_scenario_float(fn(float(m.group(1)))) + section[m.end(1):]
    s = re.compile(r"(?:Alt\. )?Time Series Loadings: n=(\d+);[^\n]*").search(section)
    if s is None:
        raise ScenarioWriteError(f"no time series line in the {slot} slot")
    # Packet TL2.3: written in Windows' form (series_text), whatever form the
    # dates were read in; the dates themselves are kept.
    try:
        head, body = s.group(0).split(": n=", 1)[0], s.group(0).split(";", 1)[1]
        pts = _st.split_points(body)
        if len(pts) != int(s.group(1)):
            raise ScenarioWriteError(f"the {slot} series does not hold n={s.group(1)} values")
        pts = [(_st.windows_date_text(d), format_scenario_float(fn(float(v))).strip()) for d, v in pts]
    except _st.SeriesFormatError as exc:
        raise ScenarioWriteError(f"the {slot} series: {exc}") from None
    line = f"{head}: n={len(pts)};" + _st.series_body(pts)
    section = section[:s.start()] + line + section[s.end():]
    return text[:lo] + section + text[hi:]


def _slot_spans(text: str, pname: str | None, record: str) -> Dict[str, Tuple[int, int]]:
    """Slot name -> (start, end) of each slot the record holds. A record may
    carry the inflow slot only (e.g. carbon dioxide's)."""
    if pname is not None:
        if not is_linked_text(text):
            names = re.findall(r'"PName\^":\s*"([^"]*)"', text)
            if names.count(pname) > 1:
                # e.g. the optional Finnish study's "Undisplayed": two animals and three water
                # detritus compartments; the first match would be the wrong
                # record (packet MW1).
                raise ScenarioWriteError(
                    f"{names.count(pname)} state variables are named {pname!r}; cannot tell which "
                    f"{record.strip()!r} is meant")
        a, b = _resolve_initial(text, pname, f"loading:{pname}")
        spans = [(x + a, y + a) for x, y in _block_spans(text[a:b], record)]
    else:
        spans = _block_spans(text, record)
    if len(spans) != 1:
        raise ScenarioWriteError(f"{len(spans)} {record.strip()!r} blocks where one was expected")
    start, end = spans[0]
    found = [("inflow", start)]
    for name, marker in _SLOT_MARKERS[1:]:
        k = text.find(marker, start, end)
        if k >= 0:
            found.append((name, k))
    found.sort(key=lambda s: s[1])
    return {name: (k, found[i + 1][1] if i + 1 < len(found) else end) for i, (name, k) in enumerate(found)}


def loading_slots(text: str, pname: str | None = None, record: str = " LoadingsRecord") -> List[str]:
    """The slots (inflow, point_source, direct_precip, nonpoint_source) the
    record holds."""
    return list(_slot_spans(text, pname, record))


#: ``scale_loads`` targets: (pname or None, record) pairs per nutrient, as
#: ``scenarios.load_records`` scales them (packet R1): P = phosphate, the
#: detrital input and every organism's own loading; N = nitrate and ammonia.
DETRITAL_INPUT_RECORD = "Susp&Diss LoadingsRecord"


def load_targets(study_path, nutrient: str) -> List[Tuple[str | None, str]]:
    """(pname, record) of every loading ``scale_loads`` scales for
    ``nutrient`` ("P", "PO4" or "N"), read from the parsed study, so the
    text variant moves exactly what the ``P_load`` / ``PO4_load`` /
    ``N_load`` drivers move."""
    from . import evaluator as _ev
    from .scenarios import load_records
    sim = _ev.load_study(study_path).template()
    out: List[Tuple[str | None, str]] = []
    for desc, rec in load_records(sim, {"P": "P_load", "PO4": "PO4_load", "N": "N_load"}[nutrient]):
        if loads_nothing(rec):
            continue        # scaling changes nothing (MW1: the optional Finnish study's "Undisplayed" animals)
        out.append((None, DETRITAL_INPUT_RECORD) if desc == "detrital input" else (desc, " LoadingsRecord"))
    return out


def _slot_loads_nothing(slot) -> bool:
    """Whether every value the file holds in ``slot`` is 0 (or absent), so
    that scaling it changes neither the run nor the text's meaning."""
    if slot.const_load not in (None, 0.0):
        return False
    return not any(v != 0.0 for v in slot.series.values())


def loads_nothing(record) -> bool:
    """``_slot_loads_nothing`` for all four slots of a ``LoadingRecord``."""
    return all(_slot_loads_nothing(sl) for sl in record.slots())


def scale_loads(text: str, targets: List[Tuple[str | None, str]], factor: float) -> str:
    """``text`` with every slot (constant and series) of each target record
    multiplied by ``factor`` (packet R2 A1, ``main.py --scale-load``).
    Single-segment files."""
    for pname, record in targets:
        for slot in loading_slots(text, pname, record):
            text = map_loading(text, slot, lambda v: v * factor, pname=pname, record=record)
    return text


def scaled_slots(sim) -> List[Tuple[str | None, str, str, float]]:
    """(pname or None, record, slot, scale) of every loading slot of ``sim``
    the port has scaled (``LoadingSlot.scale`` != 1; packet MW1) and that
    holds a value other than 0 (scaling 0 changes nothing): each state
    variable's own ``LoadingsRecord`` by its PName, the detrital input's
    ``Susp&Diss LoadingsRecord`` with pname None."""
    out: List[Tuple[str | None, str, str, float]] = []
    for sv in sim.state_vars:
        rec = getattr(sv, "loadings", None)
        if rec is None:
            continue
        out += [(sv.name, " LoadingsRecord", sl.slot, sl.scale) for sl in rec.slots()
                if sl.scale != 1.0 and not _slot_loads_nothing(sl)]
    di = getattr(sim.env, "detrital_input", None)
    if di is not None:
        out += [(None, DETRITAL_INPUT_RECORD, sl.slot, sl.scale) for sl in di.load.slots()
                if sl.scale != 1.0 and not _slot_loads_nothing(sl)]
        for frac in (di.percent_part, di.percent_refr):
            if any(sl.scale != 1.0 for sl in frac.slots()):
                raise ScenarioWriteError("a detrital-input percentage record is scaled; nothing writes that")
    return out


def bake_load_scales(text: str, sim) -> str:
    """``text`` with each load scaling the port made on ``sim`` multiplied
    into the slot's values, constant and series alike (``map_loading``); the
    file's MultLdg is left as it is (packet MW1). A Windows control run sets
    the nutrient, detritus, sediment and toxicant MultLdg to 1
    (``Control_Opt_Rec`` SetMult, AQSTUDY.inc), so a scaling written as
    MultLdg would vanish there; written into the values it acts in both the
    control and the perturbed run, in Windows and in the port. A slot the record does not hold in the text (e.g.
    carbon dioxide's record has the inflow slot only) loads nothing, so
    there is nothing to scale. Single-segment files."""
    for pname, record, slot, factor in scaled_slots(sim):
        if slot in loading_slots(text, pname, record):
            text = map_loading(text, slot, lambda v, f=factor: v * f, pname=pname, record=record)
    return text


def set_diagenesis(text: str, changes: Dict[str, float]) -> str:
    """``text`` with the chapter 7 ``TParameter(<symbol>)`` values set
    (vector keys ``diagenesis:<symbol>``; packet R2, so a calibrated Dd or
    w2 can be written back). Single-segment files; every symbol is resolved
    before any edit."""
    refuse_linked_study(text, "source")
    edits = []
    for symbol, value in changes.items():
        marker = f'"TParameter({symbol})": {{'
        k = text.find(marker)
        if k < 0 or text.find(marker, k + 1) >= 0:
            raise ScenarioWriteError(f"diagenesis:{symbol}: {'no' if k < 0 else 'more than one'} "
                                     f"TParameter({symbol}) block")
        m = re.compile(r'"Val":(\s*[-\d.E+]+)').search(text, k, text.find("}", k))
        if m is None:
            raise ScenarioWriteError(f'diagenesis:{symbol}: no "Val" in its block')
        edits.append((m.start(1), m.end(1), format_scenario_float(value)))
    for a, b, rep in sorted(edits, reverse=True):
        text = text[:a] + rep + text[b:]
    return text
