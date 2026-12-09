# aquatox/linked_edit.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: linkedsegs.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Editing a linked study's text in place: remove segments, set a
link's water flow, set one loading slot of a segment's state variable or of
its detrital input. Everything else is kept byte for byte, so the file keeps
the key layout Windows AQUATOX writes (TLinkedSegs.StoreLS, linkedsegs.inc)
and the port's reader (``aquatox.linked``) reads it unchanged.

Series are written as the file writes them:

- a loading slot's series on one line, ``Time Series Loadings: n=<n>;dd/mm/yyyy,
  <value>; ...`` (``series_text.format_series_line``: Windows' own form, packet
  TL2.3; ``Alt. Time Series Loadings`` in the point-source,
  direct-precipitation and nonpoint-source slots), with ``UseConstant`` /
  ``Alt_UseConstant`` FALSE so the series is the loading in force;
- a link's series as a ``TCollection`` of ``ObjID`` / ``Date`` (Pascal day
  number) / ``Loading`` triples, the ObjID kept from the collection it
  replaces.

A water-volume record reuses the slots (TVolume.CalculateLoad, Table 3): the
point-source slot is the volume screen's InflowLoad (m3/d), the
direct-precipitation slot its DischargeLoad (m3/d); in linked mode with the
Dynamic method the links' flows add to both (TVolume.Calculate_Linked_Inflow,
CalculateLinkedDischarge).

The functions take and return text with ``\n`` line ends; ``read_text`` /
``write_text`` here convert from and to the CRLF a Windows-written study has.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from . import series_text as _st
from .linked import block_spans, is_linked_text
from .scenario_writer import (
    ScenarioWriteError, _block_spans, _resolve_initial, format_scenario_float,
)

PASCAL_EPOCH = datetime(1899, 12, 30)
SLOTS = ("inflow", "point_source", "direct_precip", "nonpoint_source")
_SLOT_MARKERS = {"point_source": "Point Source Loadings:", "direct_precip": "Direct Precip Loadings:",
                 "nonpoint_source": "NonPoint Source Loadings:"}
DETRITAL_INPUT = "Susp&Diss LoadingsRecord"


def read_text(path) -> Tuple[str, str]:
    """(text with \n line ends, the file's own line end)."""
    raw = Path(path).read_bytes().decode("latin-1")
    eol = "\r\n" if "\r\n" in raw[:4096] else "\n"
    return raw.replace("\r\n", "\n"), eol


def write_text(path, text: str, eol: str = "\r\n", normalise_dates: bool = False) -> int:
    """Write ``text`` with ``eol`` line ends. With ``normalise_dates`` every
    loading series is first put in Windows' ``dd/mm/yyyy`` form, the ones
    the file brought along included (series_text.normalise_series_dates,
    packet TL2.3). Returns the number of series lines so rewritten."""
    n = 0
    if normalise_dates:
        text, n = _st.normalise_series_dates(text)
    Path(path).write_bytes(text.replace("\n", eol).encode("latin-1"))
    return n


# ---------------------------------------------------------------------------
# Segments and links
# ---------------------------------------------------------------------------

def _links_span(text: str) -> Tuple[int, int, int]:
    """(start of the links' TCollection, start of its Count value, end of the
    Count line)."""
    _, _, links_at = block_spans(text)
    if links_at is None:
        raise ScenarioWriteError("no link collection after the segments")
    m = re.compile(r'\n "TCollection": \{\n  "Count": (\d+)\n').match(text, links_at)
    if m is None:
        raise ScenarioWriteError("the link collection does not open as expected")
    return links_at, m.start(1), m.end(1)


def link_spans(text: str) -> List[Tuple[int, int, str, str]]:
    """(start, end, FromID, ToID) of every link block, in file order. A block
    runs from its ``"Name"`` line to the next one (or the ``"Notes"`` line that
    follows the last link)."""
    links_at, _, count_end = _links_span(text)
    starts = [m.start() for m in re.finditer(r'^  "Name": "[^"]*"\n  "FromID":', text[links_at:], re.M)]
    starts = [links_at + s for s in starts]
    tail = re.compile(r'^\s*"Notes":', re.M).search(text, starts[-1] if starts else count_end)
    end_all = tail.start() if tail else len(text)
    out = []
    for a, b in zip(starts, starts[1:] + [end_all]):
        f = re.search(r'"FromID": "([^"]*)"', text[a:b]).group(1)
        t = re.search(r'"ToID": "([^"]*)"', text[a:b]).group(1)
        out.append((a, b, f, t))
    return out


def drop_segments(text: str, seg_ids: Iterable[str]) -> str:
    """``text`` without the segments ``seg_ids`` and every link that touches
    one; both collection counts (segments, links) follow."""
    if not is_linked_text(text):
        raise ScenarioWriteError("not a linked study")
    drop = set(seg_ids)
    _, segments, _ = block_spans(text)
    missing = drop - set(segments)
    if missing:
        raise ScenarioWriteError(f"no segment {sorted(missing)} in this linked study")
    # links first (they follow the segments, so their offsets are later)
    links = link_spans(text)
    kept_links = [x for x in links if x[2] not in drop and x[3] not in drop]
    for a, b, f, t in reversed(links):
        if f in drop or t in drop:
            text = text[:a] + text[b:]
    _, c0, c1 = _links_span(text)
    text = text[:c0] + str(len(kept_links)) + text[c1:]
    _, segments, _ = block_spans(text)
    for seg_id in reversed(list(segments)):
        if seg_id in drop:
            a, b = segments[seg_id]
            text = text[:a] + text[b:]
    # the segments' TCollection count: the line right before the first segment
    (t0, t1), segments, _ = block_spans(text)
    m = re.compile(r' "TCollection": \{\n  "Count": (\d+)\n$').search(text, 0, t1)
    if m is None:
        raise ScenarioWriteError("no segment count before the first segment")
    return text[:m.start(1)] + str(len(segments)) + text[m.end(1):]


def _series_collections(block: str) -> List[Tuple[int, int]]:
    """(start, end) in ``block`` of each series TCollection of a link, in file
    order: Diffusion, WaterFlow, XSection, then three BedLoad series."""
    out = []
    for m in re.finditer(r'^  "Hourly": (?:TRUE|FALSE)\n  "TCollection": \{\n', block, re.M):
        end = block.index("\n   }\n", m.end() - 1) + len("\n   }\n")
        out.append((m.start(), end))
    return out


def set_link_flow(text: str, from_id: str, to_id: str, series: Dict[datetime, float]) -> str:
    """``text`` with the WaterFlow series (m3/d) of the one link from
    ``from_id`` to ``to_id`` replaced by ``series``."""
    hits = [x for x in link_spans(text) if x[2] == from_id and x[3] == to_id]
    if len(hits) != 1:
        raise ScenarioWriteError(f"{len(hits)} links {from_id} -> {to_id} where one was expected")
    a, b, _, _ = hits[0]
    block = text[a:b]
    cols = _series_collections(block)
    if len(cols) < 2:
        raise ScenarioWriteError(f"link {from_id} -> {to_id}: no WaterFlow series")
    c0, c1 = cols[1]
    old = block[c0:c1]
    obj = re.search(r'"ObjID": (\d+)', old)
    obj_id = obj.group(1) if obj else "1003"
    lines = ['  "Hourly": FALSE', '  "TCollection": {', f'   "Count": {len(series)}']
    for d in sorted(series):
        lines += [f'   "ObjID": {obj_id}',
                  f'   "Date":{format_scenario_float((d - PASCAL_EPOCH).total_seconds() / 86400.0)}',
                  f'   "Loading":{format_scenario_float(series[d])}']
    new = "\n".join(lines) + "\n   }\n"
    return text[:a] + block[:c0] + new + block[c1:] + text[b:]


# ---------------------------------------------------------------------------
# Loading slots
# ---------------------------------------------------------------------------

def _record_span(text: str, seg_id: str, pname: Optional[str], record: str) -> Tuple[int, int]:
    if pname is not None:
        lo, hi = _resolve_initial(text, f"{seg_id}/{pname}", f"loading:{seg_id}/{pname}")
        marker = record
    else:
        _, segments, _ = block_spans(text)
        if seg_id not in segments:
            raise ScenarioWriteError(f"no segment {seg_id!r}")
        lo, hi = segments[seg_id]
        marker = record
    spans = [(x + lo, y + lo) for x, y in _block_spans(text[lo:hi], marker)]
    if len(spans) != 1:
        raise ScenarioWriteError(f"{len(spans)} {marker!r} blocks in segment {seg_id} where one was expected")
    return spans[0]


def _slot_span(text: str, rec: Tuple[int, int], slot: str) -> Tuple[int, int]:
    a, b = rec
    found = [("inflow", a)]
    for name, marker in _SLOT_MARKERS.items():
        k = text.find(marker, a, b)
        if k >= 0:
            found.append((name, k))
    found.sort(key=lambda s: s[1])
    names = [n for n, _ in found]
    if slot not in names:
        raise ScenarioWriteError(f"no {slot} slot in this record")
    i = names.index(slot)
    return found[i][1], (found[i + 1][1] if i + 1 < len(found) else b)


def set_loading(text: str, seg_id: str, slot: str, *, pname: Optional[str] = None,
                record: str = " LoadingsRecord", series: Optional[Dict[datetime, float]] = None,
                constant: Optional[float] = None) -> str:
    """``text`` with one loading slot of segment ``seg_id`` set: the state
    variable ``pname``'s record (by the template's order), or without one the
    segment's single ``record`` block (``DETRITAL_INPUT``: the detrital
    input's organic matter). With ``series`` the slot reads it (UseConstant
    FALSE, MultLdg 1); with ``constant`` alone it reads the constant
    (UseConstant TRUE, MultLdg 1, the series emptied)."""
    if slot not in SLOTS:
        raise ScenarioWriteError(f"unknown loading slot {slot!r}")
    if (series is None) == (constant is None):
        raise ScenarioWriteError("give either a series or a constant")
    rec = _record_span(text, seg_id, pname, record)
    lo, hi = _slot_span(text, rec, slot)
    section = text[lo:hi]
    alt = slot != "inflow"
    pre = "Alt_" if alt else ""
    use = re.compile(rf'"{pre}UseConstant": (TRUE|FALSE)')
    cst = re.compile(rf'"{pre}ConstLoad":(\s*[-\d.E+]+)')
    ser = re.compile(r"(?:Alt\. )?Time Series Loadings: n=\d+;[^\n]*")
    mul = re.compile(rf'"{pre}MultLdg":(\s*[-\d.E+]+)')
    for rx, what in ((use, "UseConstant"), (cst, "ConstLoad"), (ser, "series line"), (mul, "MultLdg")):
        if rx.search(section) is None:
            raise ScenarioWriteError(f"segment {seg_id} {pname or record.strip()} {slot}: no {what}")
    head = "Alt. Time Series Loadings" if alt else "Time Series Loadings"
    if series is not None:
        try:
            line = _st.format_series_line(head, series)
        except _st.SeriesFormatError as exc:
            raise ScenarioWriteError(f"segment {seg_id} {pname or record.strip()} {slot}: {exc}") from None
        section = use.sub(f'"{pre}UseConstant": FALSE', section, count=1)
    else:
        line = f"{head}: n=0;"
        section = use.sub(f'"{pre}UseConstant": TRUE', section, count=1)
        section = cst.sub(lambda m: f'"{pre}ConstLoad":' + format_scenario_float(constant), section, count=1)
    section = ser.sub(lambda m: line, section, count=1)
    section = mul.sub(lambda m: f'"{pre}MultLdg":' + format_scenario_float(1.0), section, count=1)
    return text[:lo] + section + text[hi:]
