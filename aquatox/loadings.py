# aquatox/loadings.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: global.pas, loading.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Boundary-condition loadings as the Windows AQUATOX GUI writes them.

Every state variable in a scenario export carries one ``LoadingsRecord``
sub-block, and that block always holds the same four slots in the same order::

     " LoadingsRecord": {
      "NoUserLoad": FALSE
      "UseConstant": FALSE
      "ConstLoad":  1.70000000000000E+0000
      Time Series Loadings: n=391;08/01/1992,  3.110E+0000; ...
      "MultLdg":  1.00000000000000E+0000
      Point Source Loadings:
      "Alt_UseConstant": TRUE
      "Alt_ConstLoad":  0.00000000000000E+0000
      Alt. Time Series Loadings: n=0;
      "Alt_MultLdg":  1.00000000000000E+0000
      Direct Precip Loadings:
      ... same four keys ...
      NonPoint Source Loadings:
      ... same four keys ...
      }

The four slots are the boundary conditions the technical documentation lists
for a site: "water inflow, point sources, nonpoint sources, direct
precipitation" (section 1.1, Table 1, Boundary Conditions). Each slot is
either a constant (``UseConstant``/``ConstLoad``, ``Alt_UseConstant``/
``Alt_ConstLoad``) or a dated time series (``Time Series Loadings: n=X``,
``Alt. Time Series Loadings: n=X``), and carries a multiplier
(``MultLdg``/``Alt_MultLdg``) that scales whichever of the two is in force.

Section 2.3 (Input Data) states how a series is read: the value for the day if
present, a linear interpolation between the surrounding dates if not, and an
assumed annual cycle outside the span of the series. ``Environment`` already
implements that, so this module only reads; it does not interpolate.

The water-volume variable reuses the same four slots for different quantities.
Section 3.1, Table 3 (Computation of Volume, Inflow, and Discharge) names them
InflowLoad, DischargeLoad and KnownVals, and the file lays them out as:

    base slot              KnownVals   -- known water volume (cu.m)
    Point Source slot      InflowLoad  -- inflow (cu.m/d)
    Direct Precip slot     DischargeLoad -- discharge (cu.m/d)
    NonPoint Source slot   unused (zero in all six bundled scenarios)

That reading was verified against the six scenario files: the optional Finnish study's
base ``ConstLoad`` equals its initial volume exactly (8.316E8 cu.m) while its
Point Source and Direct Precip constants are the 1992 mean inflow and
discharge named in its own ``LoadNotes``, and Lake Jesup's base series carries
volumes (~8.4E7 cu.m) rather than daily flows. Use the
``water_volume_*`` helpers below rather than the generic field names when
reading a TVolume variable, so the reinterpretation stays explicit.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# Slot identifiers, in the order the file writes them.
SLOT_INFLOW = "inflow"
SLOT_POINT_SOURCE = "point_source"
SLOT_DIRECT_PRECIP = "direct_precip"
SLOT_NONPOINT_SOURCE = "nonpoint_source"

SLOT_ORDER = (SLOT_INFLOW, SLOT_POINT_SOURCE, SLOT_DIRECT_PRECIP, SLOT_NONPOINT_SOURCE)

# The header line that introduces each alternative slot.
_SLOT_HEADERS: Tuple[Tuple[str, str], ...] = (
    (SLOT_POINT_SOURCE, "Point Source Loadings:"),
    (SLOT_DIRECT_PRECIP, "Direct Precip Loadings:"),
    (SLOT_NONPOINT_SOURCE, "NonPoint Source Loadings:"),
)

_SERIES_RE = re.compile(
    r"(?:Alt\.\s*)?Time Series Loadings:\s*n=(\d+);(.*)", re.DOTALL
)
_KEY_LINE_RE = re.compile(r'^\s*"')
_DATE_FORMATS = ("%d/%m/%Y", "%d.%m.%Y")


def _parse_date(raw: str) -> Optional[datetime]:
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


def _parse_series_blob(blob: str) -> Dict[datetime, float]:
    """Turn ``date, value;`` pairs into a dated series."""
    series: Dict[datetime, float] = {}
    for entry in blob.split(";"):
        entry = entry.strip()
        if not entry or "," not in entry:
            continue
        date_text, value_text = entry.split(",", 1)
        stamp = _parse_date(date_text.strip())
        if stamp is None:
            continue
        try:
            series[stamp] = float(value_text.strip())
        except ValueError:
            continue
    return series


def _find(text: str, pattern: str) -> Optional[str]:
    match = re.search(pattern, text)
    return match.group(1) if match else None


def _find_float(text: str, pattern: str) -> Optional[float]:
    raw = _find(text, pattern)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _find_bool(text: str, pattern: str) -> Optional[bool]:
    raw = _find(text, pattern)
    if raw is None:
        return None
    return raw.upper() == "TRUE"


@dataclass
class LoadingSlot:
    """One of the four loading slots of a ``LoadingsRecord``.

    ``declared_count`` is the ``n=`` the file writes; it is kept so a caller
    can check it against ``len(series)`` instead of trusting the parse.

    The series text is held raw and parsed on first access: a single scenario
    can carry hundreds of thousands of dated points (Lake Jesup's inflow alone
    has 7912), and most of them are never read.
    """

    slot: str
    use_constant: Optional[bool] = None
    const_load: Optional[float] = None
    mult_ldg: Optional[float] = None
    declared_count: int = 0
    raw_series: str = ""
    #: the port's own load scaling (scenario drivers, pulses, ``remove``,
    #: ``curation.scale_p_load``), kept apart from the file's MultLdg so that
    #: a control run, which sets MultLdg to 1 (``Control_Opt_Rec`` SetMult),
    #: keeps it; the writer bakes it into the values
    #: (``scenario_writer.bake_load_scales``; packet MW1)
    scale: float = 1.0
    _series: Optional[Dict[datetime, float]] = field(
        default=None, init=False, repr=False, compare=False
    )
    #: (series, factor, scaled series) of the last ``read_series``
    _read: Optional[tuple] = field(default=None, init=False, repr=False, compare=False)

    @property
    def series(self) -> Dict[datetime, float]:
        if self._series is None:
            self._series = _parse_series_blob(self.raw_series) if self.raw_series else {}
        return self._series

    @property
    def has_series(self) -> bool:
        """Whether the series is the loading in force: Windows reads the
        constant whenever ``UseConstant`` is TRUE (TStateVariable.
        GetInflowLoad, loading.inc ReturnAltLoad), even if the file still
        carries a series (lake B 7 keeps 1992 the optional Finnish study series under
        TRUE flags; CLAUDE.md 5.73)."""
        if self.use_constant is True:
            return False
        return self.file_has_series

    @property
    def file_has_series(self) -> bool:
        """Whether the file carries a series here, whatever the flag says:
        TVolume.CalculateLoad reads KnownVals from the series alone."""
        return self.declared_count > 0 and bool(self.series)

    @property
    def multiplier(self) -> float:
        """``MultLdg``, defaulting to 1.0 when the file omits it."""
        return 1.0 if self.mult_ldg is None else self.mult_ldg

    @property
    def factor(self) -> float:
        """``MultLdg`` times the port's ``scale``: what multiplies the
        loading. With ``scale`` 1 it is ``MultLdg`` exactly."""
        return self.multiplier * self.scale

    def scaled_series(self) -> Dict[datetime, float]:
        """The time series with ``MultLdg`` (and ``scale``) applied."""
        factor = self.factor
        if factor == 1.0:
            return dict(self.series)
        return {stamp: value * factor for stamp, value in self.series.items()}

    def read_series(self) -> Dict[datetime, float]:
        """``scaled_series()`` for the model's reads, kept while the series
        object and the factor stay the same (packet R1: a resampled 30-year
        daily series would otherwise be copied at every read). The caller
        must not change it."""
        series, factor = self.series, self.factor
        last = self._read
        if last is None or last[0] is not series or last[1] != factor or len(last[2]) != len(series):
            last = (series, factor, self.scaled_series())
            self._read = last
        return last[2]

    def scaled_constant(self) -> Optional[float]:
        """The constant loading with ``MultLdg`` (and ``scale``) applied,
        or None."""
        if self.const_load is None:
            return None
        return self.const_load * self.factor

    def is_constant(self) -> bool:
        """True when this slot supplies a constant rather than a series.

        ``UseConstant`` decides, as in Windows; a series kept under a TRUE
        flag is not read (``has_series``).
        """
        if self.has_series:
            return False
        return self.const_load is not None


@dataclass
class LoadingRecord:
    """The whole ``LoadingsRecord`` of one state variable."""

    name: Optional[str] = None
    units: Optional[str] = None
    no_user_load: Optional[bool] = None
    hourly: Optional[bool] = None
    inflow: LoadingSlot = field(default_factory=lambda: LoadingSlot(SLOT_INFLOW))
    point_source: LoadingSlot = field(
        default_factory=lambda: LoadingSlot(SLOT_POINT_SOURCE)
    )
    direct_precip: LoadingSlot = field(
        default_factory=lambda: LoadingSlot(SLOT_DIRECT_PRECIP)
    )
    nonpoint_source: LoadingSlot = field(
        default_factory=lambda: LoadingSlot(SLOT_NONPOINT_SOURCE)
    )

    def slot(self, name: str) -> LoadingSlot:
        return getattr(self, name)

    def slots(self) -> List[LoadingSlot]:
        return [self.slot(name) for name in SLOT_ORDER]


# ---------------------------------------------------------------------------
# Total N / Total P loading flags -- technical documentation section 5.4
# ---------------------------------------------------------------------------
@dataclass
class TotalNutrientFlags:
    """Whether nutrient inputs are given as Total N / Total P.

    Section 5.4 (Nutrient Loading Variables) lets initial conditions and each
    loading slot be entered as total rather than dissolved nutrient, with the
    dissolved part back-calculated from suspended detritus and plants
    (equations 185 and 186). The file records one flag per slot, written just
    after the state variable's block closes::

        "TN_IC": TRUE
        "TN_Inflow": TRUE
        "TN_PS": FALSE
        "TN_NPS": TRUE

    ``frac_avail`` is the phosphorus ``FracAvail`` of equation 186; the file
    writes one for the inflow slot and one ``Alt_FracAvail[ALLoop]`` per
    alternative slot, in the same slot order.

    The conversion itself is chapter 5 work and is not implemented here; these
    flags only record what the file says.
    """

    initial_condition: Optional[bool] = None
    inflow: Optional[bool] = None
    point_source: Optional[bool] = None
    nonpoint_source: Optional[bool] = None
    frac_avail: Optional[float] = None
    alt_frac_avail: Tuple[float, ...] = ()

    @property
    def any_total(self) -> bool:
        return bool(
            self.initial_condition or self.inflow or self.point_source or self.nonpoint_source
        )


def parse_total_nutrient_flags(trailer: str) -> Optional[TotalNutrientFlags]:
    """Read the ``TN_*`` / ``TP_*`` flags that follow a nutrient's block."""
    prefix = None
    if '"TN_IC"' in trailer or '"TN_Inflow"' in trailer:
        prefix = "TN"
    elif '"TP_IC"' in trailer or '"TP_Inflow"' in trailer:
        prefix = "TP"
    if prefix is None:
        return None
    alt = tuple(
        float(raw)
        for raw in re.findall(r'"Alt_FracAvail\[ALLoop\]":\s*([-\d.E+]+)', trailer)
    )
    return TotalNutrientFlags(
        initial_condition=_find_bool(trailer, rf'"{prefix}_IC":\s*(TRUE|FALSE)'),
        inflow=_find_bool(trailer, rf'"{prefix}_Inflow":\s*(TRUE|FALSE)'),
        point_source=_find_bool(trailer, rf'"{prefix}_PS":\s*(TRUE|FALSE)'),
        nonpoint_source=_find_bool(trailer, rf'"{prefix}_NPS":\s*(TRUE|FALSE)'),
        frac_avail=_find_float(trailer, r'"FracAvail":\s*([-\d.E+]+)'),
        alt_frac_avail=alt,
    )


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _split_slots(block: str) -> Dict[str, str]:
    """Split a ``LoadingsRecord`` block into its four slot sections."""
    positions: List[Tuple[int, str]] = []
    for slot, header in _SLOT_HEADERS:
        match = re.search(r"^\s*" + re.escape(header) + r"\s*$", block, re.MULTILINE)
        if match:
            positions.append((match.start(), slot))
    positions.sort()

    sections: Dict[str, str] = {}
    first = positions[0][0] if positions else len(block)
    sections[SLOT_INFLOW] = block[:first]
    for index, (start, slot) in enumerate(positions):
        end = positions[index + 1][0] if index + 1 < len(positions) else len(block)
        sections[slot] = block[start:end]
    return sections


def _series_from_section(section: str) -> Tuple[int, str]:
    """Return ``(declared_count, raw_series_text)`` for a slot section.

    The series runs from the ``n=N;`` marker to the next quoted key line; it is
    written on one line in every bundled scenario, but the file format does not
    guarantee that, so following unquoted lines are consumed too.
    """
    match = _SERIES_RE.search(section)
    if not match:
        return 0, ""
    declared = int(match.group(1))
    if declared == 0:
        return 0, ""
    tail = match.group(2)
    kept: List[str] = []
    for line in tail.splitlines():
        if _KEY_LINE_RE.match(line) or re.match(r"^\s*[A-Za-z].*Loadings:\s*$", line):
            break
        kept.append(line)
    return declared, "\n".join(kept)


def parse_loading_record(
    loadings_block: str,
    name: Optional[str] = None,
    units: Optional[str] = None,
) -> LoadingRecord:
    """Parse one ``LoadingsRecord`` sub-block into a :class:`LoadingRecord`."""
    sections = _split_slots(loadings_block)
    record = LoadingRecord(
        name=name,
        units=units,
        no_user_load=_find_bool(loadings_block, r'"NoUserLoad":\s*(TRUE|FALSE)'),
        hourly=_find_bool(loadings_block, r'"Hourly":\s*(TRUE|FALSE)'),
    )

    base = sections.get(SLOT_INFLOW, "")
    declared, raw = _series_from_section(base)
    record.inflow = LoadingSlot(
        slot=SLOT_INFLOW,
        use_constant=_find_bool(base, r'"UseConstant":\s*(TRUE|FALSE)'),
        const_load=_find_float(base, r'"ConstLoad":\s*([-\d.E+]+)'),
        mult_ldg=_find_float(base, r'"MultLdg":\s*([-\d.E+]+)'),
        declared_count=declared,
        raw_series=raw,
    )

    for slot, _header in _SLOT_HEADERS:
        section = sections.get(slot)
        if section is None:
            continue
        declared, raw = _series_from_section(section)
        setattr(
            record,
            slot,
            LoadingSlot(
                slot=slot,
                use_constant=_find_bool(section, r'"Alt_UseConstant":\s*(TRUE|FALSE)'),
                const_load=_find_float(section, r'"Alt_ConstLoad":\s*([-\d.E+]+)'),
                mult_ldg=_find_float(section, r'"Alt_MultLdg":\s*([-\d.E+]+)'),
                declared_count=declared,
                raw_series=raw,
            ),
        )
    return record


# ---------------------------------------------------------------------------
# Water volume: the same four slots, different quantities (section 3.1)
# ---------------------------------------------------------------------------
def water_volume_known_values(record: LoadingRecord) -> LoadingSlot:
    """KnownVals of Table 3: the known water-volume series (cu.m)."""
    return record.inflow


def water_volume_inflow(record: LoadingRecord) -> LoadingSlot:
    """InflowLoad of Table 3 (cu.m/d)."""
    return record.point_source


def water_volume_discharge(record: LoadingRecord) -> LoadingSlot:
    """DischargeLoad of Table 3 (cu.m/d)."""
    return record.direct_precip


# ---------------------------------------------------------------------------
# Water-column detritus input record (TDissRefrDetr.InputRecord)
# ---------------------------------------------------------------------------
DETR_CBOD, DETR_ORG_CARB, DETR_ORG_MATT = 0, 1, 2  # global.pas DetrDataType
DETR_OM_2_OC = 1.90  # global.pas Detr_OM_2_OC


@dataclass
class DetritalInput:
    """The one input record all four water-column detritus compartments
    load from: a total organic loading and, per slot, the percent of it that
    is particulate and the percent that is refractory. AQUATOX's source
    (TDetritus.MultFrac/CalculateLoad) splits it; each compartment's own
    ``LoadingsRecord`` is not used. CLAUDE.md 5.48."""

    data_type: int
    load: LoadingRecord
    percent_part: LoadingRecord
    percent_refr: LoadingRecord


def parse_detrital_input(block: str) -> Optional[DetritalInput]:
    """Parse the ``"TDissRefrDetr (has Susp&Diss loadings)"`` block."""
    def sub_block(marker: str) -> Optional[str]:
        start = block.find(f'"{marker}": {{')
        if start < 0:
            return None
        depth = 0
        for i in range(start, len(block)):
            if block[i] == "{":
                depth += 1
            elif block[i] == "}":
                depth -= 1
                if depth == 0:
                    return block[start:i + 1]
        return None

    data_type = re.search(r'"DataType":\s*(\d+)', block)
    load = sub_block("Susp&Diss LoadingsRecord")
    part = sub_block("Percent_Part LoadingsRecord")
    refr = sub_block("Percent_Refr LoadingsRecord")
    if data_type is None or load is None or part is None or refr is None:
        return None
    return DetritalInput(
        data_type=int(data_type.group(1)),
        load=parse_loading_record(load),
        percent_part=parse_loading_record(part),
        percent_refr=parse_loading_record(refr),
    )
