# aquatox/curation.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: animal.inc, Diagenesis_Calcs.pas, plant.inc, State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Phase J, J3: curation checks, run before any calibration.

``curate(study, observations)`` returns a ``CurationReport``; a calibration
calls ``report.assert_ready(overrides)``, which refuses to go on while a
check fires that no override (a reason, recorded) covers. Every check uses
only the study file, the observation table and the port, and says why it
fires. The checks:

``plausible_range``
    A plant, animal or remineralization parameter outside the range of the
    six bundled EPA studies and the AQUATOX 3.2 library (min and max over
    all of them, widened 3x: [min/3, 3 max] for positive bounds). The
    ranges are ``aquatox/data/plausible_ranges.csv``, built by
    ``build_ranges`` (``python -m aquatox.curation --build-ranges``).
    Besides: an alga's KPO4, KN or KCarbon of 0, which switches that
    limitation off. The range cannot catch it -- the library itself holds
    KPO4 = 0 for Cryptomonas, Cryptomonas Cloern, Cryptomonad DR and
    Cylindrospermopsis (and two low-nutrient records).
``inflow_organic_exceeds_total``
    With Total-N/Total-P inflow loadings (TN_Inflow, TP_Inflow), the
    organic N or P arriving as detritus and phytoplankton exceeds the total
    on more than 10 % of the inflow days. The port then loads no inorganic
    nutrient at all on those days (``nutrient_cycling.nutrient_loading``
    floors the difference at 0), so the file's total is not what enters.
``inflow_trend_vs_lake``
    The trend of the flow-weighted annual mean inflow concentration of TN
    or TP against the trend of the lake's measured annual means (Theil-Sen
    slopes over the observed years): opposite signs fire.
``dominant_alga``
    Competitive exclusion (packet J4b): every other alga below 1e-5 x the
    leading alga's biomass on more than 80 % of the days with
    phytoplankton; the leader's median share is information.
``never_nutrient_limited``
    An alga whose phosphorus (nitrogen) limitation stays at least 0.99 on
    days the dissolved nutrient is at or below its detection limit -- in
    practice a half-saturation constant of 0 (5.66). Nitrogen-fixing
    cyanobacteria are not checked for nitrogen.
``water_balance``
    The level change implied by the supplied inflow, discharge and
    evaporation (dynamic volume only; the other methods derive the
    discharge) leaves +-1 m of the start.
``mass_balance_closure``
    Windows' own ``N MB Test`` / ``P MB Test`` (Tot + cumulative loss -
    cumulative load - net layer transfer, State.inc :4626: constant when
    the balance closes) changes within a calendar year by more than 2 % of
    that year's load, between its first and last mixed rows (stratified
    days and a margin are left out: the total counts one layer). For N in
    a steady-state diagenesis study the port's layer-1 denitrification
    (``port_run``) is added to the losses: Windows does not book it
    (Diagenesis_Calcs.pas:465), but it is real (packet J4b).
``fishing``
    Fishing present but negligible (the removal it implies at the initial
    biomass below 10 % of the fish biomass a year), or absent for a species
    catch statistics name (``catch_statistics``).

``slot_type`` (not in the recipe's table; added in J3)
    An alga whose Windows slot (the PName's guild, "Cyanobacteria3: [...]")
    is not its record's taxonomic type. The slot, not the record, decides
    behaviour: a cyanobacteria slot fixes nitrogen (TPlant.IsFixingN,
    5.91) and is reported in Windows' "Pct Cyanobacteria Phyto." --
    lake A's Cryptomonas sits in Cyanobacteria3.

Packet S1 adds three, aimed at the phosphorus AQUATOX creates by resetting
negative phosphate to 0 at each step (CLAUDE.md 5.99):

``refractory_deposit_feeding``
    Static. Diagenesis is on and an animal prefers "Refrac. sed. detritus"
    (diet percent > 0). Under diagenesis that food is credited P at
    P2Org_Refr while the animal holds its own P2Org; AQUATOX takes the
    difference from the water's phosphate (animal.inc, "diagenesis model
    special code"), the main driver of the created P in lake A and
    lake B. In Corrected mode (packet H13.2) the animal assimilates only
    what the food's N and P cover and egests the rest, so nothing is drawn:
    the preference is reported as ``informational`` and does not block a
    calibration.
``created_phosphorus``
    Dynamic (one port run with ``p_audit``). The step-start phosphate clamp
    adds more than ``created_p_max_pct`` % of the external P load over the
    window; the top debit processes it is charged to are listed.
``load_response``
    Dynamic (a second run, every P load x ``load_response_factor``). The
    June-August mean chlorophyll over the evaluation years moves the wrong
    way (>= 0) or by less than ``load_response_min``. The evaluation years
    default to the second half of the window: a created-P study can still
    respond in its first year (lake A's June file -12.5 % in 2012,
    ~0 % over 2013-2022).

The two dynamic checks cost two model runs, so ``curate`` runs them only
with ``dynamic=True`` (CLI ``--dynamic``); otherwise they are "not
evaluated".

The dynamics checks (dominant alga, limitation, mass balance) read the
run stored in the study file (Windows'); ``results=`` supplies another (a
Windows export or a port run as a ``SeriesSet``). Without one they are
"not evaluated", with the reason. Thresholds are ``CurationConfig`` fields,
each a stated choice of the check, not a model parameter.
"""
from __future__ import annotations

import copy
import csv
import math
import sqlite3
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import modes as _modes

RANGES_CSV = Path(__file__).resolve().parent / "data" / "plausible_ranges.csv"

#: The six EPA studies bundled with the repository (tracked files).
BUNDLED_STUDIES = (
    "LakePyhajarviFinland.txt", "Lake George NY.txt", "Lake Jesup FL.txt",
    "Lake Ontario PCBs.txt", "Onondaga Lake NY Sed Diagenesis.txt",
    "Skensved Denmark TCE.txt",
)

#: Port field -> column of the AQUATOX 3.2 library (DATABASE/AQUATOX.sdb),
#: checked against species in both (Cyclotella nana, Daphnia, ...).
PLANT_LIBRARY = {
    "light_sat": "Saturating Light", "kp": "P Half-Saturation", "kn": "N Half-Saturation",
    "kco2": "C Half-Saturation", "q10": "Temp Resp Slope", "t_opt": "Opt Temp",
    "t_max": "Max Temp", "p_max": "Max Photosynth Rate", "kresp": "Resp Coeff",
    "kmort": "Mort Coeff", "emort": "Exp Mort Coeff", "ksed": "Sedimentation Rate",
    "esed": "Exp Sed. Coeff.", "ecoeff_phyto": "Light Extinction", "resp20": "Resp20",
    "plant_to_chla": "Plant to Chla", "p2org": "P: Photosynthate", "n2org": "N: Photosynthate",
    "red_still_water": "Reduction in Still Water", "min_light_sat": "MinLightSat",
    "max_light_sat": "MaxLightSat", "f_crit": "FCrit", "wet2dry": "Wet2Dry",
}
ANIMAL_LIBRARY = {
    "f_half_sat": "Feed Half Sat", "c_max": "Max Consumpt", "b_min": "Min Prey",
    "q10": "Temp Resp Slope", "t_opt": "Opt Temp", "t_max": "Max Temp",
    "endog_resp": "Endog Resp", "k_resp": "SDA KResp", "k_excr": "Excr_Resp",
    "pct_gamete": "Gamete_Biomass", "g_mort": "Gamete Mort", "k_mort": "Mort Coeff",
    "k_cap": "Carr Capacity", "mean_weight": "Mean Weight", "life_span": "Lifespan",
    "ave_drift": "AveDrift", "ca": "CA", "cb": "CB", "ra": "RA", "rb": "RB", "rq": "RQ",
    "rto": "RTO", "rtm": "RTM", "rtl": "RTL", "rk1": "RK1", "rk4": "RK4", "act": "ACT",
    "bact": "BACT", "frac_in_water_col": "FracInWaterCol", "vel_max": "VelMax",
    "p2org": "P2Org", "n2org": "N2Org", "wet2dry": "Wet2Dry", "sorting": "Sorting",
}
#: Environment attribute (remineralization record) -> library Remin column.
REMIN_LIBRARY = {
    "decay_max_lab": "Max Degr Rate Lab", "colonize_max": "Max Degr Rate Refr",
    "remin_t_opt": "Opt Temp", "remin_t_max": "Max Temp",
    "remin_ph_min": "Min pH for Degr", "remin_ph_max": "Max pH for Degr",
    "p2org_lab": "P2Org Labile", "n2org_lab": "N2Org Labile",
    "p2org_refr": "P2Org Refr", "n2org_refr": "N2Org Refr",
    "n2org_diss_lab": "N2Org_DissLab", "p2org_diss_lab": "P2OrgDissLab",
    "n2org_diss_refr": "N2OrgDissRefr", "p2org_diss_refr": "P2OrgDissRefr",
    "o2_biomass": "O2:biomass, resp", "o2n": "O2:N, Nitrification",
    "k_sed": "Detrital Sed. Rate", "k_nitri": "KNitri", "k_denitri": "KDenitri_Wat",
}

#: Half-saturation constants whose 0 switches the limitation off for an
#: alga (``photosynthesis.nutrient_limit``, CLAUDE.md 5.66). Benthic
#: macrophytes are not checked: they take nutrients from the sediment.
ZERO_DISABLES = {"kp": "P", "kn": "N", "kco2": "CO2"}

CHECKS = (
    "plausible_range", "inflow_organic_exceeds_total", "inflow_trend_vs_lake",
    "dominant_alga", "never_nutrient_limited", "water_balance",
    "mass_balance_closure", "fishing", "slot_type",
    "refractory_deposit_feeding", "created_phosphorus", "load_response",
)
#: The checks that run the model (``curate(dynamic=True)``).
DYNAMIC_CHECKS = ("created_phosphorus", "load_response")
FIRES, PASSES, NOT_EVALUATED = "fires", "passes", "not evaluated"
#: Findings worth knowing that do not fire (and so do not block a calibration).
INFORMATIONAL = "informational"


class CurationRefused(RuntimeError):
    """A calibration was asked to start while a check fires."""


@dataclass
class CurationConfig:
    range_widening: float = 3.0
    inflow_organic_max_frac: float = 0.10
    trend_min_years: int = 3
    #: competitive exclusion: every other alga below this x the leader
    exclusion_ratio: float = 1e-5
    dominance_time: float = 0.80
    #: detection limits of dissolved P (PO4-P) and N (NH4-N + NO3-N), mg/L
    detection_limit: Dict[str, float] = field(default_factory=lambda: {"P": 0.001, "N": 0.005})
    never_limited: float = 0.99
    level_range_m: float = 1.0
    #: a year's unaccounted N or P, as a fraction of that year's load
    mass_balance_tolerance: float = 0.02
    #: days around a stratified spell also left out of the mass balance:
    #: Windows' rows average the interval and its onset/overturn day can be
    #: a day or two off the port's
    strat_margin_days: int = 3
    fishing_negligible_per_year: float = 0.10
    #: created P (step-start phosphate clamp) above this % of the external P load
    created_p_max_pct: float = 5.0
    #: the P load multiplier of the load-response run
    load_response_factor: float = 0.8
    #: |relative change of summer chlorophyll| below this is insensitive
    load_response_min: float = 0.02


@dataclass
class Finding:
    check: str
    subject: str
    why: str
    evidence: Dict[str, object] = field(default_factory=dict)


@dataclass
class CheckOutcome:
    check: str
    status: str                 # fires | passes | not evaluated | informational
    reason: str = ""
    findings: List[Finding] = field(default_factory=list)


@dataclass
class CurationReport:
    study: str
    outcomes: Dict[str, CheckOutcome] = field(default_factory=dict)
    segments: Dict[str, Dict[str, CheckOutcome]] = field(default_factory=dict)
    #: The model mode of the dynamic checks' runs (aquatox.modes, packet H13).
    model_mode: str = "aquatox"

    def all_outcomes(self) -> List[Tuple[Optional[str], CheckOutcome]]:
        out = [(None, o) for o in self.outcomes.values()]
        for seg, outs in self.segments.items():
            out += [(seg, o) for o in outs.values()]
        return out

    def fired(self) -> List[str]:
        """The checks that fire (in the study or any segment)."""
        return [c for c in CHECKS if any(o.check == c and o.status == FIRES
                                         for _, o in self.all_outcomes())]

    def findings(self, check: Optional[str] = None) -> List[Finding]:
        return [f for _, o in self.all_outcomes() for f in o.findings
                if check is None or f.check == check]

    def assert_ready(self, overrides: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        """Refuse (``CurationRefused``) while a check fires that ``overrides``
        (check -> reason) does not cover; returns the overrides used, for the
        calibration's provenance."""
        overrides = dict(overrides or {})
        empty = [c for c, why in overrides.items() if not str(why).strip()]
        if empty:
            raise CurationRefused(f"an override needs a reason: {empty}")
        blocking = [c for c in self.fired() if c not in overrides]
        if blocking:
            lines = [f"{f.check}: {f.subject}: {f.why}"
                     for c in blocking for f in self.findings(c)][:20]
            raise CurationRefused(
                f"{Path(self.study).name}: curation checks fire: {', '.join(blocking)} "
                "(override with a reason to calibrate anyway)\n  " + "\n  ".join(lines))
        return {c: overrides[c] for c in self.fired() if c in overrides}

    def to_markdown(self) -> str:
        lines = [f"# Curation report: {Path(self.study).name}", "",
                 f"Model mode of the dynamic checks: {self.model_mode}", "",
                 "| check | outcome | reason / findings |", "|---|---|---|"]
        for seg, o in self.all_outcomes():
            where = f"{o.check} [{seg}]" if seg else o.check
            detail = o.reason or "; ".join(f"{f.subject}: {f.why}" for f in o.findings[:5])
            if len(o.findings) > 5:
                detail += f"; ... ({len(o.findings)} findings)"
            lines.append(f"| {where} | {o.status} | {detail} |")
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Plausible ranges
# ---------------------------------------------------------------------------

def _num(v) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _study_values(path) -> List[Tuple[str, str, float]]:
    """(family, field, value) of every mapped parameter in one study."""
    from .core import Simulation
    from .state import Animal, Plant

    env, svs = Simulation.parse_scenario(str(path))
    out = []
    for sv in svs:
        if isinstance(sv, Plant) and sv.params is not None:
            out += [("plant", f, v) for f in PLANT_LIBRARY
                    if (v := _num(getattr(sv.params, f, None))) is not None]
        elif isinstance(sv, Animal) and sv.params is not None:
            out += [("animal", f, v) for f in ANIMAL_LIBRARY
                    if (v := _num(getattr(sv.params, f, None))) is not None]
    out += [("remin", f, v) for f in REMIN_LIBRARY if (v := _num(getattr(env, f, None))) is not None]
    return out


def _library_values(library: str | Path) -> List[Tuple[str, str, float]]:
    con = sqlite3.connect(f"file:{library}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    out = []
    for table, fam, mapping in (("Plant", "plant", PLANT_LIBRARY), ("Animal", "animal", ANIMAL_LIBRARY),
                                ("Remin", "remin", REMIN_LIBRARY)):
        for row in con.execute(f"select * from {table}"):
            for f, col in mapping.items():
                v = _num(row[col]) if col in row.keys() else None
                if v is not None:
                    out.append((fam, f, v))
    con.close()
    return out


def build_ranges(library: str | Path, studies: Sequence[str | Path], out: str | Path = RANGES_CSV) -> Path:
    """Write the min/max of every mapped parameter over ``studies`` and the
    library to ``out`` (family, field, min, max, n)."""
    values: Dict[Tuple[str, str], List[float]] = {}
    sources = [("library", _library_values(library))] + [(Path(s).name, _study_values(s)) for s in studies]
    for _, rows in sources:
        for fam, f, v in rows:
            values.setdefault((fam, f), []).append(v)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        fh.write("# min/max over the AQUATOX 3.2 library (DATABASE/AQUATOX.sdb) and the "
                 "bundled EPA studies: " + ", ".join(Path(s).name for s in studies) + "\n")
        w = csv.writer(fh)
        w.writerow(["family", "field", "min", "max", "n"])
        for (fam, f), vs in sorted(values.items()):
            w.writerow([fam, f, repr(min(vs)), repr(max(vs)), len(vs)])
    return out


def load_ranges(path: str | Path = RANGES_CSV) -> Dict[Tuple[str, str], Tuple[float, float, int]]:
    out = {}
    with open(path, encoding="utf-8") as fh:
        rows = csv.DictReader(line for line in fh if not line.startswith("#"))
        for r in rows:
            out[(r["family"], r["field"])] = (float(r["min"]), float(r["max"]), int(r["n"]))
    return out


def widened(lo: float, hi: float, factor: float) -> Tuple[float, float]:
    low = lo / factor if lo > 0 else lo * factor
    high = hi * factor if hi > 0 else hi / factor
    return low, high


def check_plausible_range(sim, cfg: CurationConfig, ranges=None) -> CheckOutcome:
    from .state import Animal, Plant

    ranges = ranges if ranges is not None else load_ranges()
    out = CheckOutcome("plausible_range", PASSES)
    items = []
    for sv in sim.state_vars:
        if isinstance(sv, Plant) and sv.params is not None:
            items += [("plant", sv.params.name, f, getattr(sv.params, f, None)) for f in PLANT_LIBRARY]
        elif isinstance(sv, Animal) and sv.params is not None:
            items += [("animal", sv.params.name, f, getattr(sv.params, f, None)) for f in ANIMAL_LIBRARY]
    items += [("remin", "site", f, getattr(sim.env, f, None)) for f in REMIN_LIBRARY]
    zero_off = {sv.params.name for sv in sim.state_vars
                if isinstance(sv, Plant) and sv.params is not None
                and sv.params.plant_type in ("Phytoplankton", "Periphyton")}
    for fam, name, f, v in items:
        v = _num(v)
        if v is not None and v == 0.0 and fam == "plant" and f in ZERO_DISABLES and name in zero_off:
            nut = ZERO_DISABLES[f]
            out.findings.append(Finding(
                "plausible_range", f"plant:{name}:{f}",
                f"{f} = 0: never limited by {nut}; can deplete it to zero and exclude other algae "
                f"(conc/(conc + 0) = 1 at any concentration, plant.inc PO4Limit/NLimit, 5.66); the "
                "library's range cannot catch it, since the library itself carries KPO4 = 0 for "
                "some phytoplankton (Cryptomonas, Cylindrospermopsis, ...)",
                {"value": v}))
            continue
        if v is None or (fam, f) not in ranges:
            continue
        lo, hi, n = ranges[(fam, f)]
        low, high = widened(lo, hi, cfg.range_widening)
        if v < low or v > high:
            key = f"{fam}:{name}:{f}" if fam != "remin" else f"site:{f}"
            out.findings.append(Finding(
                "plausible_range", key,
                f"{v:g} is outside [{low:g}, {high:g}], the range of {n} EPA-study and library "
                f"values ({lo:g}..{hi:g}) widened x{cfg.range_widening:g}",
                {"value": v, "min": lo, "max": hi, "n": n}))
    if out.findings:
        out.status = FIRES
    return out


# ---------------------------------------------------------------------------
# Inflow loadings
# ---------------------------------------------------------------------------

def _days(env) -> List[datetime]:
    setup = env.setup
    t, end = setup.first_day, setup.last_day
    out = []
    while t <= end:
        out.append(t)
        t += timedelta(days=1)
    return out


def _total_inflow_flag(sim, nutrient: str) -> bool:
    from . import classify as _classify
    from .nutrient_cycling import _find

    kind = _classify.KIND_PHOSPHORUS if nutrient == "P" else _classify.KIND_NITRATE
    sv = _find(sim.state_vars, kind)
    flags = getattr(sv, "nutrient_flags", None)
    return bool(flags and flags.inflow)


def inflow_concentrations(sim, nutrient: str, day: datetime) -> Optional[Tuple[float, float, float]]:
    """(total, organic, inflow) of nutrient in the inflow on ``day``: total
    and organic in mg/L of inflow water, inflow in m3/d. None without inflow."""
    from . import classify as _classify
    from .nutrient_cycling import _find, _organic_inflow

    env = sim.env
    inflow = env.seg_inflow(day)
    volume = env.seg_volume()
    if inflow <= 0 or volume <= 0:
        return None
    organic = _organic_inflow(nutrient, day, env, sim.state_vars) * volume / inflow
    if nutrient == "P":
        sv = _find(sim.state_vars, _classify.KIND_PHOSPHORUS)
        conc = env._loading_slot_value(sv.loadings.inflow, day) if sv is not None else 0.0
        total = conc if _total_inflow_flag(sim, "P") else conc + organic
    else:
        no3 = _find(sim.state_vars, _classify.KIND_NITRATE)
        nh4 = _find(sim.state_vars, _classify.KIND_AMMONIA)
        conc = env._loading_slot_value(no3.loadings.inflow, day) if no3 is not None else 0.0
        if _total_inflow_flag(sim, "N"):
            total = conc
        else:
            total = conc + organic + (env._loading_slot_value(nh4.loadings.inflow, day)
                                      if nh4 is not None and not nh4.loadings.no_user_load else 0.0)
    return total, organic, inflow


def check_inflow_organic(sim, cfg: CurationConfig) -> CheckOutcome:
    out = CheckOutcome("inflow_organic_exceeds_total", PASSES)
    flagged = [n for n in ("N", "P") if _total_inflow_flag(sim, n)]
    if not flagged:
        out.status, out.reason = NOT_EVALUATED, "no Total-N or Total-P inflow loading (TN_Inflow/TP_Inflow)"
        return out
    days = _days(sim.env)
    for nutrient in flagged:
        n_days = over = 0
        worst = (0.0, None)
        for d in days:
            c = inflow_concentrations(sim, nutrient, d)
            if c is None:
                continue
            total, organic, _ = c
            n_days += 1
            if organic > total:
                over += 1
                if organic - total > worst[0]:
                    worst = (organic - total, d)
        frac = over / n_days if n_days else 0.0
        if frac > cfg.inflow_organic_max_frac:
            out.findings.append(Finding(
                "inflow_organic_exceeds_total", f"T{nutrient} inflow",
                f"organic {nutrient} in the inflow (detritus + phytoplankton) exceeds the total on "
                f"{over} of {n_days} inflow days ({frac:.0%}); on those days no inorganic "
                f"{nutrient} is loaded at all",
                {"days_over": over, "inflow_days": n_days, "fraction": frac,
                 "worst_excess_mg_l": worst[0], "worst_day": worst[1]}))
    if out.findings:
        out.status = FIRES
    return out


def theil_sen(points: Sequence[Tuple[float, float]]) -> float:
    """The median of the pairwise slopes."""
    slopes = [(y2 - y1) / (x2 - x1) for i, (x1, y1) in enumerate(points)
              for (x2, y2) in points[i + 1:] if x2 != x1]
    return statistics.median(slopes) if slopes else 0.0


def check_inflow_trend(sim, observations, cfg: CurationConfig) -> CheckOutcome:
    out = CheckOutcome("inflow_trend_vs_lake", PASSES)
    if not observations:
        out.status, out.reason = NOT_EVALUATED, "no observations given"
        return out
    evaluated = False
    for nutrient, target in (("N", "TN"), ("P", "TP")):
        lake: Dict[int, List[float]] = {}
        for o in observations:
            if o.target == target and o.usable and o.layer in ("epi", "surface"):
                lake.setdefault(o.date.year, []).append(o.value)
        years = sorted(lake)
        if len(years) < cfg.trend_min_years:
            continue
        inflow: Dict[int, List[float]] = {}
        for d in _days(sim.env):
            if d.year not in lake:
                continue
            c = inflow_concentrations(sim, nutrient, d)
            if c is not None:
                inflow.setdefault(d.year, []).append((c[0] * c[2], c[2]))
        common = [y for y in years if y in inflow]
        if len(common) < cfg.trend_min_years:
            continue
        evaluated = True
        lake_pts = [(y, statistics.fmean(lake[y])) for y in common]
        in_pts = [(y, sum(a for a, _ in inflow[y]) / sum(q for _, q in inflow[y])) for y in common]
        s_lake, s_in = theil_sen(lake_pts), theil_sen(in_pts)
        if s_lake * s_in < 0:
            out.findings.append(Finding(
                "inflow_trend_vs_lake", f"{target} trend",
                f"inflow {target} (flow-weighted annual mean) trends {s_in:+.3g} mg/L/yr while the "
                f"lake's measured {target} trends {s_lake:+.3g} mg/L/yr over {common[0]}-{common[-1]} "
                f"(Theil-Sen, {len(common)} years): {in_pts[0][1]:.3g} -> {in_pts[-1][1]:.3g} "
                f"against {lake_pts[0][1]:.3g} -> {lake_pts[-1][1]:.3g}",
                {"inflow_slope": s_in, "lake_slope": s_lake, "years": common,
                 "inflow_annual": in_pts, "lake_annual": lake_pts}))
    if out.findings:
        out.status = FIRES
    elif not evaluated:
        out.status = NOT_EVALUATED
        out.reason = (f"fewer than {cfg.trend_min_years} years with both measured surface TN/TP "
                      "and inflow")
    return out


# ---------------------------------------------------------------------------
# Dynamics: the stored run
# ---------------------------------------------------------------------------

def _phyto_columns(sim, results) -> Dict[str, str]:
    from .state import Plant

    out = {}
    for sv in sim.state_vars:
        if isinstance(sv, Plant) and sv.params is not None and sv.params.plant_type == "Phytoplankton":
            for col in (sv.params.name, sv.name):
                if col in results.series:
                    out[sv.params.name] = col
                    break
    return out


def check_dominant_alga(sim, results, cfg: CurationConfig) -> CheckOutcome:
    """Competitive exclusion (packet J4b): every other alga below
    ``exclusion_ratio`` x the leading alga's biomass on more than
    ``dominance_time`` of the days with phytoplankton. The leading alga's
    median share is reported as information."""
    out = CheckOutcome("dominant_alga", PASSES)
    cols = _phyto_columns(sim, results)
    if len(cols) < 2:
        out.status, out.reason = NOT_EVALUATED, "fewer than two phytoplankton series in the run"
        return out
    days = sorted(set.intersection(*(set(results.series[c]) for c in cols.values())))
    counts: Dict[str, int] = {}
    shares: Dict[str, List[float]] = {}
    n = 0
    for d in days:
        vals = {name: max(results.series[c][d], 0.0) for name, c in cols.items()}
        total = sum(vals.values())
        if total <= 0:
            continue
        n += 1
        name, lead = max(vals.items(), key=lambda kv: kv[1])
        shares.setdefault(name, []).append(lead / total)
        if all(v < cfg.exclusion_ratio * lead for k, v in vals.items() if k != name):
            counts[name] = counts.get(name, 0) + 1
    for name, k in counts.items():
        if n and k / n > cfg.dominance_time:
            med = statistics.median(shares.get(name, [0.0]))
            out.findings.append(Finding(
                "dominant_alga", name,
                f"every other alga below {cfg.exclusion_ratio:g} x its biomass on {k} of {n} days "
                f"({k / n:.0%}): competitive exclusion, one parameter set carries the whole "
                f"chlorophyll (median share {med:.1%})",
                {"days": k, "of": n, "median_share": med}))
    if out.findings:
        out.status = FIRES
    return out


def _column(results, *names):
    for n in names:
        if n in results.series:
            return results.series[n]
    return None


def check_never_limited(sim, results, cfg: CurationConfig) -> CheckOutcome:
    from .state import Plant

    out = CheckOutcome("never_nutrient_limited", PASSES)
    tsp = _column(results, "Tot. Sol. P", "Total Soluble P")
    nh4 = _column(results, "NH3 & NH4+", "Total Ammonia as N")
    no3 = _column(results, "NO3", "Nitrate as N")
    if tsp is None and (nh4 is None or no3 is None):
        out.status, out.reason = NOT_EVALUATED, "no dissolved nutrient series in the run"
        return out
    dissolved = {"P": tsp}
    if nh4 is not None and no3 is not None:
        dissolved["N"] = {d: nh4[d] + no3[d] for d in set(nh4) & set(no3)}
    cols = _phyto_columns(sim, results)
    for sv in sim.state_vars:
        if not (isinstance(sv, Plant) and sv.params is not None and sv.params.name in cols):
            continue
        biomass = results.series[cols[sv.params.name]]
        for nutrient, series in dissolved.items():
            if series is None:
                continue
            if nutrient == "N" and "bluegreen" in (sv.params.taxonomic_type or "").lower().replace("-", ""):
                continue                    # may fix nitrogen (5.91)
            k = sv.params.kp if nutrient == "P" else sv.params.kn
            if k is None:
                continue
            dl = cfg.detection_limit[nutrient]
            low = [d for d, c in series.items() if c <= dl and biomass.get(d, 0.0) > 0.0]
            if not low:
                continue
            # the limitation at the detection limit (5.66: K = 0 never limits)
            lim = 1.0 if dl + k == 0 else dl / (dl + k)
            if k == 0:
                lim = 1.0
            if lim >= cfg.never_limited:
                out.findings.append(Finding(
                    "never_nutrient_limited", f"{sv.params.name} ({nutrient})",
                    f"K{'PO4' if nutrient == 'P' else 'N'} = {k:g}: limitation {lim:.3f} at the "
                    f"detection limit {dl:g} mg/L, while dissolved {nutrient} is at or below it on "
                    f"{len(low)} days with this alga present",
                    {"half_saturation": k, "limitation_at_dl": lim, "days_at_dl": len(low)}))
    if out.findings:
        out.status = FIRES
    return out


def stratified_days(sim) -> set:
    """The days the study stratifies, from its own temperatures and the
    onset/overturn rule of the run (``Environment.update_stratification``),
    without running the biology."""
    env = copy.deepcopy(sim.env)
    env.is_stratified = False
    out = set()
    for d in _days(env):
        env.update_max_epi_thick(d)
        if env.temp_forcing_mode not in ("series", "series_interpolate", "mean_range", "constant"):
            continue
        epi, hypo, _ = env.get_temperature_pair(d)
        if (epi is None or hypo is None) and env.temp_epi_series:
            epi = env._get_series_value(env.temp_epi_series, d)
            hypo = env._get_series_value(env.temp_hypo_series, d) if env.temp_hypo_series else epi
        if epi is not None and hypo is not None and env.update_stratification(epi, hypo, d):
            out.add(d)
    return out


def _mixed_days(dates, strat, margin: int):
    near = {d + timedelta(days=k) for d in strat for k in range(-margin, margin + 1)}
    return [d for d in dates if d not in near]


def check_mass_balance(sim, results, cfg: CurationConfig, strat: Optional[set] = None,
                       port_run=None) -> CheckOutcome:
    """Per calendar year, between its first and last mixed row: the change
    of Windows' ``N/P MB Test`` (plus, for N, the port's layer-1
    denitrification, which Windows does not book in steady state --
    ``port_run`` carries ``diagenesis.DENITR_L1_COLUMN``) against that
    year's ``N/P Tot. Load``. Without a load column, the drift against the
    total mass."""
    from .diagenesis import DENITR_L1_COLUMN

    out = CheckOutcome("mass_balance_closure", PASSES)
    strat = stratified_days(sim) if strat is None else strat
    diag = sim.env.diagenesis
    l1 = port_run.series.get(DENITR_L1_COLUMN) if port_run is not None else None
    evaluated = False
    notes = []
    for nut in ("N", "P"):
        mb = results.series.get(f"{nut} MB Test")
        tot = results.series.get(f"{nut} Tot. Mass")
        load = results.series.get(f"{nut} Tot. Load")
        if not mb or not tot:
            continue
        mixed = _mixed_days(sorted(set(mb) & set(tot)), strat, cfg.strat_margin_days)
        if not mixed:
            continue
        evaluated = True
        extra = nut == "N" and diag is not None and diag.steady_state
        if extra and l1 is None:
            notes.append("N layer-1 sediment denitrification not added (steady-state diagenesis; "
                         "pass port_run)")
        if load:
            years: Dict[int, List[datetime]] = {}
            for d in mixed:
                if d in load:
                    years.setdefault(d.year, []).append(d)
            worst = None
            for y, ds in sorted(years.items()):
                a, b = ds[0], ds[-1]
                ld = load[b] - load[a]
                if ld <= 0 or a == b:
                    continue
                resid = mb[b] - mb[a]
                if extra and l1 is not None and a in l1 and b in l1:
                    resid += l1[b] - l1[a]
                frac = abs(resid) / ld
                if worst is None or frac > worst[0]:
                    worst = (frac, y, resid, ld, a, b)
            if worst and worst[0] > cfg.mass_balance_tolerance:
                frac, y, resid, ld, a, b = worst
                out.findings.append(Finding(
                    "mass_balance_closure", f"{nut} MB Test",
                    f"in {y} ({a:%d.%m}-{b:%d.%m}, mixed rows) the balance leaves {resid:+.0f} kg "
                    f"unaccounted, {frac:.1%} of the year's {nut} load ({ld:.0f} kg)"
                    + (" after adding the port's layer-1 denitrification" if extra and l1 else ""),
                    {"year": y, "residual_kg": resid, "load_kg": ld, "fraction": frac}))
            continue
        m0 = mb[mixed[0]]
        worst, when = 0.0, None
        for d in mixed:
            if tot[d]:
                drift = abs(mb[d] - m0) / abs(tot[d])
                if drift > worst:
                    worst, when = drift, d
        if worst > cfg.mass_balance_tolerance:
            out.findings.append(Finding(
                "mass_balance_closure", f"{nut} MB Test",
                f"drifts {worst:.1%} of the total {nut} mass (worst on {when:%Y-%m-%d}) on mixed days",
                {"max_drift": worst, "date": when}))
    if not evaluated:
        out.status, out.reason = NOT_EVALUATED, "no N/P MB Test columns on mixed days in the run"
    elif out.findings:
        out.status = FIRES
    if notes:
        out.reason = "; ".join(notes)
    return out


# ---------------------------------------------------------------------------
# Water balance, fishing
# ---------------------------------------------------------------------------

def check_water_balance(sim, cfg: CurationConfig) -> CheckOutcome:
    out = CheckOutcome("water_balance", PASSES)
    env = sim.env
    if env.volume_method != "dynamic":
        out.reason = f"volume method {env.volume_method}: the discharge is derived, not supplied"
        return out
    if not env.area:
        out.status, out.reason = NOT_EVALUATED, "no surface area"
        return out
    level, lo, hi = 0.0, (0.0, None), (0.0, None)
    for d in _days(env):
        inflow, discharge = env.water_flows(d, 1.0)
        level += (inflow - discharge - env.evaporation(d)) / env.area
        if level > hi[0]:
            hi = (level, d)
        if level < lo[0]:
            lo = (level, d)
    worst = hi if hi[0] >= -lo[0] else lo
    if abs(worst[0]) > cfg.level_range_m:
        out.findings.append(Finding(
            "water_balance", "supplied flows",
            f"the inflow, discharge and evaporation supplied imply a level change of "
            f"{worst[0]:+.2f} m by {worst[1]:%Y-%m-%d} (range {lo[0]:+.2f}..{hi[0]:+.2f} m), "
            f"beyond the natural +-{cfg.level_range_m:g} m",
            {"max_rise_m": hi[0], "max_fall_m": lo[0], "date": worst[1]}))
        out.status = FIRES
    return out


def check_fishing(sim, cfg: CurationConfig, catch_statistics: Optional[Mapping[str, float]] = None) -> CheckOutcome:
    from .state import Animal

    out = CheckOutcome("fishing", PASSES)
    env = sim.env
    fish = [sv for sv in sim.state_vars if isinstance(sv, Animal) and sv.params is not None
            and (sv.params.animal_type or "").strip().lower() == "fish"]
    if not fish:
        out.status, out.reason = NOT_EVALUATED, "no fish"
        return out
    biomass = {sv.params.name: sv.value * env.areal_output_factor(sv) for sv in fish}   # g/m2
    total = sum(biomass.values())
    fished = {sv.params.name: sv.params.fishing_frac or 0.0 for sv in fish}
    removal = sum(biomass[n] * (1.0 - (1.0 - f) ** 365) for n, f in fished.items() if f > 0)
    if any(f > 0 for f in fished.values()):
        share = removal / total if total else 0.0
        if share < cfg.fishing_negligible_per_year:
            names = ", ".join(f"{n} {f:g}/d" for n, f in fished.items() if f > 0)
            out.findings.append(Finding(
                "fishing", "fishing present but negligible",
                f"fishing ({names}) removes {removal * 10:.2g} kg/ha a year at the initial "
                f"biomass, {share:.1%} of the fish biomass ({total * 10:.3g} kg/ha)",
                {"removal_g_m2_yr": removal, "fish_g_m2": total, "share_per_year": share}))
    if catch_statistics:
        for name, catch in catch_statistics.items():
            if catch > 0 and fished.get(name, 0.0) == 0.0:
                out.findings.append(Finding(
                    "fishing", f"{name} not fished",
                    f"catch statistics give {catch:g} kg/ha/yr of {name}, the study fishes none"
                    + ("" if name in fished else " (no such fish in the study)"),
                    {"catch_kg_ha_yr": catch}))
    elif not any(f > 0 for f in fished.values()):
        out.status, out.reason = NOT_EVALUATED, "no fishing in the study and no catch statistics given"
        return out
    if out.findings:
        out.status = FIRES
    return out


#: Windows slot family (the PName's guild) -> the taxonomic type it stands for.
SLOT_TAXA = {"Diatoms": "diatoms", "Greens": "greens", "Cyanobacteria": "bluegreens",
             "OtherAlg": "other algae"}


def check_slot_type(sim, cfg: CurationConfig, results=None) -> CheckOutcome:
    import re as _re
    from .state import Plant

    out = CheckOutcome("slot_type", PASSES)
    for sv in sim.state_vars:
        if not (isinstance(sv, Plant) and sv.params is not None and sv.params.plant_type != "Macrophytes"):
            continue
        m = _re.match(r"([A-Za-z]+?)\d*\s*:", sv.name)
        slot = m.group(1) if m else None
        if slot not in SLOT_TAXA:
            continue
        taxon = (sv.params.taxonomic_type or "").strip().lower()
        if taxon and taxon != SLOT_TAXA[slot]:
            extra = ""
            evidence = {"slot": slot, "taxonomic_type": sv.params.taxonomic_type}
            if slot == "Cyanobacteria":
                extra = (" -- N fixation is enabled for it (TPlant.IsFixingN: whenever NO3+NH4 < KN/2, "
                         "or by the NFix_UseRatio rule) and it counts as cyanobacteria in Windows' "
                         "output")
                fix = results.series.get("N Fixation") if results is not None else None
                if fix is None:
                    extra += "; the run reports no N Fixation column"
                else:
                    total = sum(abs(v) for v in fix.values())
                    evidence["n_fixation_nonzero_rows"] = sum(1 for v in fix.values() if v != 0)
                    extra += (f"; N Fixation in the run is non-zero on "
                              f"{evidence['n_fixation_nonzero_rows']} of {len(fix)} rows"
                              if total > 0 else "; N Fixation in the run is 0 on every row")
            out.findings.append(Finding(
                "slot_type", sv.name,
                f"the {slot} slot holds a record of taxonomic type {sv.params.taxonomic_type!r}; the slot "
                f"decides the behaviour{extra}",
                evidence))
    if out.findings:
        out.status = FIRES
    return out


# ---------------------------------------------------------------------------
# Created phosphorus (packet S1)
# ---------------------------------------------------------------------------

#: The prey name of refractory sediment detritus in the food web.
REFRACTORY_SED_DETRITUS = "Refrac. sed. detritus"


def check_refractory_deposit_feeding(sim, cfg: CurationConfig, mode: Optional[str] = None) -> CheckOutcome:
    """``mode`` (default: the simulation's own) decides what a preference
    means: a draw on phosphate in Aquatox mode (fires), none in Corrected
    mode (informational)."""
    corrected = (_modes.check(mode) == _modes.CORRECTED if mode is not None
                 else _modes.is_corrected(sim.env))
    out = CheckOutcome("refractory_deposit_feeding", PASSES)
    if sim.env.diagenesis is None:
        out.reason = ("diagenesis off: food from the sediment bed carries the eaten detritus's own P, "
                      "nothing is drawn from phosphate")
        return out
    for x in sim.env.food_web.interactions:
        if str(x.prey).strip() == REFRACTORY_SED_DETRITUS and (x.diet_percent or 0.0) > 0:
            out.findings.append(Finding(
                "refractory_deposit_feeding", str(x.predator),
                f"prefers refractory sediment detritus ({x.diet_percent:g}) with diagenesis on: that "
                "food is credited P at P2Org_Refr, and AQUATOX takes the rest of the animal's P from "
                "the water's phosphate (animal.inc, diagenesis model special code), which creates P "
                "once phosphate is exhausted (CLAUDE.md 5.99)",
                {"preference": x.diet_percent}))
    if out.findings and corrected:
        out.status = INFORMATIONAL
        out.reason = (f"{', '.join(f.subject for f in out.findings)} prefer refractory sediment detritus "
                      "with diagenesis on; Corrected mode draws nothing for it: the animal assimilates only what the "
                      "food's N and P cover and egests the rest (packet H13.2, CLAUDE.md 5.102)")
    elif out.findings:
        out.status = FIRES
    else:
        out.reason = "no animal prefers refractory sediment detritus"
    return out


def scale_p_load(sim, factor: float) -> str:
    """Multiply every P load of ``sim`` by ``factor`` (each slot's ``scale``,
    not its MultLdg, so a control run keeps it; packet MW1):
    the four soluble-P slots, and the shared detrital input's unless the
    soluble-P input is given as total P (``use_total_p``: the detritus is
    then carved out of that total, and scaling it too would cut the organic
    part twice). Returns what was scaled."""
    from . import classify as _classify
    from .nutrient_cycling import _find

    def scale(record):
        for slot in record.slots():
            slot.scale *= factor

    tsp = _find(sim.state_vars, _classify.KIND_PHOSPHORUS)
    if tsp is None:
        raise ValueError("the study has no Total Soluble P state")
    scale(tsp.loadings)
    if tsp.use_total_p:
        return "soluble-P slots (given as total P; the detrital input left unchanged)"
    di = sim.env.detrital_input
    if di is None:
        return "soluble-P slots (no detrital input)"
    scale(di.load)
    return "soluble-P slots and the detrital input"


def run_with_p_audit(sim, window: Tuple[datetime, datetime]):
    """Run ``sim`` over ``window`` with ``p_audit`` on: (series, summary)."""
    from . import p_audit as _pa
    from .regression import run_model_on_simulation

    audit = _pa.start()
    try:
        series = run_model_on_simulation(sim, start=window[0], end=window[1])
    finally:
        _pa.stop()
    return series, audit.summary()


def check_created_phosphorus(sim, cfg: CurationConfig, window: Tuple[datetime, datetime],
                             audited=None) -> CheckOutcome:
    """The P the step-start phosphate clamp adds over ``window``, as a
    percent of the external P load. Runs ``sim`` (pass a fresh one) unless
    ``audited`` is ``run_with_p_audit``'s result."""
    out = CheckOutcome("created_phosphorus", PASSES)
    _, s = audited if audited is not None else run_with_p_audit(sim, window)
    clamp = s["categories_kg"].get("clamp", 0.0)
    load = sum(v for k, v in s["external_kg"].items() if k.startswith("load"))
    when = f"{window[0]:%Y-%m-%d} - {window[1]:%Y-%m-%d}"
    if load <= 0:
        out.status = NOT_EVALUATED
        out.reason = f"no external P load over {when} ({clamp:.0f} kg created)"
        return out
    pct = 100.0 * clamp / load
    top = sorted(s["po4_clamp_attribution_kg"].items(), key=lambda kv: -kv[1])[:3]
    charged = "; ".join(f"{p} {kg:.0f} kg ({100 * kg / clamp:.0f} %)" for p, kg in top) if clamp > 0 else ""
    evidence = {"clamp_kg": clamp, "load_kg": load, "pct": pct, "window": window, "top_debits_kg": top}
    if pct > cfg.created_p_max_pct:
        out.status = FIRES
        out.findings.append(Finding(
            "created_phosphorus", "phosphate clamp",
            f"{clamp:.0f} kg of P created by resetting negative phosphate to 0 over {when}, "
            f"{pct:.1f} % of the {load:.0f} kg external P load (limit {cfg.created_p_max_pct:g} %); "
            f"charged to {charged}", evidence))
    else:
        out.reason = (f"{clamp:.0f} kg created over {when}, {pct:.1f} % of the {load:.0f} kg external "
                      f"P load (limit {cfg.created_p_max_pct:g} %)")
    return out


def default_eval_years(window: Tuple[datetime, datetime]) -> List[int]:
    """The second half of the years whose June-August lies in ``window``."""
    years = [y for y in range(window[0].year, window[1].year + 1)
             if window[0] <= datetime(y, 6, 1) and datetime(y, 8, 31) <= window[1]]
    return years[len(years) // 2:]


def _summer_mean(series, years: Sequence[int]) -> Optional[float]:
    vals = [v for d, v in (series or {}).items() if d.year in years and d.month in (6, 7, 8)]
    return statistics.fmean(vals) if vals else None


CHL, TP = "chlorophyll_a_ug_l", "phosphorus_total_mg_l"


def check_load_response(sim_factory, cfg: CurationConfig, window: Tuple[datetime, datetime],
                        eval_years: Optional[Sequence[int]] = None, base=None) -> CheckOutcome:
    """Summer chlorophyll with every P load x ``load_response_factor``
    against the base run (``base``: its series, else a run of
    ``sim_factory()``). ``sim_factory`` returns a fresh ``Simulation``."""
    from .regression import run_model_on_simulation

    out = CheckOutcome("load_response", PASSES)
    years = list(eval_years) if eval_years else default_eval_years(window)
    if not years:
        out.status, out.reason = NOT_EVALUATED, "no full June-August in the window"
        return out
    if base is None:
        base = run_model_on_simulation(sim_factory(), start=window[0], end=window[1])
    low_sim = sim_factory()
    scaled = scale_p_load(low_sim, cfg.load_response_factor)
    low = run_model_on_simulation(low_sim, start=window[0], end=window[1])
    rel = {}
    for k in (CHL, TP):
        a, b = _summer_mean(base.series.get(k), years), _summer_mean(low.series.get(k), years)
        rel[k] = (b / a - 1.0) if a and b is not None else None
    span = f"{years[0]}" if len(years) == 1 else f"{years[0]}-{years[-1]}"
    cut = f"P load x{cfg.load_response_factor:g}"
    if rel[CHL] is None:
        out.status, out.reason = NOT_EVALUATED, f"no summer chlorophyll in {span}"
        return out
    tp = f", TP {rel[TP] * 100:+.1f} %" if rel[TP] is not None else ""
    what = f"{cut} ({scaled}) changes June-August chlorophyll in {span} by {rel[CHL] * 100:+.1f} %{tp}"
    evidence = {"chl_rel": rel[CHL], "tp_rel": rel[TP], "eval_years": years, "scaled": scaled}
    if rel[CHL] >= 0:
        out.findings.append(Finding("load_response", "wrong sign", what, evidence))
    elif -rel[CHL] < cfg.load_response_min:
        out.findings.append(Finding("load_response", "insensitive",
                                    f"{what} (less than {cfg.load_response_min:.0%})", evidence))
    else:
        out.reason = what
    if out.findings:
        out.status = FIRES
    return out


def _created_p_checks(sim_factory, cfg: CurationConfig, window, eval_years) -> Dict[str, CheckOutcome]:
    audited = run_with_p_audit(sim_factory(), window)
    return {
        "created_phosphorus": check_created_phosphorus(None, cfg, window, audited=audited),
        "load_response": check_load_response(sim_factory, cfg, window, eval_years, base=audited[0]),
    }


def _run_window(sim, window) -> Tuple[datetime, datetime]:
    if window is not None:
        return window
    return sim.env.setup.first_day, sim.env.setup.last_day


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def _stored_run(path: Path, text: str):
    """The Windows run stored in a single-segment study, or None."""
    from .regression import NoStoredResults, read_reference_aquatox_text

    try:
        return read_reference_aquatox_text(text, path.name)
    except NoStoredResults:
        return None


def _dynamics(sim, results, cfg: CurationConfig, why_none: str, port_run=None) -> Dict[str, CheckOutcome]:
    if results is None:
        return {c: CheckOutcome(c, NOT_EVALUATED, why_none)
                for c in ("dominant_alga", "never_nutrient_limited", "mass_balance_closure")}
    return {
        "dominant_alga": check_dominant_alga(sim, results, cfg),
        "never_nutrient_limited": check_never_limited(sim, results, cfg),
        "mass_balance_closure": check_mass_balance(sim, results, cfg, port_run=port_run),
    }


def _not_run() -> Dict[str, CheckOutcome]:
    return {c: CheckOutcome(c, NOT_EVALUATED, "runs the model: curate(dynamic=True) / --dynamic")
            for c in DYNAMIC_CHECKS}


def curate(study: str | Path, observations=None, *, results=None, config: Optional[CurationConfig] = None,
           catch_statistics: Optional[Mapping[str, float]] = None, ranges=None,
           segments: Optional[Sequence[str]] = None, port_run=None, dynamic: bool = False,
           window: Optional[Tuple[datetime, datetime]] = None,
           eval_years: Optional[Sequence[int]] = None, mode: Optional[str] = None) -> CurationReport:
    """Every check on one study. ``observations`` is a J2 table (for the
    trend check); ``results`` a run (``SeriesSet``) for the dynamics checks
    of a single-segment study, else the study's own stored run. For a
    linked study the parameter, loading and fishing checks run on the
    template, the water balance and dynamics per segment (``segments``,
    default all). ``dynamic`` runs the model for the created-P and
    load-response checks (two runs per study or segment) over ``window``
    (default the file's run period); without it they are not evaluated.
    ``mode`` is the model mode of those runs (aquatox.modes)."""
    from .core import Simulation
    from .linked import is_linked_text

    cfg = config or CurationConfig()
    path = Path(study)
    text = path.read_text(encoding="latin-1")
    mode = _modes.check(mode)
    report = CurationReport(study=str(path), model_mode=mode)
    if not dynamic and is_linked_text(text[:200]):
        report.outcomes.update(_not_run())
    if not is_linked_text(text[:200]):
        env, svs = Simulation.parse_scenario(str(path))
        sim = Simulation.from_parsed(env, svs)
        report.outcomes["plausible_range"] = check_plausible_range(sim, cfg, ranges)
        report.outcomes["inflow_organic_exceeds_total"] = check_inflow_organic(sim, cfg)
        report.outcomes["inflow_trend_vs_lake"] = check_inflow_trend(sim, observations, cfg)
        run = results if results is not None else _stored_run(path, text)
        report.outcomes.update(_dynamics(sim, run, cfg, "no stored run in the study and no results given",
                                         port_run))
        report.outcomes["water_balance"] = check_water_balance(sim, cfg)
        report.outcomes["fishing"] = check_fishing(sim, cfg, catch_statistics)
        report.outcomes["slot_type"] = check_slot_type(sim, cfg, run)
        report.outcomes["refractory_deposit_feeding"] = check_refractory_deposit_feeding(sim, cfg, mode)
        if dynamic:
            report.outcomes.update(_created_p_checks(
                lambda: Simulation.from_parsed(*Simulation.parse_scenario(str(path))).set_mode(mode),
                cfg, _run_window(sim, window), eval_years))
        else:
            report.outcomes.update(_not_run())
        return report

    from .linked import load_linked_study

    linked = load_linked_study(path)
    linked.model_mode = mode
    wanted = list(segments) if segments else linked.feedback_set() + linked.cascade_order()
    first = linked.build_simulation(wanted[0])
    report.outcomes["plausible_range"] = check_plausible_range(first, cfg, ranges)
    report.outcomes["fishing"] = check_fishing(first, cfg, catch_statistics)
    report.outcomes["slot_type"] = check_slot_type(first, cfg)
    report.outcomes["refractory_deposit_feeding"] = check_refractory_deposit_feeding(first, cfg, mode)
    for seg in wanted:
        sim = first if seg == wanted[0] else linked.build_simulation(seg)
        seg_obs = [o for o in observations or [] if o.segment == seg]
        outs = {
            "inflow_organic_exceeds_total": check_inflow_organic(sim, cfg),
            "inflow_trend_vs_lake": check_inflow_trend(sim, seg_obs, cfg),
            "water_balance": check_water_balance(sim, cfg),
        }
        try:
            run = linked.segment_reference(seg)
        except Exception as exc:          # a segment without a stored run
            run, why = None, f"no stored run for segment {seg}: {exc}"
        else:
            why = ""
        outs.update(_dynamics(sim, run, cfg, why or "no stored run"))
        if dynamic:
            outs.update(_created_p_checks(lambda seg=seg: linked.build_simulation(seg), cfg,
                                          _run_window(sim, window), eval_years))
        report.segments[seg] = outs
    return report


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m aquatox.curation",
                                description="Curation checks to run before a calibration.")
    p.add_argument("-i", "--study", help="Study file (.txt).")
    p.add_argument("--hertta", help="Observations in the HERTTA format (observations.csv).")
    p.add_argument("--embedded", action="store_true",
                   help="Use the observations embedded in the study (with --flags).")
    p.add_argument("--flags", help="observations.csv, for --embedded.")
    p.add_argument("--report-md", help="Write the report here.")
    p.add_argument("--dynamic", action="store_true",
                   help="Also run the model for the created-P and load-response checks (two runs).")
    p.add_argument("--start", help="Window start for --dynamic, YYYY-MM-DD (default: the file's).")
    p.add_argument("--end", help="Window end for --dynamic, YYYY-MM-DD (default: the file's).")
    p.add_argument("--eval-years", help="Comma-separated years for the load response "
                                        "(default: the second half of the window).")
    p.add_argument("--mode", choices=("aquatox", "corrected"), default="aquatox",
                   help="Model mode of the --dynamic runs (packet H13).")
    p.add_argument("--build-ranges", metavar="AQUATOX_SDB",
                   help="Rebuild aquatox/data/plausible_ranges.csv from the AQUATOX 3.2 library "
                        "and the bundled studies.")
    args = p.parse_args(argv)
    if args.build_ranges:
        root = Path(__file__).resolve().parent.parent
        print(build_ranges(args.build_ranges, [root / s for s in BUNDLED_STUDIES]))
        return 0
    if not args.study:
        p.error("-i/--study is required")
    from . import objectives as _ob
    obs = None
    if args.hertta:
        obs = _ob.read_hertta(args.hertta)
    elif args.embedded:
        obs = _ob.read_embedded_observations(args.study)
        if args.flags:
            obs = _ob.apply_flags(obs, args.flags)
    window = None
    if args.start or args.end:
        if not (args.start and args.end):
            p.error("--start and --end go together")
        window = (datetime.fromisoformat(args.start), datetime.fromisoformat(args.end))
    years = [int(y) for y in args.eval_years.split(",")] if args.eval_years else None
    report = curate(args.study, obs, dynamic=args.dynamic, window=window, eval_years=years,
                    mode=args.mode)
    md = report.to_markdown()
    if args.report_md:
        Path(args.report_md).write_text(md, encoding="utf-8")
    print(md)
    return 1 if report.fired() else 0


if __name__ == "__main__":
    raise SystemExit(main())
