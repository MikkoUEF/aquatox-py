# aquatox/readiness.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Packet R1.4-R1.5: can the model be trusted for this scenario set?

``evaluate(run_dir)`` reads what ``aquatox.scenarios.run`` wrote and returns
one ``Check`` per rule; ``write_report(run_dir)`` writes
``readiness_report.md`` with a figure (SVG) and the CSV table behind each.

Every check is ``pass | warn | fail | not_evaluated`` with a one-line
reason. **No vacuous passes**: a check without the data it needs (too short
a run, no sweep, no observations, no budget) is ``not_evaluated``.

*Evaluation years.* The checks that compare levels use the years after the
transient (``transient``) when the run is long enough to find it, else the
second half of the run's complete years -- and say which.

All thresholds are in ``THRESHOLDS`` with provisional defaults, marked as
such in the report; a scenario file overrides them in ``[thresholds]``.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PASS, WARN, FAIL, NOT_EVALUATED = "pass", "warn", "fail", "not_evaluated"
ORDER = {FAIL: 0, WARN: 1, NOT_EVALUATED: 2, PASS: 3}

#: name -> (provisional default, meaning)
THRESHOLDS: Dict[str, Tuple[float, str]] = {
    "transient_min_years": (6, "fewest complete years to look for the transient"),
    "transient_window": (3, "years in the running mean of the stability rule"),
    "transient_tolerance": (0.05, "running mean within this of the final-third mean: stable"),
    "trend_min_years": (5, "fewest evaluation years for a trend"),
    "trend_pass": (0.05, "|trend| per decade, relative to the mean: pass below"),
    "trend_warn": (0.10, "... warn below, fail above"),
    "sediment_pass": (0.05, "|last-decade trend| of the sediment P store per decade: pass below"),
    "sediment_warn": (0.10, "... warn below, fail above"),
    "extinction_days": (365, "days at the biomass floor that count as extinct"),
    "extinction_floor": (1e-6, "biomass floor, x the organism's own maximum in the run"),
    "mass_balance_pass": (0.01, "|N or P budget residual| / external load: pass below"),
    "mass_balance_warn": (0.02, "... warn below, fail above"),
    "variability_low": (0.5, "model CV of summer means / observed CV: pass above"),
    "variability_high": (2.0, "... and below"),
    "variability_min_years": (3, "fewest observed summers for an observed CV"),
    "initial_state_tolerance": (0.05, "x0.5 / x2 initial-state runs differ from the reference by less"),
    "sign_min_chla": (1.0, "reference summer chl-a (ug/L) below which its sign is not evaluated"),
    "monotonic_tolerance": (0.01, "a reversal larger than this x the reference value fails"),
    "elasticity_low": (0.1, "elasticity of summer TP and chl-a to the load: warn below"),
    "elasticity_high": (2.0, "... and above"),
    "response_fraction": (0.9, "share of the equilibrium response that ends the response time"),
    "pulse_tolerance": (0.05, "recovered: within this of the paired reference"),
    "min_mean_depth_m": (0.1, "volume / area below this is outside physical bounds"),
}

TREND_VARS = (("TP_mg_l", "annual", "TP"), ("TN_mg_l", "annual", "TN"), ("chla_ug_l", "annual", "chl-a"),
              ("summer_min_O2_bottom", None, "summer min O2"), ("sed_P_store_kg", "annual", "sediment P store"))
CHECKS = ("transient", "trend", "sediment_store", "extinction", "mass_balance", "variability",
          "initial_state", "sign", "monotonicity", "elasticity", "response_time", "limitation",
          "pulse_recovery", "level_flow")


def thresholds(overrides: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    out = {k: v[0] for k, v in THRESHOLDS.items()}
    for k, v in (overrides or {}).items():
        if k not in out:
            import difflib
            close = difflib.get_close_matches(k, list(out), n=1)
            raise ValueError(f"[thresholds]: unknown threshold {k!r}"
                             + (f" (did you mean {close[0]!r}?)" if close else ""))
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"[thresholds]: {k} must be a number")
        out[k] = float(v)
    return out


@dataclass
class Check:
    name: str
    status: str
    reason: str
    table: List[Dict[str, Any]] = field(default_factory=list)
    figure: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Reading a run directory
# ---------------------------------------------------------------------------

def _num(x) -> Optional[float]:
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


@dataclass
class Run:
    key: str
    role: str
    values: Dict[str, Any]
    replicate: int
    set_index: Optional[int]
    variant: str
    path: Path
    segment: Optional[str] = None
    _cache: Dict[str, Any] = field(default_factory=dict)

    def _f(self, stem: str, ext: str) -> Path:
        return self.path / (f"{stem}_{self.segment}.{ext}" if self.segment else f"{stem}.{ext}")

    @property
    def done(self) -> bool:
        return (self.path / "provenance.json").exists()

    @property
    def years(self) -> List[Dict[str, Any]]:
        if "years" not in self._cache:
            self._cache["years"] = json.loads(self._f("summary", "json").read_text())
        return self._cache["years"]

    @property
    def daily(self) -> List[Dict[str, Any]]:
        if "daily" not in self._cache:
            with open(self._f("daily", "csv"), newline="") as fh:
                rows = list(csv.DictReader(fh))
            for r in rows:
                r["date"] = datetime.fromisoformat(r["date"])
                for k, v in list(r.items()):
                    if k not in ("date", "dominant_alga"):
                        r[k] = _num(v)
            self._cache["daily"] = rows
        return self._cache["daily"]

    @property
    def organisms(self) -> Dict[str, List[Optional[float]]]:
        if "org" not in self._cache:
            with open(self._f("organisms", "csv"), newline="") as fh:
                rows = list(csv.reader(fh))
            names = rows[0][1:] if rows else []
            self._cache["org"] = {n: [_num(r[i + 1]) for r in rows[1:]] for i, n in enumerate(names)}
        return self._cache["org"]

    @property
    def budget(self) -> Optional[Dict[str, Any]]:
        p = self._f("budget", "json")
        return json.loads(p.read_text()) if p.exists() else None

    @property
    def provenance(self) -> Dict[str, Any]:
        d = json.loads((self.path / "provenance.json").read_text())
        return d.get(self.segment, d) if self.segment else d

    def series(self, var: str, kind: Optional[str] = "annual", complete: bool = True) -> List[Optional[float]]:
        out = []
        for y in self.years:
            if complete and not y["complete"]:
                continue
            if kind is None:
                out.append(y.get(var))
            elif kind == "summer":
                out.append(y["summer"].get(var) if y["summer_complete"] else None)
            else:
                out.append(y[kind].get(var))
        return out


@dataclass
class RunSet:
    path: Path
    plan: Dict[str, Any]
    runs: List[Run]
    scenario: Any
    th: Dict[str, float]
    segment: Optional[str] = None

    def select(self, role: Optional[str] = None, set_index="any", variant: Optional[str] = None,
               **values) -> List[Run]:
        out = []
        for r in self.runs:
            if role is not None and r.role != role:
                continue
            if set_index != "any" and r.set_index != set_index:
                continue
            if variant is not None and r.variant != variant:
                continue
            if any(r.values.get(k) != v for k, v in values.items()):
                continue
            out.append(r)
        return out

    @property
    def sets(self) -> List[Optional[int]]:
        return sorted({r.set_index for r in self.runs}, key=lambda x: -1 if x is None else x)

    def references(self, set_index=None) -> List[Run]:
        return sorted(self.select("reference", set_index=set_index), key=lambda r: r.replicate)


def load_runs(run_dir, segment: Optional[str] = None) -> RunSet:
    from . import scenarios as _sc
    run_dir = Path(run_dir)
    plan = json.loads((run_dir / "plan.json").read_text())
    scenario = _sc.load(plan["scenario"])
    for k, v in (plan.get("overrides") or {}).items():
        setattr(scenario, k, datetime.fromisoformat(v) if k in ("start", "end") and isinstance(v, str) else v)
    runs = [Run(r["key"], r["role"], r["values"], r["replicate"], r["set_index"], r["variant"],
                run_dir / "runs" / r["key"], segment) for r in plan["runs"]]
    runs = [r for r in runs if r.done]
    return RunSet(run_dir, plan, runs, scenario, thresholds(scenario.thresholds), segment)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mean(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _slope(ys: Sequence[float]) -> Optional[float]:
    pts = [(i, y) for i, y in enumerate(ys) if y is not None]
    if len(pts) < 2:
        return None
    mx = sum(i for i, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    sxx = sum((i - mx) ** 2 for i, _ in pts)
    return sum((i - mx) * (y - my) for i, y in pts) / sxx if sxx else None


def rel_trend_per_decade(ys: Sequence[Optional[float]]) -> Optional[float]:
    b, m = _slope(ys), _mean(ys)
    if b is None or not m:
        return None
    return b * 10.0 / abs(m)


#: two-sided 95 % Student-t quantiles by degrees of freedom (30+: 2.0)
_T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23,
        12: 2.18, 15: 2.13, 20: 2.09, 25: 2.06}


def _t95(df: int) -> float:
    for k in sorted(_T95, reverse=True):
        if df >= k:
            return _T95[k] if df < 30 else 2.0
    return _T95[1]


def _detrended_sd(ys: Sequence[float]) -> float:
    """SD of the residuals around the least-squares line: the year-to-year
    noise without the drift."""
    n = len(ys)
    b = _slope(ys) or 0.0
    m = sum(ys) / n
    mx = (n - 1) / 2.0
    res = [y - (m + b * (i - mx)) for i, y in enumerate(ys)]
    return math.sqrt(sum(r * r for r in res) / max(n - 2, 1))


def trend_with_ci(ys: Sequence[Optional[float]]) -> Optional[Tuple[float, float]]:
    """(trend, half-width of its 95 % interval), both per decade relative
    to the mean: OLS slope +- t(n-2) standard errors. None below 3 points."""
    pts = [(i, y) for i, y in enumerate(ys) if y is not None]
    n = len(pts)
    m = _mean([y for _, y in pts])
    b = _slope([y for _, y in pts])
    if n < 3 or b is None or not m:
        return None
    mx = sum(i for i, _ in pts) / n
    sxx = sum((i - mx) ** 2 for i, _ in pts)
    resid = [y - (m + b * (i - mx)) for i, y in pts]
    se = math.sqrt(sum(r * r for r in resid) / (n - 2) / sxx) if sxx else 0.0
    return b * 10.0 / abs(m), _t95(n - 2) * se * 10.0 / abs(m)


def trend_status(t: float, half: float, pass_at: float, warn_at: float) -> Tuple[str, str]:
    """A trend judged against its interval, so that forcing-year noise
    (resampled years differ) is not read as drift: significant (the
    interval excludes 0) -> by its size; not significant -> pass when the
    interval rules out anything above ``warn_at``, else too noisy to tell."""
    lo, hi = t - half, t + half
    if lo > 0 or hi < 0:
        st = PASS if abs(t) < pass_at else WARN if abs(t) < warn_at else FAIL
        return st, f"{t:+.1%} per decade (95 % interval {lo:+.1%} to {hi:+.1%})"
    if max(abs(lo), abs(hi)) < warn_at:
        return PASS, f"no significant trend ({t:+.1%} per decade, interval {lo:+.1%} to {hi:+.1%})"
    return NOT_EVALUATED, f"too noisy to tell ({t:+.1%} per decade, interval {lo:+.1%} to {hi:+.1%})"


def replicate_mean(runs, var, kind) -> List[Optional[float]]:
    """Year by year mean over the replicates (whose forcing years differ,
    so their mean carries less forcing noise)."""
    cols = [r.series(var, kind) for r in runs]
    n = min(len(c) for c in cols) if cols else 0
    return [_mean([c[i] for c in cols]) for i in range(n)]


def _fmt(x, digits=3) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
            return f"{x:.{digits}g}"
        return f"{x:.{digits}g}"
    return str(x)


def transient_years(series: Sequence[Optional[float]], th) -> Optional[int]:
    """The first year from which the running mean (``transient_window``
    years) stays within ``transient_tolerance`` of the final third's mean,
    leaving at least ``trend_min_years`` after it (a steady drift would
    otherwise look settled near the end, the final mean drifting with it);
    None if there is none. Needs ``transient_min_years`` values.

    The tolerance is widened to the running mean's own noise, 2 x the
    final third's interannual SD around its trend / sqrt(window): with
    resampled forcing the years differ by more than 5 % (lake A TN,
    6.5 %), and that spread is the weather, not a transient; detrended, so
    a drifting tail does not widen its own tolerance (R1.8)."""
    ys = list(series)
    n = len(ys)
    w = int(th["transient_window"])
    if n < th["transient_min_years"] or any(y is None for y in ys):
        return None
    final = _mean(ys[n - max(n // 3, w):])
    if not final:
        return 0 if all(abs(y) < 1e-12 for y in ys) else None
    tail = ys[n - max(n // 3, w):]
    noise = 2.0 * _detrended_sd(tail) / math.sqrt(w) / abs(final) if len(tail) >= 4 else 0.0
    tol = max(th["transient_tolerance"], noise)
    rm = [_mean(ys[i:i + w]) for i in range(n - w + 1)]
    for k in range(max(0, n - int(th["trend_min_years"]) + 1)):
        if all(abs(r / final - 1.0) <= tol for r in rm[k:]):
            return k
    return None


@dataclass
class EvalYears:
    """Which complete years the level comparisons use."""
    start: int
    n: int
    how: str


def evaluation_years(rs: RunSet, set_index=None) -> Tuple[Optional[EvalYears], Optional[Check]]:
    refs = rs.references(set_index)
    if not refs:
        return None, None
    n = len(refs[0].series("TP_mg_l"))
    if n == 0:
        return None, None
    th = rs.th
    found = []
    for r in refs:
        for var in ("TP_mg_l", "TN_mg_l", "sed_P_store_kg"):
            found.append(transient_years(r.series(var), th))
    if n >= th["transient_min_years"] and all(f is not None for f in found):
        k = max(found)
        return EvalYears(k, n - k, f"years {k + 1}-{n} (after the {k}-year transient)"), None
    k = n // 2
    why = "too short to find a transient" if n < th["transient_min_years"] else "not settled"
    return EvalYears(k, n - k, f"years {k + 1}-{n} (second half: {why})"), None


def _eval_mean(run: Run, var: str, kind: str, ev: EvalYears) -> Optional[float]:
    ys = run.series(var, kind)
    return _mean(ys[ev.start:ev.start + ev.n])


def _replicate_mean(runs: Sequence[Run], var, kind, ev) -> Optional[float]:
    return _mean([_eval_mean(r, var, kind, ev) for r in runs])


def _worst(statuses: Sequence[str]) -> str:
    return min(statuses, key=lambda s: ORDER[s]) if statuses else NOT_EVALUATED


def _sweeps(rs: RunSet) -> List[Any]:
    return [d for d in rs.scenario.drivers if d.swept and d.what not in ("pulse", "remove")]


def _slice(rs: RunSet, driver, set_index) -> Dict[float, List[Run]]:
    """Runs along ``driver``'s sweep with every other driver neutral (and
    any remove/pulse absent): value -> runs (one per replicate)."""
    others = {}
    for d in rs.scenario.drivers:
        if d.label == driver.label:
            continue
        n = d.neutral()
        if n is None:
            return {}
        others[d.label] = n
    out: Dict[float, List[Run]] = {}
    for v in driver.values:
        runs = [r for r in rs.runs if r.set_index == set_index and r.variant == "main"
                and r.values.get(driver.label) == v
                and all(r.values.get(k) == x for k, x in others.items())]
        if runs:
            out[v] = sorted(runs, key=lambda r: r.replicate)
    return out


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def check_transient(rs: RunSet, si) -> Check:
    refs = rs.references(si)
    th = rs.th
    if not refs:
        return Check("transient", NOT_EVALUATED, "no reference run")
    n = len(refs[0].series("TP_mg_l"))
    table, years = [], []
    for r in refs:
        row = {"replicate": r.replicate}
        for var in ("TP_mg_l", "TN_mg_l", "sed_P_store_kg"):
            k = transient_years(r.series(var), th)
            row[var] = k
            years.append(k)
        table.append(row)
    fig = {"kind": "line", "title": "Annual mean TP of the reference runs", "x": "run year",
           "y": "TP (mg/L)", "series": {f"replicate {r.replicate}": r.series("TP_mg_l") for r in refs}}
    if n < th["transient_min_years"]:
        return Check("transient", NOT_EVALUATED,
                     f"{n} complete years; the stability rule needs {th['transient_min_years']:g}", table, fig)
    if any(k is None for k in years):
        return Check("transient", FAIL, f"TP, TN or the sediment P store does not settle with "
                     f"{th['trend_min_years']:g} years to spare in {n} years (drift, or run longer)", table, fig)
    k = max(years)
    fig["marker"] = k
    return Check("transient", PASS, f"{k} years until the running {th['transient_window']:g}-year mean "
                 f"stays within {th['transient_tolerance']:.0%} of the final mean", table, fig)


def check_trend(rs: RunSet, si, ev: Optional[EvalYears]) -> Check:
    refs = rs.references(si)
    th = rs.th
    if not refs or ev is None:
        return Check("trend", NOT_EVALUATED, "no reference run")
    if ev.n < th["trend_min_years"]:
        return Check("trend", NOT_EVALUATED, f"{ev.n} evaluation years ({ev.how}); a trend needs "
                     f"{th['trend_min_years']:g}")
    table, worst = [], []
    series = {}
    for var, kind, label in TREND_VARS:
        full = replicate_mean(refs, var, kind)
        tc = trend_with_ci(full[ev.start:ev.start + ev.n])
        if tc is None:
            table.append({"variable": label, "trend_per_decade": None, "status": NOT_EVALUATED})
            continue
        st, text = trend_status(tc[0], tc[1], th["trend_pass"], th["trend_warn"])
        table.append({"variable": label, "trend_per_decade": tc[0], "ci_half_width": tc[1], "status": st})
        worst.append((st, label, tc[0], text))
        m = _mean(full) or 1.0
        series[label] = [None if y is None else y / m for y in full]
    fig = {"kind": "line", "title": f"Annual means / their run mean (mean of {len(refs)} replicate(s))",
           "x": "run year", "y": "relative", "series": series, "marker": ev.start}
    if not worst:
        return Check("trend", NOT_EVALUATED, "no variable to trend", table, fig)
    st = _worst([w[0] for w in worst])
    lead = min(worst, key=lambda w: (ORDER[w[0]], -abs(w[2])))
    return Check("trend", st, f"{lead[1]}: {lead[3]} over {ev.how}, mean of {len(refs)} replicate(s)",
                 table, fig)


def check_sediment(rs: RunSet, si, ev) -> Check:
    refs = rs.references(si)
    th = rs.th
    if not refs or ev is None:
        return Check("sediment_store", NOT_EVALUATED, "no reference run")
    ys0 = refs[0].series("sed_P_store_kg")
    if not any(y for y in ys0 if y):
        return Check("sediment_store", NOT_EVALUATED, "the study has no sediment P store")
    n_last = min(10, ev.n)
    if n_last < th["trend_min_years"]:
        return Check("sediment_store", NOT_EVALUATED,
                     f"{ev.n} evaluation years; the last-decade trend needs {th['trend_min_years']:g}",
                     figure={"kind": "line", "title": "Annual mean sediment P store", "x": "run year",
                             "y": "kg", "series": {f"replicate {r.replicate}": r.series("sed_P_store_kg")
                                                   for r in refs}})
    full = replicate_mean(refs, "sed_P_store_kg", "annual")
    tc = trend_with_ci(full[ev.start + ev.n - n_last:ev.start + ev.n])
    fig = {"kind": "line", "title": "Annual mean sediment P store", "x": "run year", "y": "kg",
           "series": {f"replicate {r.replicate}": r.series("sed_P_store_kg") for r in refs}}
    if tc is None:
        return Check("sediment_store", NOT_EVALUATED, "too few years for a trend", figure=fig)
    st, text = trend_status(tc[0], tc[1], th["sediment_pass"], th["sediment_warn"])
    table = [{"last_years": n_last, "replicates": len(refs), "trend_per_decade": tc[0], "ci_half_width": tc[1]}]
    word = {PASS: "levels off", WARN: "still moving", FAIL: "still moving", NOT_EVALUATED: "cannot tell"}[st]
    return Check("sediment_store", st, f"{word}: {text} over the last {n_last} years", table, fig)


def check_extinction(rs: RunSet, si) -> Check:
    refs = rs.references(si)
    th = rs.th
    if not refs:
        return Check("extinction", NOT_EVALUATED, "no reference run")
    table, gone = [], []
    for r in refs:
        for name, xs in r.organisms.items():
            vals = [x for x in xs if x is not None]
            top = max(vals) if vals else 0.0
            if top <= 0:
                continue                          # never present
            floor = th["extinction_floor"] * top
            run = longest = 0
            for x in xs:
                run = run + 1 if (x is None or x <= floor) else 0
                longest = max(longest, run)
            table.append({"replicate": r.replicate, "organism": name, "longest_days_at_floor": longest})
            if longest > th["extinction_days"]:
                gone.append(name)
    days = len(refs[0].daily)
    fig = {"kind": "bar", "title": "Longest spell at the biomass floor (replicate 0)", "y": "days",
           "bars": {row["organism"]: row["longest_days_at_floor"] for row in table if row["replicate"] == refs[0].replicate},
           "line": th["extinction_days"]}
    if days <= th["extinction_days"]:
        return Check("extinction", NOT_EVALUATED, f"a {days}-day run cannot show {th['extinction_days']:g} days "
                     "at the floor", table, fig)
    if gone:
        names = sorted(set(gone))
        return Check("extinction", FAIL, f"{len(names)} organism(s) at the floor > {th['extinction_days']:g} days: "
                     + ", ".join(names[:4]) + (" ..." if len(names) > 4 else ""), table, fig)
    n = len({row["organism"] for row in table})
    return Check("extinction", PASS, f"none of {n} organisms stays at its floor > {th['extinction_days']:g} days",
                 table, fig)


def check_mass_balance(rs: RunSet, si) -> Check:
    refs = rs.references(si)
    th = rs.th
    budgets = [(r, r.budget) for r in refs if r.budget is not None]
    if not budgets:
        return Check("mass_balance", NOT_EVALUATED, "no budget in the reference runs (readiness.budget = false, "
                     "or a linked study)")
    table, worst = [], []
    for r, b in budgets:
        for nut in ("N", "P"):
            t = b.get(nut)
            if not t:
                continue
            load = t["load_kg"]
            err = t["residual_kg"] / load if load else None
            created = t.get("created_kg", 0.0)
            table.append({"replicate": r.replicate, "nutrient": nut, "load_kg": load,
                          "losses_kg": t["losses_kg"], "change_kg": t["change_kg"],
                          "layer1_kg": t.get("layer1_kg", 0.0), "created_kg": created,
                          "residual_kg": t["residual_kg"], "residual_share": err,
                          "created_share": created / load if load else None})
            if err is None:
                continue
            gap = max(abs(err), abs(created / load) if load else 0.0)
            st = PASS if gap < th["mass_balance_pass"] else WARN if gap < th["mass_balance_warn"] else FAIL
            worst.append((st, nut, err, created / load if load else 0.0))
    fig = {"kind": "bar", "title": "Budget residual and created mass, % of external load", "y": "%",
           "bars": {f"{row['nutrient']} residual r{row['replicate']}": 100 * (row["residual_share"] or 0)
                    for row in table} | {f"{row['nutrient']} created r{row['replicate']}":
                                         100 * (row["created_share"] or 0) for row in table}}
    if not worst:
        return Check("mass_balance", NOT_EVALUATED, "no external load to compare with", table, fig)
    st = _worst([w[0] for w in worst])
    lead = max(worst, key=lambda w: max(abs(w[2]), abs(w[3])))
    if abs(lead[3]) > abs(lead[2]):
        reason = f"{lead[1]}: {lead[3]:.1%} of the external load created (step-start clamp)"
    else:
        reason = f"{lead[1]} budget closes to {lead[2]:+.2%} of the external load (layer-1 term included)"
    return Check("mass_balance", st, reason, table, fig)


def _observed_summers(rs: RunSet) -> Optional[Dict[str, Dict[int, float]]]:
    from . import objectives as ob
    obs_src = rs.scenario.observations
    if obs_src is None:
        return None
    if obs_src == "embedded":
        obs = ob.read_embedded_observations(str(rs.scenario.study))
    else:
        obs = ob.read_hertta(obs_src)
    out: Dict[str, Dict[int, List[float]]] = {}
    for o in obs:
        if not o.usable or o.date.month not in (6, 7, 8) or o.target not in ("TP", "TN", "Chl-a"):
            continue
        if o.layer not in ("surface", "epi"):
            continue
        out.setdefault(o.target, {}).setdefault(o.date.year, []).append(o.value)
    return {t: {y: sum(v) / len(v) for y, v in d.items()} for t, d in out.items()}


def _cv(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return statistics.pstdev(xs) / m if m else None


def check_variability(rs: RunSet, si, ev) -> Check:
    th = rs.th
    observed = _observed_summers(rs)
    if observed is None:
        return Check("variability", NOT_EVALUATED, "no observations given (observations = ...)")
    refs = rs.references(si)
    if not refs or ev is None:
        return Check("variability", NOT_EVALUATED, "no reference run")
    if ev.n < th["variability_min_years"]:
        return Check("variability", NOT_EVALUATED, f"{ev.n} evaluation years ({ev.how}); a model CV needs "
                     f"{th['variability_min_years']:g}")
    table, worst = [], []
    for target, var in (("TP", "TP_mg_l"), ("TN", "TN_mg_l"), ("Chl-a", "chla_ug_l")):
        yrs = observed.get(target, {})
        if len(yrs) < th["variability_min_years"]:
            table.append({"target": target, "observed_summers": len(yrs), "status": NOT_EVALUATED})
            continue
        cv_obs = _cv(list(yrs.values()))
        cvs = [_cv(r.series(var, "summer")[ev.start:ev.start + ev.n]) for r in refs]
        cv_mod = _mean([c for c in cvs if c is not None])
        if cv_obs is None or not cv_obs or cv_mod is None:
            table.append({"target": target, "observed_summers": len(yrs), "status": NOT_EVALUATED})
            continue
        ratio = cv_mod / cv_obs
        st = PASS if th["variability_low"] <= ratio <= th["variability_high"] else WARN
        table.append({"target": target, "observed_summers": len(yrs), "cv_observed": cv_obs,
                      "cv_model": cv_mod, "ratio": ratio, "status": st})
        worst.append((st, target, ratio))
    fig = {"kind": "bar", "title": "Interannual CV of summer means", "y": "CV",
           "bars": {f"{row['target']} {k}": row[f"cv_{k}"] for row in table
                    for k in ("observed", "model") if row.get(f"cv_{k}") is not None}}
    if not worst:
        return Check("variability", NOT_EVALUATED,
                     f"fewer than {th['variability_min_years']:g} observed summers per target", table, fig)
    st = _worst([w[0] for w in worst])
    lead = max(worst, key=lambda w: abs(math.log(w[2])) if w[2] > 0 else 99)
    return Check("variability", st, f"{lead[1]}: model CV {lead[2]:.2f} x observed ({ev.how})", table, fig)


def check_initial_state(rs: RunSet, si, ev) -> Check:
    th = rs.th
    refs = [r for r in rs.references(si) if r.replicate == 0]
    lows = rs.select("init_low", set_index=si)
    highs = rs.select("init_high", set_index=si)
    if not refs or not lows or not highs or ev is None:
        return Check("initial_state", NOT_EVALUATED, "no x0.5 / x2 initial-state runs (readiness.initial_state)")
    n = len(refs[0].series("TP_mg_l"))
    if n < th["transient_min_years"]:
        return Check("initial_state", NOT_EVALUATED, f"{n} complete years: too short to compare the starts "
                     f"after a transient (needs {th['transient_min_years']:g})")
    ref, low, high = refs[0], lows[0], highs[0]
    table, worst = [], 0.0
    for var, kind, label in (("TP_mg_l", "summer", "TP"), ("TN_mg_l", "summer", "TN"),
                             ("chla_ug_l", "summer", "chl-a"), ("sed_P_store_kg", "annual", "sediment P")):
        base = _eval_mean(ref, var, kind, ev)
        row = {"variable": label, "reference": base}
        for name, r in (("x0.5", low), ("x2", high)):
            v = _eval_mean(r, var, kind, ev)
            row[name] = v
            if base and v is not None:
                d = v / base - 1.0
                row[f"{name}_diff"] = d
                worst = max(worst, abs(d))
        table.append(row)
    fig = {"kind": "line", "title": "Annual mean TP from three initial states", "x": "run year", "y": "TP (mg/L)",
           "series": {"x0.5": low.series("TP_mg_l"), "reference": ref.series("TP_mg_l"),
                      "x2": high.series("TP_mg_l")}, "marker": ev.start}
    if ev.n < 1:
        return Check("initial_state", NOT_EVALUATED, "no evaluation years", table, fig)
    if worst < th["initial_state_tolerance"]:
        return Check("initial_state", PASS, f"x0.5 and x2 starts end within {worst:.1%} of the reference ({ev.how})",
                     table, fig)
    # Still closing in, or settled apart? Each gap at mid-run against the
    # last year: a gap that is already within tolerance at the end, or has
    # at least halved, is a slow approach, not two equilibria
    # (lake A's sediment P store, R1.8).
    gaps_all = []
    for var, kind, label in (("TP_mg_l", "summer", "TP"), ("TN_mg_l", "summer", "TN"),
                             ("chla_ug_l", "summer", "chl-a"), ("sed_P_store_kg", "annual", "sediment P")):
        b = ref.series(var, kind)
        for r in (low, high):
            x = r.series(var, kind)
            gaps = [abs(xi / bi - 1.0) for xi, bi in zip(x, b) if xi is not None and bi]
            if len(gaps) >= 4:
                gaps_all.append((label, gaps[len(gaps) // 2], gaps[-1]))
    tol = th["initial_state_tolerance"]
    if gaps_all and all(end < tol or end <= 0.5 * mid for _, mid, end in gaps_all):
        lead = max(gaps_all, key=lambda g: g[1])
        return Check("initial_state", WARN, f"still converging, not settled apart: {lead[0]} gap "
                     f"{lead[1]:.1%} at mid-run, {lead[2]:.1%} in the last year (run longer)", table, fig)
    return Check("initial_state", FAIL, f"possible alternative equilibria: the starts still differ by {worst:.1%} "
                 f"({ev.how})", table, fig)


def _p_slice(rs: RunSet, si):
    """The P sweep the load-response checks use: ``P_load``, else
    ``PO4_load`` (phosphate only); rows are keyed by that driver's name."""
    d = next((d for w in ("P_load", "PO4_load") for d in rs.scenario.drivers if d.what == w and d.swept), None)
    if d is None:
        return None, {}
    return d, _slice(rs, d, si)


def check_sign(rs: RunSet, si, ev) -> Check:
    th = rs.th
    d, sl = _p_slice(rs, si)
    key = d.what if d is not None else "P_load"
    if d is None or len(sl) < 2 or ev is None:
        return Check("sign", NOT_EVALUATED, "no P_load or PO4_load sweep with every other driver neutral")
    ms = sorted(sl)
    table = []
    for m in ms:
        table.append({key: m,
                      "summer_TP": _replicate_mean(sl[m], "TP_mg_l", "summer", ev),
                      "summer_chla": _replicate_mean(sl[m], "chla_ug_l", "summer", ev),
                      "summer_min_O2": _replicate_mean(sl[m], "summer_min_O2_bottom", None, ev)})
    lo, hi = table[0], table[-1]
    ref_row = next((t for t in table if t[key] == 1.0), lo)
    fig = {"kind": "xy", "title": "Summer means against the P load multiplier", "x": "P load x",
           "series": {"TP / reference": [(t[key], (t["summer_TP"] or 0) / (ref_row["summer_TP"] or 1))
                                         for t in table],
                      "chl-a / reference": [(t[key], (t["summer_chla"] or 0) / (ref_row["summer_chla"] or 1))
                                            for t in table if ref_row["summer_chla"]],
                      "min O2 / reference": [(t[key], (t["summer_min_O2"] or 0) / (ref_row["summer_min_O2"] or 1))
                                             for t in table if ref_row["summer_min_O2"]]}}
    if any(t["summer_TP"] is None for t in (lo, hi)):
        return Check("sign", NOT_EVALUATED, f"no complete summer in {ev.how}", table, fig)
    parts, statuses = [], []
    dtp = hi["summer_TP"] - lo["summer_TP"]
    statuses.append(PASS if dtp > 0 else FAIL)
    parts.append(f"TP {'up' if dtp > 0 else 'down' if dtp < 0 else 'flat'}")
    chl_ref = ref_row["summer_chla"]
    if chl_ref is None or chl_ref <= th["sign_min_chla"]:
        parts.append(f"chl-a not evaluated (reference {_fmt(chl_ref)} ug/L <= {th['sign_min_chla']:g})")
        chl_ok = None
    else:
        dchl = hi["summer_chla"] - lo["summer_chla"]
        chl_ok = dchl > 0
        statuses.append(PASS if chl_ok else FAIL)
        parts.append(f"chl-a {'up' if dchl > 0 else 'down' if dchl < 0 else 'flat'} "
                     f"({(hi['summer_chla'] / lo['summer_chla'] - 1):+.0%})")
    if lo["summer_min_O2"] is not None and hi["summer_min_O2"] is not None:
        do2 = hi["summer_min_O2"] - lo["summer_min_O2"]
        statuses.append(PASS if do2 < 0 else WARN)
        parts.append(f"summer min O2 {'down' if do2 < 0 else 'up' if do2 > 0 else 'flat'}")
    st = _worst(statuses)
    if chl_ok is None and st == PASS:
        st = NOT_EVALUATED if dtp > 0 else FAIL
    return Check("sign", st, f"P load {ms[0]:g} -> {ms[-1]:g}: " + ", ".join(parts) + f" ({ev.how})", table, fig)


def check_monotonicity(rs: RunSet, si, ev) -> Check:
    th = rs.th
    sweeps = [d for d in _sweeps(rs) if len(d.values) >= 3]
    if not sweeps or ev is None:
        return Check("monotonicity", NOT_EVALUATED, "no sweep of three or more values")
    table, fails, figs = [], [], {}
    for d in sweeps:
        sl = _slice(rs, d, si)
        if len(sl) < 3:
            continue
        ms = sorted(sl)
        for var, label in (("TP_mg_l", "TP"), ("chla_ug_l", "chl-a")):
            ys = [_replicate_mean(sl[m], var, "summer", ev) for m in ms]
            if any(y is None for y in ys):
                continue
            ref = max(abs(y) for y in ys) or 1.0
            steps = [b - a for a, b in zip(ys, ys[1:])]
            up = sum(s for s in steps if s > 0)
            down = -sum(s for s in steps if s < 0)
            reversal = min(up, down) / ref
            ok = reversal <= th["monotonic_tolerance"]
            table.append({"driver": d.label, "variable": label, "values": " ".join(f"{m:g}" for m in ms),
                          "largest_reversal": reversal, "status": PASS if ok else FAIL})
            if not ok:
                fails.append(f"{label} along {d.label}")
            figs[f"{label} ({d.label})"] = [(m, y / ref) for m, y in zip(ms, ys)]
    fig = {"kind": "xy", "title": "Summer means along each sweep / their largest", "x": "driver value",
           "series": figs}
    if not table:
        return Check("monotonicity", NOT_EVALUATED, f"no complete summer in {ev.how}", table, fig)
    if fails:
        return Check("monotonicity", FAIL, "reversal: " + ", ".join(fails), table, fig)
    return Check("monotonicity", PASS, f"no reversal along {len({t['driver'] for t in table})} sweep(s) ({ev.how})",
                 table, fig)


def check_elasticity(rs: RunSet, si, ev) -> Check:
    th = rs.th
    d, sl = _p_slice(rs, si)
    key = d.what if d is not None else "P_load"
    if d is None or 1.0 not in sl or len(sl) < 2 or ev is None:
        return Check("elasticity", NOT_EVALUATED, "no P_load or PO4_load sweep that includes 1.0")
    early = EvalYears(0, min(3, ev.start + ev.n), "first 3 years")
    table, outside = [], []
    for m in sorted(sl):
        if m == 1.0:
            continue
        row = {key: m}
        for var, label in (("TP_mg_l", "TP"), ("chla_ug_l", "chl-a")):
            for span, name in ((early, "first3"), (ev, "late")):
                y0 = _replicate_mean(sl[1.0], var, "summer", span)
                y1 = _replicate_mean(sl[m], var, "summer", span)
                e = (y1 / y0 - 1.0) / (m - 1.0) if (y0 and y1 is not None) else None
                row[f"{label}_{name}"] = e
                if e is not None and name == "late" and not th["elasticity_low"] <= e <= th["elasticity_high"]:
                    outside.append(f"{label} {e:.2f} at x{m:g}")
        table.append(row)
    fig = {"kind": "bar", "title": "Elasticity of summer means to the P load (late years)", "y": "% / %",
           "bars": {f"{k.split('_')[0]} x{row[key]:g}": row[k] for row in table for k in row
                    if k.endswith("_late") and row[k] is not None},
           "line": th["elasticity_low"]}
    vals = [row[k] for row in table for k in row if k.endswith("_late") and row[k] is not None]
    if not vals:
        return Check("elasticity", NOT_EVALUATED, f"no complete summer in {ev.how}", table, fig)
    if outside:
        return Check("elasticity", WARN, f"outside {th['elasticity_low']:g}-{th['elasticity_high']:g}: "
                     + ", ".join(outside[:3]), table, fig)
    return Check("elasticity", PASS, f"late elasticities {min(vals):.2f}-{max(vals):.2f} ({ev.how})", table, fig)


def check_response_time(rs: RunSet, si, ev) -> Check:
    th = rs.th
    d, sl = _p_slice(rs, si)
    key = d.what if d is not None else "P_load"
    if d is None or 1.0 not in sl or ev is None:
        return Check("response_time", NOT_EVALUATED, "no P_load or PO4_load sweep that includes 1.0")
    n = len(sl[1.0][0].series("TP_mg_l", "summer"))
    if n < th["transient_min_years"]:
        return Check("response_time", NOT_EVALUATED, f"{n} complete years; an equilibrium response needs "
                     f"{th['transient_min_years']:g}")
    table, series, never = [], {}, []
    ref = [_mean([r.series("TP_mg_l", "summer")[i] for r in sl[1.0]]) for i in range(n)]
    for m in sorted(sl):
        if m == 1.0:
            continue
        scen = [_mean([r.series("TP_mg_l", "summer")[i] for r in sl[m]]) for i in range(n)]
        dlt = [None if (a is None or b is None) else b - a for a, b in zip(ref, scen)]
        eq = _mean(dlt[ev.start:])
        years = None
        if eq:
            for i, x in enumerate(dlt):
                if x is not None and x / eq >= th["response_fraction"]:
                    years = i + 1
                    break
        table.append({key: m, "equilibrium_dTP": eq, "years_to_90pct": years})
        series[f"x{m:g}"] = [None if (x is None or not eq) else x / eq for x in dlt]
        if years is None:
            never.append(m)
    fig = {"kind": "line", "title": "Summer TP response / its equilibrium", "x": "run year", "y": "share",
           "series": series, "marker": ev.start}
    if never:
        return Check("response_time", WARN, "never reaches "
                     f"{th['response_fraction']:.0%} of its equilibrium at x{', x'.join(f'{m:g}' for m in never)}",
                     table, fig)
    ys = [t["years_to_90pct"] for t in table]
    span = f"{min(ys)}" if min(ys) == max(ys) else f"{min(ys)}-{max(ys)}"
    return Check("response_time", PASS, f"{span} year(s) to {th['response_fraction']:.0%} of the "
                 "equilibrium TP response (reported)", table, fig)


SEASONS = {"winter": (12, 1, 2), "spring": (3, 4, 5), "summer": (6, 7, 8), "autumn": (9, 10, 11)}


def check_limitation(rs: RunSet, si, ev) -> Check:
    d, sl = _p_slice(rs, si)
    key = d.what if d is not None else "P_load"
    groups = {m: runs for m, runs in sl.items()} if sl else {1.0: rs.references(si)}
    if not any(groups.values()) or ev is None:
        return Check("limitation", NOT_EVALUATED, "no reference run")
    table = []
    for m, runs in sorted(groups.items()):
        run = runs[0]
        start = run.years[ev.start]["start"] if ev.start < len(run.years) else None
        rows = [r for r in run.daily if start is None or r["date"] >= datetime.fromisoformat(start)]
        for season, months in SEASONS.items():
            sel = [r for r in rows if r["date"].month in months]
            p = _mean([r.get("P_lim") for r in sel])
            nl = _mean([r.get("N_lim") for r in sel])
            lim = None if p is None or nl is None else ("P" if p < nl else "N")
            table.append({key: m, "season": season, "P_lim": p, "N_lim": nl, "limiting": lim})
    fig = {"kind": "bar", "title": "Phytoplankton nutrient limitation (1 = none), reference", "y": "limitation",
           "bars": {f"{t['season']} {k}": t[f"{k}_lim"] for t in table if t[key] == 1.0
                    for k in ("P", "N") if t[f"{k}_lim"] is not None}}
    summer = [t for t in table if t["season"] == "summer" and t["limiting"]]
    if not summer:
        return Check("limitation", NOT_EVALUATED, "no phytoplankton", table, fig)
    lims = " / ".join(f"x{t[key]:g}: {t['limiting']}" for t in summer)
    return Check("limitation", PASS, f"summer limiting nutrient {lims} (reported)", table, fig)


def check_pulse(rs: RunSet, si) -> Check:
    th = rs.th
    pulses = [d for d in rs.scenario.drivers if d.what == "pulse"]
    if not pulses:
        return Check("pulse_recovery", NOT_EVALUATED, "no pulse driver")
    table, fails, series = [], [], {}
    for d in pulses:
        on = [r for r in rs.runs if r.set_index == si and r.variant == "main" and r.values.get(d.label) is True]
        for r in on:
            twin_values = dict(r.values, **{d.label: False})
            twin = next((x for x in rs.runs if x.set_index == si and x.variant == "main"
                         and x.replicate == r.replicate and x.values == twin_values), None)
            if twin is None:
                continue
            ref = {x["date"]: x for x in twin.daily}
            end = d.options["start"] + timedelta(days=d.options["days"])
            for var, label in (("TP_mg_l", "TP"), ("chla_ug_l", "chl-a")):
                devs = []
                for x in r.daily:
                    b = ref.get(x["date"], {}).get(var)
                    if x["date"] >= d.options["start"] and b and x[var] is not None:
                        devs.append((x["date"], x[var] / b - 1.0))
                if not devs:
                    continue
                peak = max(devs, key=lambda p: abs(p[1]))
                last_out = max((t for t, v in devs if abs(v) > th["pulse_tolerance"]), default=None)
                after = [t for t, _ in devs if t > (last_out or end)]
                recovered = last_out is None or bool(after)
                days = 0 if last_out is None or last_out < end else (last_out - end).days + 1
                table.append({"pulse": d.label, "replicate": r.replicate, "variable": label,
                              "peak": peak[1], "peak_date": peak[0].strftime("%Y-%m-%d"),
                              "days_to_recover_after_pulse": days if recovered else None})
                if not recovered:
                    fails.append(f"{label} ({d.label})")
                if r.replicate == 0 and len(series) < 4:
                    series[f"{label} r{r.replicate}"] = [v for _, v in devs[:730]]
    fig = {"kind": "line", "title": "Pulse run / paired reference - 1, from the pulse start", "x": "day",
           "y": "relative difference", "series": series}
    if not table:
        return Check("pulse_recovery", NOT_EVALUATED, "no pulse run with its paired reference", table, fig)
    if fails:
        return Check("pulse_recovery", FAIL, "not back within the run: " + ", ".join(fails), table, fig)
    worst = max(t["days_to_recover_after_pulse"] for t in table)
    peak = max(table, key=lambda t: abs(t["peak"]))
    return Check("pulse_recovery", PASS, f"peak {peak['variable']} {peak['peak']:+.0%}; back within "
                 f"{th['pulse_tolerance']:.0%} {worst} days after the pulse", table, fig)


def _area(rs: RunSet) -> Optional[float]:
    from .core import Simulation
    try:
        env, _ = Simulation.parse_scenario(str(rs.scenario.study))
        return env.area
    except Exception:
        return None


def check_level_flow(rs: RunSet, si) -> Check:
    th = rs.th
    drivers = [d for d in rs.scenario.drivers if d.what in ("level", "flow")]
    if not drivers:
        return Check("level_flow", NOT_EVALUATED, "no level or flow driver")
    area = _area(rs)
    refs = rs.references(si)
    if not refs:
        return Check("level_flow", NOT_EVALUATED, "no reference run")

    def residence(run) -> Optional[float]:
        v = _mean([r["volume_m3"] for r in run.daily])
        q = _mean([r["outflow_m3_d"] for r in run.daily])
        return v / q / 365.25 if v and q else None
    base = _mean([residence(r) for r in refs])
    table, bad, series = [], [], {}
    for d in drivers:
        for v, runs in sorted(_slice(rs, d, si).items()):
            vmin = min((r["volume_m3"] for run in runs for r in run.daily if r["volume_m3"] is not None),
                       default=None)
            depth = vmin / area if (vmin is not None and area) else None
            rt = _mean([residence(r) for r in runs])
            ok = vmin is not None and vmin > 0 and (depth is None or depth >= th["min_mean_depth_m"])
            table.append({"driver": d.label, "value": v, "min_volume_m3": vmin, "min_mean_depth_m": depth,
                          "residence_time_years": rt,
                          "residence_change": (rt / base - 1.0) if (rt and base) else None})
            if not ok:
                bad.append(f"{d.label} {v:g}")
            series[f"{d.label} {v:g}"] = [r["volume_m3"] for r in runs[0].daily][::7]
    fig = {"kind": "line", "title": "Water volume (weekly)", "x": "week", "y": "m3", "series": series}
    if bad:
        return Check("level_flow", FAIL, "volume outside physical bounds: " + ", ".join(bad), table, fig)
    rts = [t["residence_change"] for t in table if t["residence_change"] is not None]
    rng = f"; residence time {min(rts):+.0%} to {max(rts):+.0%}" if rts else ""
    return Check("level_flow", PASS, f"volume within bounds in {len(table)} runs{rng}", table, fig)


def evaluate(run_dir, segment: Optional[str] = None) -> Tuple[RunSet, Dict[Optional[int], List[Check]]]:
    """Every check for every parameter set: set index -> checks."""
    rs = load_runs(run_dir, segment)
    out = {}
    for si in rs.sets:
        ev, _ = evaluation_years(rs, si)
        out[si] = [
            check_transient(rs, si), check_trend(rs, si, ev), check_sediment(rs, si, ev),
            check_extinction(rs, si), check_mass_balance(rs, si), check_variability(rs, si, ev),
            check_initial_state(rs, si, ev), check_sign(rs, si, ev), check_monotonicity(rs, si, ev),
            check_elasticity(rs, si, ev), check_response_time(rs, si, ev), check_limitation(rs, si, ev),
            check_pulse(rs, si), check_level_flow(rs, si),
        ]
    return rs, out


# ---------------------------------------------------------------------------
# The report (R1.5)
# ---------------------------------------------------------------------------

TITLES = {
    "transient": "Transient", "trend": "Trend", "sediment_store": "Sediment P store",
    "extinction": "Extinction", "mass_balance": "Mass balance", "variability": "Variability",
    "initial_state": "Initial state", "sign": "Sign of the load response", "monotonicity": "Monotonicity",
    "elasticity": "Elasticity", "response_time": "Response time", "limitation": "Nutrient limitation",
    "pulse_recovery": "Pulse recovery", "level_flow": "Level and flow",
}
RULES = {
    "transient": "years until the running mean of TP, TN and the sediment P store stays near its final value; "
                 "later checks use the years after it",
    "trend": "linear trend of annual means (TP, TN, chl-a, summer min O2, sediment P store) per decade",
    "sediment_store": "the sediment P store levels off (last-decade trend)",
    "extinction": "no organism at its biomass floor for more than a year",
    "mass_balance": "N and P budgets close to the external load, the steady-state layer-1 term included (R1.6)",
    "variability": "interannual CV of summer means against the observed CV",
    "initial_state": "runs from x0.5 and x2 sediment and biota end near the reference",
    "sign": "P load up -> summer chl-a and TP up, summer min O2 down",
    "monotonicity": "no reversal along a sweep",
    "elasticity": "% change in summer TP and chl-a per % change in load (first 3 years, late years)",
    "response_time": "years to 90 % of the equilibrium response",
    "limitation": "limiting nutrient by season at each multiplier",
    "pulse_recovery": "peak and days back within tolerance of the paired reference",
    "level_flow": "volume within physical bounds; change in residence time",
}
ICON = {PASS: "pass", WARN: "**warn**", FAIL: "**FAIL**", NOT_EVALUATED: "not evaluated"}


def _figure(check: Check, path: Path) -> Optional[str]:
    from . import svgplot
    f = check.figure
    if not f:
        return None
    if f["kind"] == "bar":
        svg = svgplot.bar(f.get("bars", {}), f["title"], f.get("y", ""), hline=f.get("line"))
    else:
        svg = svgplot.line(f.get("series", {}), f["title"], f.get("x", ""), f.get("y", ""),
                           marker=f.get("marker"), hline=f.get("line"))
    path.write_text(svg)
    return path.name


def _table_csv(check: Check, path: Path) -> Optional[str]:
    if not check.table:
        return None
    cols = []
    for row in check.table:
        for k in row:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for row in check.table:
            w.writerow(["" if row.get(c) is None else row.get(c) for c in cols])
    return path.name


def _md_table(rows: List[Dict[str, Any]], limit: int = 12) -> List[str]:
    if not rows:
        return []
    cols = []
    for row in rows:
        for k in row:
            if k not in cols:
                cols.append(k)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in rows[:limit]:
        out.append("| " + " | ".join(_fmt(row.get(c)) for c in cols) + " |")
    if len(rows) > limit:
        out.append(f"\n({len(rows) - limit} more rows in the CSV)")
    return out


def _segments(run_dir: Path) -> List[Optional[str]]:
    plan = json.loads((run_dir / "plan.json").read_text())
    for r in plan["runs"]:
        p = run_dir / "runs" / r["key"]
        if (p / "provenance.json").exists():
            segs = sorted(x.name[len("daily_"):-4] for x in p.glob("daily_*.csv"))
            return segs or [None]
    return [None]


def write_report(run_dir) -> Path:
    """``readiness_report.md`` in ``run_dir``, figures and tables in
    ``run_dir/report/``."""
    run_dir = Path(run_dir)
    fig_dir = run_dir / "report"
    fig_dir.mkdir(exist_ok=True)
    plan = json.loads((run_dir / "plan.json").read_text())
    lines: List[str] = []
    segments = _segments(run_dir)
    first = True
    for seg in segments:
        rs, by_set = evaluate(run_dir, seg)
        if first:
            sc = rs.scenario
            n_done = len(rs.runs)
            prov = rs.runs[0].provenance if rs.runs else {}
            lines += [f"# Readiness report: {sc.name or Path(plan['scenario']).stem}", "",
                      "| | |", "|---|---|",
                      f"| study | `{Path(sc.study).name}` |",
                      f"| mode | {sc.mode} |",
                      f"| port version | {prov.get('version', plan.get('version'))} |",
                      f"| forcing | {sc.forcing}" + (f", seed {sc.seed}, {sc.replicates} replicate(s)"
                                                     if sc.forcing == "resample_years" else "") + " |",
                      f"| period | {prov.get('window', ['?', '?'])[0][:10]} - {prov.get('window', ['?', '?'])[1][:10]} |",
                      f"| drivers | " + ("; ".join(f"{d.label} {d.values if d.what != 'pulse' else d.options}"
                                                   for d in sc.drivers) or "none") + " |",
                      f"| runs | {n_done} of {len(plan['runs'])} done |", ""]
            missing = len(plan["runs"]) - n_done
            if missing:
                lines += [f"**{missing} planned run(s) are missing (failed or not run); checks use what exists.**", ""]
            first = False
        for si, checks in by_set.items():
            where = " / ".join(x for x in (f"segment {seg}" if seg else "", f"parameter set {si}" if si is not None else "") if x)
            lines += [f"## Summary{(' -- ' + where) if where else ''}", "", "| check | status | reason |",
                      "|---|---|---|"]
            lines += [f"| [{TITLES[c.name]}](#{c.name.replace('_', '-')}{'-' + str(si) if si is not None else ''}"
                      f"{'-' + seg if seg else ''}) | {ICON[c.status]} | {c.reason} |" for c in checks]
            counts = {s: sum(c.status == s for c in checks) for s in (PASS, WARN, FAIL, NOT_EVALUATED)}
            lines += ["", f"{counts[PASS]} pass, {counts[WARN]} warn, {counts[FAIL]} fail, "
                          f"{counts[NOT_EVALUATED]} not evaluated.", ""]
            for c in checks:
                stem = c.name + (f"_set{si}" if si is not None else "") + (f"_{seg}" if seg else "")
                anchor = c.name.replace("_", "-") + (f"-{si}" if si is not None else "") + (f"-{seg}" if seg else "")
                lines += [f'<a id="{anchor}"></a>', f"### {TITLES[c.name]}{(' -- ' + where) if where else ''}", "",
                          f"*Rule:* {RULES[c.name]}.", "", f"**{c.status}** -- {c.reason}", ""]
                fig = _figure(c, fig_dir / f"{stem}.svg")
                if fig:
                    lines += [f"![{TITLES[c.name]}](report/{fig})", ""]
                tab = _table_csv(c, fig_dir / f"{stem}.csv")
                if tab:
                    lines += _md_table(c.table) + ["", f"Table: [report/{tab}](report/{tab})", ""]
    th = thresholds(load_runs(run_dir, segments[0]).scenario.thresholds)
    lines += ["## Thresholds", "",
              "**Provisional defaults**, to be settled with use; a scenario overrides them in `[thresholds]`. "
              "Overridden values are marked.", "", "| threshold | value | meaning |", "|---|---|---|"]
    for k, (default, meaning) in THRESHOLDS.items():
        mark = "" if th[k] == default else f" (default {default:g})"
        lines.append(f"| {k} | {th[k]:g}{mark} | {meaning} |")
    out = run_dir / "readiness_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
