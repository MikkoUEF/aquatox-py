# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Packet R2 A3.5: running one campaign -- evaluation, scoring, the four
algorithms, checkpoint-resume, the summary and the written-back solutions.

**One run** covers the study's first day (its initial state) to the later
of the two windows' ends, with budgets on (``evaluate(budget=True)``: the
created-P constraint and the closure of every reported solution) and the
screening outputs (``screening.budget_extra``: phytoplankton shares,
trophic levels). It is scored twice, on the observations of the fit window
and of the validation window: per target the RMSE of ``objectives`` (log
values for TP and chl-a, plain for TN and O2; no weights across targets),
n and bias (model - observed, the target's unit), and the concentrated
likelihood ``scalarise`` (``fit:scalar``) for the single-objective
algorithms. Only the fit window steers a search; the validation scores are
recorded beside it.

**Constraints**: created P / external P load <= ``created_p_max``
(default 1 %); a fit-window surface chl-a model mean below
``viability_chla_min`` (default 1 ug/L) is a collapsed lake. A run that
breaks one is infeasible (NSGA-II/DE: G > 0; never a reported solution).
Packet R3.2 adds the spec's ``[[constraint]]`` entries (``constraint_value``):
a broken hard one is infeasible the same way, a soft one is reported and,
under NSGA-II with ``objective = true``, an extra objective.

**Indicators** (packet R3.1): per target and window also NSE, KGE, r,
pbias and MAE, seasonal RMSE/bias/NSE, and the deep O2 per year (model and
observed); every run also keeps the solver's step statistics (R3.5).

**Algorithms** (all in the unit cube of the parameters, log or linear per
parameter): ``morris`` (SALib, one factor per parameter, ``r``
trajectories, ``levels``), ``lhs``, ``nsga2`` (pymoo, the fit RMSE of each
target an objective) and ``de`` (pymoo DE/rand/1/bin on ``fit:scalar``).
The baseline (the file's values) is always evaluation 0 (generation -1),
run in the same batch as the first design or generation: when it fails or
breaks the created-P constraint the batch is stopped and the campaign
refused.

**Checkpoint**: ``evaluations.jsonl`` gets one line per finished run
(generation, index, unit vector, outputs), written as each run ends; the
pymoo algorithm is pickled to ``state.pkl`` after every generation. A
restarted runner re-plans (the same seed gives the same design; a pymoo
generation is asked again from its pickled random state, so it gets the
same vectors) and runs only what is missing.
"""
from __future__ import annotations

import concurrent.futures as _futures
import json
import math
import multiprocessing
import os
import pickle
import random
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .spec import Campaign, read_observations

FAILED = 1e3
OUTPUT_COLUMNS = ("chlorophyll_a_ug_l", "phosphorus_total_mg_l", "nitrogen_total_mg_l", "oxygen_mg_l",
                  "inflow_m3_per_day", "outflow_m3_per_day")


class Cancelled(Exception):
    pass


class Paused(Exception):
    """Packet RO1: the runner stopped before a generation it was not allowed
    to start (a batch job's time limit); everything checkpointed so far stays,
    and a rerun on the same folder continues with that generation."""

    def __init__(self, generation: int):
        super().__init__(f"paused before generation {generation}")
        self.generation = generation


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score(camp: Campaign, result, observations) -> dict:
    """The outputs of one evaluator result: status, metrics (flat, for
    evaldb and the summary), budget rows, feasibility."""
    from .. import evaldb
    from .. import objectives as ob
    from .. import screening
    out = {"status": "ok" if result.ok else "crash", "reason": result.reason, "seconds": result.seconds,
           "metrics": {}, "budget": {}, "violations": [], "solver": getattr(result, "solver_stats", None) or {}}
    if not result.ok:
        if result.reason.startswith("stalled"):
            out["status"] = "timeout"
        return out
    if camp.linked:
        return score_linked(camp, result, observations, out)
    seg = result.output
    m = out["metrics"]
    exclude = {t: "not a target of this campaign" for t in ob.TARGETS if t not in camp.targets}
    cfg = ob.ObjectiveConfig(layers=camp.layers, season="growing" if camp.season == "growing" else "full",
                             exclude=exclude)
    for wname, w in (("fit", camp.fit), ("val", camp.validation)):
        obs_w = [o for o in observations if w[0] <= o.date <= w[1]]
        res = ob.objectives(obs_w, seg, cfg)
        for t in camp.targets:
            ts = res.targets[t]
            m[f"{wname}:{t}:rmse"] = ts.value if ts.status == ob.SCORED else math.nan
            m[f"{wname}:{t}:n"] = ts.n
        if wname == "fit" and camp.algorithm["name"] == "lm":
            # packet LM1: the fit residuals by observation, for the
            # least-squares vector (``lm_vector``)
            out["residuals"] = {k: [r, w] for t in camp.targets if res.targets[t].status == ob.SCORED
                                for k, r, w in zip(res.targets[t].keys, res.targets[t].residuals,
                                                   res.targets[t].weights)}
        try:
            m[f"{wname}:scalar"] = ob.scalarise(res)
        except ValueError:
            m[f"{wname}:scalar"] = math.nan
        rows, _ = ob.compare_table(obs_w, seg, ("all",), window=w)
        for r in rows:
            if r["layer"] == "surface" and r["target"] in camp.targets:
                m[f"{wname}:{r['target']}:bias"] = r["bias"]
                m[f"{wname}:{r['target']}:model_mean"] = r["model_mean"]
                m[f"{wname}:{r['target']}:obs_mean"] = r["obs_mean"]
        # packet R3.1: NSE, KGE, r, pbias, MAE on the RMSE's pairs, and the
        # seasonal rmse / bias / nse
        for t, ind in ob.target_indicators(obs_w, seg, cfg).items():
            if t not in camp.targets:
                continue
            for k in INDICATORS:
                m[f"{wname}:{t}:{k}"] = ind[k]
            for season in ob.INDICATOR_SEASONS:
                for k in ("rmse", "bias", "nse"):
                    if f"{season}_{k}" in ind:
                        m[f"{wname}:{t}:{season}:{k}"] = ind[f"{season}_{k}"]
    # surface chl-a mean in the fit window: on the observation days when
    # there are chl-a observations, else every day
    chla = m.get("fit:Chl-a:model_mean")
    if chla is None:
        s = seg.series.get("chlorophyll_a_ug_l", {})
        vals = [v for t, v in s.items() if camp.fit[0] <= t <= camp.fit[1]]
        chla = sum(vals) / len(vals) if vals else math.nan
    m["fit:chla_surface_mean"] = chla
    so = screening.run_outputs(result, [], None)
    for k in ("budget:P_retention", "budget:N_retention", "budget:hypolimnion_O2_min", "budget:dominant_share"):
        if isinstance(so.get(k), (int, float)):
            m[k] = so[k]
    out["dominant_alga"] = so.get("budget:dominant_alga")
    for k, v in (seg.extras.get("phyto_share") or {}).items():
        m[f"share:{k}"] = v
    for k, v in so.items():
        if k.startswith("level_min:") and isinstance(v, (int, float)):
            m[k] = v
    budget = (seg.extras or {}).get("budget")
    out["budget"] = evaldb.budget_rows(budget)
    p = (budget or {}).get("P") or {}
    frac = None
    if p.get("load_kg"):
        frac = p.get("created_kg", 0.0) / p["load_kg"]
    m["created_p_frac"] = frac if frac is not None else math.nan
    for nut in ("P", "N"):
        if f"{nut}:mb_drift" in out["budget"]:
            m[f"{nut}:mb_drift"] = out["budget"][f"{nut}:mb_drift"]
    if camp.created_p_max is not None and frac is not None and frac > camp.created_p_max:
        out["violations"].append("created_p")
    collapsed = camp.viability_chla_min is not None and not (chla >= camp.viability_chla_min)
    m["collapsed"] = float(collapsed)
    if collapsed:
        out["violations"].append("collapsed")
    # packet R3.1: deep oxygen per year, model and observed
    deep = deep_o2(seg)
    bottom = observed_bottom_o2(observations)
    for year in range(camp.run_window[0].year, camp.run_window[1].year + 1):
        vals = [v for t, v in deep.items() if t.year == year]
        if vals:
            m[f"o2_hypo:{year}:min"] = min(vals)
            m[f"o2_hypo:{year}:days_below_2"] = float(sum(1 for v in vals if v < 2.0))
        if year in bottom:
            m[f"obs:o2_bottom:{year}:min"] = bottom[year]
    # packet R3.2: the ecological constraints
    out["constraints"] = {}
    for c in camp.constraints:
        value, g = constraint_value(camp, c, seg, deep, bottom)
        out["constraints"][c.name] = {"value": value, "g": g, "holds": g <= 0.0, "mode": c.mode}
        m[f"constraint:{c.name}"] = value if value is not None else math.nan
        m[f"constraint:{c.name}:holds"] = float(g <= 0.0)
        if g > 0.0 and c.hard:
            out["violations"].append(f"constraint:{c.name}")
    return out


# ---------------------------------------------------------------------------
# A linked study
# ---------------------------------------------------------------------------

def lake_budget(budget: Optional[dict]) -> Dict[str, dict]:
    """A linked run's lake budget (``evaluator.Result.budget``) in the form
    ``evaldb.budget_rows`` reads: the washout over the links and the washin
    they deliver are internal, so the terms keep one ``washout: outlets``
    (the lake's outflow) and drop both; the residual is the segments' summed
    rate residual (what no booked term explains)."""
    out: Dict[str, dict] = {}
    for nut in ("P", "N"):
        b = (budget or {}).get(nut)
        if not b:
            continue
        terms = {k: v for k, v in (b.get("terms_kg") or {}).items()
                 if not k.startswith(("washout", "washin", "created", "rk_residual"))}
        terms["washout: outlets"] = -b["outflow_kg"]
        out[nut] = {"load_kg": b["load_kg"], "created_kg": b.get("created_kg", 0.0),
                    "change_kg": b.get("change_kg"), "residual_kg": b.get("rk_residual_kg"),
                    "mass_start_kg": b.get("mass_start_kg"), "mass_end_kg": b.get("mass_end_kg"),
                    "terms_kg": terms}
    return out


def _normalised(t: str, rmse: float, obs_mean: Optional[float]) -> float:
    """A segment's error on a scale shared by the segments: the log targets'
    RMSE as it is (already relative), the others' over the observed mean."""
    from .. import objectives as ob
    if t in ob.LOG_TARGETS:
        return rmse
    if obs_mean is None or not math.isfinite(obs_mean) or obs_mean <= 0:
        return math.nan
    return rmse / obs_mean


def score_linked(camp: Campaign, result, observations, out: dict) -> dict:
    """``score`` for a linked study. Each segment with observations
    (``camp.segment_sites``) is scored as a single segment is; its metrics
    are kept as ``<window>:<segment>/<target>:<metric>``. The campaign's
    objective per target, ``<window>:<target>:rmse``, pools them:
    ``pooling = "normalised"`` (default) the mean of the segments'
    normalised errors (``_normalised``) weighted by their n, ``"plain"`` the
    RMSE over all their pairs (one unit, as the single segment's). Bias,
    means and indicators pool as n-weighted means; the scalar is the
    likelihood over all segments' residuals. The budget is the lake's
    (``lake_budget``); constraints hold in every segment (the worst one
    counts); the chl-a viability is the n-weighted fit-window mean.

    Packet TL1.2: a segment's observations are its sites' (``segment_obs``:
    the copies a linked file embeds in several segments counted once); the
    two sides of a stratified pair may share a site, each then scored on its
    side's samples (``objectives.match``), and the hypolimnion segment's
    bias and means are those of its hypolimnion rows."""
    from .. import evaldb
    from .. import objectives as ob
    from .. import screening
    m = out["metrics"]
    exclude = {t: "not a target of this campaign" for t in ob.TARGETS if t not in camp.targets}
    cfg = ob.ObjectiveConfig(layers=camp.layers, season="growing" if camp.season == "growing" else "full",
                             exclude=exclude)
    by_seg = {seg: segment_obs(observations, sites) for seg, sites in camp.segment_sites.items()}
    chla_parts: List[Tuple[int, float]] = []
    for wname, w in (("fit", camp.fit), ("val", camp.validation)):
        pooled: Dict[str, List[Tuple[int, float]]] = {t: [] for t in camp.targets}
        resid: Dict[str, Tuple[List[float], List[float]]] = {t: ([], []) for t in camp.targets}
        stats: Dict[str, Dict[str, List[Tuple[int, float]]]] = {t: {} for t in camp.targets}
        for seg, obs in by_seg.items():
            so = result.segments.get(seg)
            if so is None:
                continue
            obs_w = [o for o in obs if w[0] <= o.date <= w[1]]
            if not obs_w:
                continue
            res = ob.objectives(obs_w, so, cfg)
            rows, _ = ob.compare_table(obs_w, so, ("all",), window=w)
            own = "hypolimnion" if getattr(so, "pair_layer", None) == "hypo" else "surface"
            surf = {r["target"]: r for r in rows if r["layer"] == own}
            for t in camp.targets:
                ts = res.targets[t]
                v = ts.value if ts.status == ob.SCORED else math.nan
                m[f"{wname}:{seg}/{t}:rmse"] = v
                m[f"{wname}:{seg}/{t}:n"] = ts.n
                r = surf.get(t)
                for k in ("bias", "model_mean", "obs_mean"):
                    if r is not None and r.get(k) is not None:
                        m[f"{wname}:{seg}/{t}:{k}"] = r[k]
                        stats[t].setdefault(k, []).append((r["n"], r[k]))
                if ts.status == ob.SCORED and ts.n:
                    e = _normalised(t, v, r["obs_mean"] if r else None)
                    if math.isfinite(e):
                        pooled[t].append((ts.n, e))
                    resid[t][0].extend(ts.residuals)
                    resid[t][1].extend(ts.weights or [1.0] * len(ts.residuals))
                if t == "Chl-a" and wname == "fit" and r is not None and r.get("model_mean") is not None:
                    chla_parts.append((r["n"], r["model_mean"]))
            for t, ind in ob.target_indicators(obs_w, so, cfg).items():
                if t not in camp.targets:
                    continue
                n = res.targets[t].n
                for k in INDICATORS:
                    m[f"{wname}:{seg}/{t}:{k}"] = ind[k]
                    if n and ind[k] is not None and math.isfinite(ind[k]):
                        stats[t].setdefault(k, []).append((n, ind[k]))
        merged = ob.ObjectiveResult(config=cfg)
        for t in camp.targets:
            rs, ws = resid[t]
            if camp.pooling == "plain" and rs:
                m[f"{wname}:{t}:rmse"] = math.sqrt(sum(wt * x * x for x, wt in zip(rs, ws)) / sum(ws))
            elif pooled[t]:
                m[f"{wname}:{t}:rmse"] = sum(n * e for n, e in pooled[t]) / sum(n for n, _ in pooled[t])
            else:
                m[f"{wname}:{t}:rmse"] = math.nan
            m[f"{wname}:{t}:n"] = len(rs)
            for k, parts in stats[t].items():
                tot = sum(n for n, _ in parts)
                if tot:
                    m[f"{wname}:{t}:{k}"] = sum(n * x for n, x in parts) / tot
            if rs:
                sigma = math.sqrt(sum(wt * x * x for x, wt in zip(rs, ws)) / sum(ws))
                merged.targets[t] = ob.TargetScore(target=t, status=ob.SCORED, value=sigma, n=len(rs))
        try:
            m[f"{wname}:scalar"] = ob.scalarise(merged)
        except ValueError:
            m[f"{wname}:scalar"] = math.nan
    # chl-a viability: the segments' fit-window model means, weighted by n
    if chla_parts and sum(n for n, _ in chla_parts):
        chla = sum(n * x for n, x in chla_parts) / sum(n for n, _ in chla_parts)
    else:
        vals = [v for so in result.segments.values()
                for t, v in so.series.get("chlorophyll_a_ug_l", {}).items() if camp.fit[0] <= t <= camp.fit[1]]
        chla = sum(vals) / len(vals) if vals else math.nan
    m["fit:chla_surface_mean"] = chla
    # dominance: the largest mean share of one alga in any segment
    shares = []
    for seg in result.segments:
        so = screening.run_outputs(result, [], None, segment=seg)
        if isinstance(so.get("budget:dominant_share"), (int, float)):
            shares.append((so["budget:dominant_share"], so.get("budget:dominant_alga"), seg))
    if shares:
        top = max(shares, key=lambda x: x[0] if math.isfinite(x[0]) else -1)
        m["budget:dominant_share"] = top[0]
        out["dominant_alga"] = f"{top[2]}/{top[1]}"
    # the lake's budget
    lake = lake_budget(result.budget)
    out["budget"] = evaldb.budget_rows(lake)
    for seg, b in ((result.budget or {}).get("segments") or {}).items():
        for nut in ("P", "N"):
            x = b.get(nut) or {}
            for k in ("rk_residual_kg", "created_kg"):
                if x.get(k) is not None:
                    out["budget"][f"{seg}/{nut}:{k}"] = x[k]
    p = lake.get("P") or {}
    frac = p.get("created_kg", 0.0) / p["load_kg"] if p.get("load_kg") else None
    m["created_p_frac"] = frac if frac is not None else math.nan
    n_ = lake.get("N") or {}
    if n_.get("load_kg"):
        m["created_n_frac"] = n_.get("created_kg", 0.0) / n_["load_kg"]
    for nut in ("P", "N"):
        for k in ("mb_drift", "retention"):
            if f"{nut}:{k}" in out["budget"]:
                m[f"{nut}:{k}" if k == "mb_drift" else f"budget:{nut}_retention"] = out["budget"][f"{nut}:{k}"]
    if camp.created_p_max is not None and frac is not None and frac > camp.created_p_max:
        out["violations"].append("created_p")
    collapsed = camp.viability_chla_min is not None and not (chla >= camp.viability_chla_min)
    m["collapsed"] = float(collapsed)
    if collapsed:
        out["violations"].append("collapsed")
    # ecological constraints in every segment; the worst counts
    out["constraints"] = {}
    bottom = observed_bottom_o2(observations)
    for c in camp.constraints:
        worst = (None, -math.inf, None)
        for seg, so in result.segments.items():
            value, g = constraint_value(camp, c, so, deep_o2(so), bottom)
            if g > worst[1]:
                worst = (value, g, seg)
        value, g, seg = worst
        if not math.isfinite(g):
            value, g = None, 0.0
        out["constraints"][c.name] = {"value": value, "g": g, "holds": g <= 0.0, "mode": c.mode, "segment": seg}
        m[f"constraint:{c.name}"] = value if value is not None else math.nan
        m[f"constraint:{c.name}:holds"] = float(g <= 0.0)
        if g > 0.0 and c.hard:
            out["violations"].append(f"constraint:{c.name}")
    return out


def segment_obs(observations, sites) -> list:
    """The observations of ``sites`` for one segment of a linked study, as
    segment-free rows (the sites table, not the block a file embeds them in,
    says where they belong): a series a linked file carries in several
    segments' blocks (e.g. both sides of a stratified pair) is kept once;
    repeated rows from one source (one block, or a HERTTA table) are kept
    as before."""
    from dataclasses import replace
    out, first_from = [], {}
    for o in observations:
        if o.site not in sites:
            continue
        k = (o.site, o.target, o.layer, o.depth, o.date, o.value)
        if first_from.setdefault(k, o.segment) != o.segment:
            continue                       # the same sample from another segment's block
        out.append(o if o.segment is None else replace(o, segment=None))
    return out


#: Packet R3.1: the indicators added per target and window (besides rmse, n, bias).
INDICATORS = ("nse", "kge", "r", "pbias", "mae")


def deep_o2(seg) -> Dict[datetime, float]:
    """Daily deep-water O2 (mg/L): the hypolimnion's while stratified, the
    whole column's while mixed."""
    out = dict(seg.series.get("oxygen_mg_l", {}))
    out.update(seg.hypolimnion.get("oxygen_mg_l", {}))
    return out


def observed_bottom_o2(observations) -> Dict[int, float]:
    """Year -> the minimum of the observed near-bottom O2: on each sampling
    day the deepest usable sample labelled hypolimnion or deep."""
    deepest: Dict[datetime, Tuple[float, float]] = {}
    for o in observations:
        if o.target != "O2" or not o.usable or o.layer not in ("hypo", "deep"):
            continue
        d = o.depth if o.depth is not None else 0.0
        if o.date not in deepest or d > deepest[o.date][0]:
            deepest[o.date] = (d, o.value)
    out: Dict[int, float] = {}
    for t, (_, v) in deepest.items():
        out[t.year] = min(v, out.get(t.year, math.inf))
    return out


def _in(t: datetime, window, months) -> bool:
    return window[0] <= t <= window[1] and (months is None or t.month in months)


def constraint_value(camp: Campaign, c, seg, deep: Dict[datetime, float],
                     bottom: Dict[int, float]) -> Tuple[Optional[float], float]:
    """(value, g) of one constraint on one run: the number it states (a
    share, an annual mean biomass, days, mg/L, the fraction of years with
    the chl-a peak in the months) and its violation scaled by the limit
    (g <= 0 holds). A constraint with nothing to check (e.g. no year with
    observed depletion) holds with value None."""
    from .spec import CONSTRAINT_SEASONS
    window = camp.constraint_window(c)
    months = CONSTRAINT_SEASONS[c.season]
    bio = (seg.extras or {}).get("biomass") or {}
    v = c.value
    if c.kind in ("share_max", "share_min"):
        days = sorted({t for nm in c.group_members for t in bio.get(nm, {}) if _in(t, window, months)})
        shares: Dict[str, float] = {}
        n = 0
        for t in days:
            total = sum(bio.get(nm, {}).get(t, 0.0) for nm in c.group_members)
            if total <= 0:
                continue
            n += 1
            if c.taxon:
                shares["taxon"] = shares.get("taxon", 0.0) + sum(bio.get(nm, {}).get(t, 0.0)
                                                                 for nm in c.members) / total
            else:
                for nm in c.group_members:
                    shares[nm] = shares.get(nm, 0.0) + bio.get(nm, {}).get(t, 0.0) / total
        if not n:
            return (None, 0.0) if c.kind == "share_max" else (0.0, 1.0)
        share = max(shares.values()) / n
        if c.kind == "share_max":
            return share, (share - v) / v
        return share, (v - share) / v if v > 0 else -1.0
    if c.kind in ("biomass_min", "biomass_max"):
        by_year: Dict[int, List[float]] = {}
        days = sorted({t for nm in c.members for t in bio.get(nm, {}) if _in(t, window, months)})
        for t in days:
            by_year.setdefault(t.year, []).append(sum(bio.get(nm, {}).get(t, 0.0) for nm in c.members))
        if not by_year:
            return None, 0.0
        means = [sum(x) / len(x) for x in by_year.values()]
        if c.kind == "biomass_min":
            low = min(means)
            return low, (v - low) / v if v > 0 else -1.0
        high = max(means)
        return high, (high - v) / v if v > 0 else (1.0 if high > 0 else -1.0)
    if c.kind in ("o2_hypo_days_below", "o2_hypo_min_max"):
        limit = c.threshold if c.kind == "o2_hypo_days_below" else v
        years = sorted({t.year for t in deep if _in(t, window, None)})
        if c.years == "observed":
            years = [y for y in years if y in bottom and bottom[y] < limit]
        if not years:
            return None, 0.0
        if c.kind == "o2_hypo_days_below":
            days = [sum(1 for t, x in deep.items() if t.year == y and _in(t, window, None) and x < limit)
                    for y in years]
            low = float(min(days))
            return low, (v - low) / v if v > 0 else -1.0
        mins = [min(x for t, x in deep.items() if t.year == y and _in(t, window, None)) for y in years]
        high = max(mins)
        return high, (high - v) / max(abs(v), 0.1)
    if c.kind == "chla_peak_month":
        chla = seg.series.get("chlorophyll_a_ug_l", {})
        grow = CONSTRAINT_SEASONS["growing"]
        peaks: Dict[int, Tuple[float, int]] = {}
        for t, x in chla.items():
            if _in(t, window, grow) and (t.year not in peaks or x > peaks[t.year][0]):
                peaks[t.year] = (x, t.month)
        if not peaks:
            return None, 0.0
        frac = sum(1 for _, mo in peaks.values() if mo in c.months) / len(peaks)
        return frac, 1.0 - frac
    raise ValueError(f"constraint kind {c.kind!r}")


def objectives_of(camp: Campaign, s: dict) -> List[float]:
    """The fit RMSE per target, then (NSGA-II, packet R3.2) the violation of
    each soft constraint that is an objective (0 while it holds)."""
    soft = camp.soft_objectives()
    if s["status"] != "ok":
        return [FAILED] * (len(objective_keys(camp)) + len(soft))
    out = []
    for key in objective_keys(camp):
        v = s["metrics"].get(key, math.nan)
        out.append(v if math.isfinite(v) else FAILED)
    for c in soft:
        g = (s.get("constraints") or {}).get(c.name, {}).get("g", 0.0)
        out.append(max(g, 0.0) if g is not None and math.isfinite(g) else FAILED)
    return out


def objective_keys(camp: Campaign) -> List[str]:
    """The metrics NSGA-II minimises: the fit RMSE per target or, for a
    linked study with ``segment_objectives``, per segment and target."""
    if camp.linked and camp.segment_objectives:
        return [f"fit:{seg}/{t}:rmse" for seg in camp.segment_sites for t in camp.targets]
    return [f"fit:{t}:rmse" for t in camp.targets]


def scalar_of(s: dict) -> float:
    if s["status"] != "ok":
        return FAILED
    v = s["metrics"].get("fit:scalar", math.nan)
    return v if math.isfinite(v) else FAILED


def constraint_of(camp: Campaign, s: dict) -> float:
    """pymoo G (feasible <= 0)."""
    if s["status"] != "ok":
        return 1.0
    g = -1.0
    frac = s["metrics"].get("created_p_frac")
    if camp.created_p_max is not None and frac is not None and math.isfinite(frac):
        g = max(g, frac - camp.created_p_max)
    if "collapsed" in s["violations"]:
        chla = s["metrics"].get("fit:chla_surface_mean", 0.0)
        g = max(g, (camp.viability_chla_min - (chla if math.isfinite(chla) else 0.0)) / camp.viability_chla_min)
    for c in camp.constraints:
        if c.hard:
            cg = (s.get("constraints") or {}).get(c.name, {}).get("g")
            if cg is not None and math.isfinite(cg) and cg > 0:
                g = max(g, cg)
    return g


def feasible(s: dict) -> bool:
    return s["status"] == "ok" and not s["violations"]


# ---------------------------------------------------------------------------
# Packet LM1: the least-squares residual vector
# ---------------------------------------------------------------------------

#: The identifiability report's runs per parameter (central differences).
LM_IDENT_RUNS = 2


def lm_sigma(camp: Campaign, start: dict) -> Tuple[Dict[str, float], List[str]]:
    """Each target's sigma -- the start run's fit RMSE, held fixed for the
    whole campaign -- and the keys of the start run's fit residuals (the
    observations the vector is built on). ``objectives.normalised_residuals``
    divides by each run's own RMSE, so its sum of squares is the number of
    points at every vector: a fixed sigma is what makes ||r||^2 move."""
    if start["status"] != "ok":
        raise CampaignRefused(f"the run at the LM start failed: {start.get('reason')}")
    sigma = {}
    for t in camp.targets:
        v = start["metrics"].get(f"fit:{t}:rmse", math.nan)
        if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
            raise CampaignRefused(f"the run at the LM start scores no {t} in the fit window: nothing to fit "
                                  "it to (drop the target or change the fit window)")
        sigma[t] = float(v)
    keys = list((start.get("residuals") or {}).keys())
    if not keys:
        raise CampaignRefused("the run at the LM start has no fit residuals")
    return sigma, keys


def lm_vector(camp: Campaign, row: dict, sigma: Dict[str, float], keys: Sequence[str]) -> Optional[List[float]]:
    """The run's residuals in the order of ``keys``, each sqrt(point weight)
    x residual / sigma of its target x sqrt(the target's spec weight); None
    (a failed run: ||r||^2 = inf) when the run failed, breaks a constraint
    (the curation guards) or misses an observation the start run met."""
    if row["status"] != "ok" or row.get("violations"):
        return None
    res = row.get("residuals") or {}
    weights = camp.algorithm.get("weights") or {}
    out = []
    for k in keys:
        if k not in res:
            return None
        r, w = res[k]
        t = k.split("|", 1)[0]
        v = math.sqrt(w * weights.get(t, 1.0)) * r / sigma[t]
        if not math.isfinite(v):
            return None
        out.append(v)
    return out


# ---------------------------------------------------------------------------
# Running a batch
# ---------------------------------------------------------------------------

def _worker(args):
    from .. import evaluator as ev
    study, vector, kwargs = args
    return ev.evaluate(study, vector, **kwargs)


def _vd_summary(camp: Campaign) -> str:
    """Packet VD1: the summary.md words for a non-default vertical dispersion."""
    vd = getattr(camp, "vertical_dispersion", "aquatox")
    if vd == "aquatox":
        return ""
    from ..modes import vertical_dispersion_text
    unit = "" if isinstance(vd, str) else " m2/d"
    return f"; **vertical dispersion** {vertical_dispersion_text(vd)}{unit} (Corrected mode, VD1)"


def _eval_kwargs(camp: Campaign) -> dict:
    from .. import screening
    kw = dict(window=camp.run_window, outputs=OUTPUT_COLUMNS, extra=screening.budget_extra,
              time_limit=camp.time_limit, step=camp.step, mode=camp.mode, budget=True,
              layer1_solver=camp.layer1_solver, ice=camp.ice or None)
    if camp.spinup_years:
        kw["spinup_years"] = camp.spinup_years
    if getattr(camp, "vertical_dispersion", "aquatox") != "aquatox":     # packet VD1
        kw["vertical_dispersion"] = camp.vertical_dispersion
    if getattr(camp, "allow_unvalidated", None):      # packet TL1.1
        kw["allow_unvalidated"] = list(camp.allow_unvalidated)
    return kw


#: A run whose worker died is retried this many times in a fresh pool
#: before it is recorded as failed.
WORKER_RETRIES = 1
#: The reason a failed row starts with when its worker died (rows written
#: so before this rule are rerun on resume, ``Runner._load_done``).
WORKER_DIED = "worker:"


def lost_worker_row(r: dict) -> bool:
    """A failed row an earlier release wrote for a run its broken pool took
    down ("worker: BrokenProcessPool: ..."): not a result."""
    reason = str(r.get("reason") or "")
    return r.get("status") != "ok" and reason.startswith(WORKER_DIED) and "BrokenProcessPool" in reason


def run_batch(camp: Campaign, vectors: Sequence[Dict[str, float]], workers: int,
              on_result: Callable[[int, object], None], should_stop: Callable[[], bool],
              worker: Callable = None) -> None:
    """Evaluate in a spawn pool; ``on_result(i, Result)`` as each finishes.
    ``should_stop()`` is polled every few seconds: True kills the workers
    and raises ``Cancelled``.

    A worker that dies (killed, out of memory; the pool then breaks and
    every run still in it is lost) is not a failed run: nothing is recorded
    for the runs it took down. When the batch is being stopped they are left
    for the resume to run; otherwise they are run again (``WORKER_RETRIES``
    times), each in its own one-process pool so that a run whose worker keeps
    dying cannot take the others down with it, and only such a run is recorded
    as failed."""
    from .. import evaluator as ev
    worker = worker or _worker
    jobs = [(str(camp.study), ev.Vector(v), _eval_kwargs(camp)) for v in vectors]
    if not jobs:
        return
    if workers <= 1:
        for i, j in enumerate(jobs):
            if should_stop():
                raise Cancelled()
            on_result(i, worker(j))
        return
    lost = _run_pool(jobs, list(range(len(jobs))), workers, on_result, should_stop, worker)
    for attempt in range(WORKER_RETRIES):
        if not lost:
            return
        if should_stop():
            raise Cancelled()
        lost = _run_isolated(jobs, lost, workers, on_result, should_stop, worker)
    if lost and should_stop():
        raise Cancelled()
    for i in lost:
        on_result(i, ev.Result(status="failed", vector=jobs[i][1].values(), study=jobs[i][0],
                               reason=f"{WORKER_DIED} the worker died {WORKER_RETRIES + 1} times running it"))


def _run_isolated(jobs, indices, workers, on_result, should_stop, worker=None) -> List[int]:
    """Each of ``jobs[indices]`` in its own one-process spawn pool, at most
    ``workers`` at a time: a worker that dies takes down only its own run.
    Returns the indices whose worker died."""
    worker = worker or _worker
    from concurrent.futures.process import BrokenProcessPool
    ctx = multiprocessing.get_context("spawn")
    queue = list(indices)
    running = {}
    lost: List[int] = []
    try:
        while queue or running:
            while queue and len(running) < max(1, workers):
                i = queue.pop(0)
                pool = _futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx)
                running[pool.submit(worker, jobs[i])] = (i, pool)
            done, _ = _futures.wait(set(running), timeout=5.0, return_when=_futures.FIRST_COMPLETED)
            for f in done:
                i, pool = running.pop(f)
                try:
                    r = f.result()
                except BrokenProcessPool:
                    lost.append(i)
                    pool.shutdown(wait=False, cancel_futures=True)
                    continue
                except BaseException as exc:     # anything else from the pool: a failed run
                    from .. import evaluator as ev
                    r = ev.Result(status="failed", reason=f"pool: {type(exc).__name__}: {exc}",
                                  vector=jobs[i][1].values(), study=jobs[i][0])
                pool.shutdown(wait=True)
                on_result(i, r)
            if running and should_stop():
                raise Cancelled()
    except BaseException:
        for i, pool in running.values():
            for proc in list(getattr(pool, "_processes", {}).values()):
                try:
                    proc.kill()
                except Exception:
                    pass
            pool.shutdown(wait=False, cancel_futures=True)
        raise
    return sorted(lost)


def _run_pool(jobs, indices, workers, on_result, should_stop, worker=None) -> List[int]:
    """One spawn pool over ``jobs[indices]``; the indices whose worker died."""
    worker = worker or _worker
    from concurrent.futures.process import BrokenProcessPool
    ctx = multiprocessing.get_context("spawn")
    pool = _futures.ProcessPoolExecutor(max_workers=min(workers, len(indices)), mp_context=ctx)
    lost: List[int] = []
    try:
        futs = {pool.submit(worker, jobs[i]): i for i in indices}
        pending = set(futs)
        while pending:
            done, pending = _futures.wait(pending, timeout=5.0, return_when=_futures.FIRST_COMPLETED)
            for f in done:
                i = futs[f]
                try:
                    r = f.result()
                except BrokenProcessPool:
                    lost.append(i)               # not a result: rerun (or left for the resume)
                    continue
                except BaseException as exc:     # anything else from the pool: a failed run
                    from .. import evaluator as ev
                    r = ev.Result(status="failed", reason=f"pool: {type(exc).__name__}: {exc}",
                                  vector=jobs[i][1].values(), study=jobs[i][0])
                on_result(i, r)
            if pending and should_stop():
                raise Cancelled()
    except BaseException:
        for proc in list(getattr(pool, "_processes", {}).values()):
            try:
                proc.kill()
            except Exception:
                pass
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return sorted(lost)


# ---------------------------------------------------------------------------
# The campaign
# ---------------------------------------------------------------------------

def _git(args, cwd) -> str:
    try:
        return subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def code_info() -> dict:
    here = Path(__file__).resolve().parents[2]
    # a staged copy without .git (a batch job) gets them from the environment
    return {"path": str(here),
            "commit": _git(["rev-parse", "HEAD"], here) or os.environ.get("AQUATOX_CODE_COMMIT", ""),
            "describe": _git(["describe", "--always", "--dirty", "--tags"], here)
            or os.environ.get("AQUATOX_CODE_DESCRIBE", ""),
            "release": _git(["describe", "--tags", "--exact-match"], here) or None}


def versions() -> dict:
    import importlib.metadata as md
    out = {"python": sys.version.split()[0]}
    for n in ("numpy", "pandas", "pymoo", "SALib", "scipy"):
        try:
            out[n] = md.version(n)
        except md.PackageNotFoundError:
            out[n] = None
    return out


class Runner:
    """One campaign in ``out_dir``."""

    def __init__(self, camp: Campaign, out_dir: Path, *, campaign_id: str, user: str,
                 db_path: Optional[Path] = None, workers: Optional[int] = None,
                 should_stop: Callable[[], bool] = lambda: False, log=print, study_name: str = "",
                 may_start_generation: Callable[[int], bool] = lambda gen: True):
        self.camp, self.out, self.id, self.user = camp, Path(out_dir), campaign_id, user
        self.workers = min(workers or camp.workers, camp.workers)
        self.should_stop, self.log = should_stop, log
        # packet RO1: polled before each pymoo generation is asked (False ->
        # Paused); the service never pauses
        self.may_start_generation = may_start_generation
        self.db_path = db_path
        self.study_name = study_name or Path(camp.study).name
        self.jsonl = self.out / "evaluations.jsonl"
        self.done: Dict[Tuple[int, int], dict] = {}
        self.observations = read_observations(camp.observations, camp.study)
        self.t0 = time.time()
        self.db = None
        self.db_campaign = None
        self.counts = {"ok": 0, "feasible": 0, "failed": 0, "reused": 0}

    # -- bookkeeping -------------------------------------------------------
    def _load_done(self) -> None:
        if not self.jsonl.exists():
            return
        for line in self.jsonl.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                     # a line cut by a kill
            if lost_worker_row(r):
                # written by an earlier release when a pool broke under it
                # (e.g. the job was cancelled): not a result, run it again
                self.done.pop((r["generation"], r["index"]), None)
                continue
            self.done[(r["generation"], r["index"])] = r

    def _record(self, gen: int, idx: int, u: Sequence[float], x: Sequence[float], s: dict) -> dict:
        r = {"generation": gen, "index": idx, "u": list(u), "x": list(x), **s,
             "finished": datetime.now().isoformat(timespec="seconds")}
        with open(self.jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(r, default=_json_default) + "\n")
        self.done[(gen, idx)] = r
        self._to_db([r])
        self.counts["ok" if s["status"] == "ok" else "failed"] += 1
        self.counts["feasible"] += int(feasible(s))
        return r

    def _to_db(self, rows: Sequence[dict]) -> None:
        if self.db is None:
            return
        out = []
        for r in rows:
            # a run that breaks a constraint keeps status ok and says so in
            # its metrics, as CAL1-close C3 (evaldb's "infeasible" is a
            # vector never run)
            metrics = {k: v for k, v in r["metrics"].items() if isinstance(v, (int, float))}
            for v in r.get("violations") or ():
                metrics[f"violates:{v}"] = 1.0
            out.append({"generation": r["generation"], "index": r["index"], "status": r["status"],
                        "error": r.get("reason", ""), "seconds": r.get("seconds"),
                        "params": dict(zip([p.name for p in self.camp.parameters], r["x"])),
                        "metrics": metrics,
                        "budget": r.get("budget") or {}})
        self.db.add_evaluations(self.db_campaign, out, study=self.db_study)

    def _progress(self, phase: str, **extra) -> None:
        ok = [r for r in self.done.values() if r["status"] == "ok"]
        secs = sorted(r["seconds"] for r in ok if r.get("seconds"))
        p = {"campaign": self.id, "user": self.user, "algorithm": self.camp.algorithm["name"], "phase": phase,
             "evaluations_done": len(self.done), "evaluations_planned": self.camp.evaluations_planned(),
             "ok": len(ok), "feasible": sum(1 for r in self.done.values() if feasible(r)),
             "failed": sum(1 for r in self.done.values() if r["status"] != "ok"),
             "median_seconds_per_evaluation": secs[len(secs) // 2] if secs else None,
             "wall_seconds": round(time.time() - self.t0, 1), "workers": self.workers,
             "updated": datetime.now().isoformat(timespec="seconds"), **extra}
        _atomic_write(self.out / "progress.json", json.dumps(p, indent=1))

    def _check_baseline(self, base: dict) -> Optional[str]:
        """Why the campaign is refused after its baseline run, or None."""
        camp = self.camp
        if base["status"] != "ok":
            return f"the baseline run failed: {base.get('reason')}"
        frac = base["metrics"].get("created_p_frac")
        if camp.created_p_max is not None and frac is not None and frac > camp.created_p_max:
            return (f"the baseline creates P: {100 * frac:.2f} % of the external P load (limit "
                    f"{100 * camp.created_p_max:g} %). Curation first (aquatox-soundness-check); the "
                    "calibration would only move the error around.")
        return None

    def evaluate(self, gen: int, units: Sequence[Sequence[float]], start_index: int = 0) -> List[dict]:
        """The scored runs of these unit vectors (reusing finished ones).
        The baseline (generation -1) rides along with the first batch, so it
        costs no wave of its own; when it finishes and the campaign must be
        refused, the batch is stopped and ``CampaignRefused`` raised."""
        camp = self.camp
        xs = [[p.value(u) for p, u in zip(camp.parameters, uv)] for uv in units]
        out: List[Optional[dict]] = [None] * len(units)
        items = []                                   # (slot in out or None, gen, idx, u, x)
        for i, (uv, x) in enumerate(zip(units, xs)):
            r = self.done.get((gen, start_index + i))
            if r is not None and _same(r["x"], x):
                out[i] = r
                self.counts["reused"] += 1
            else:
                items.append((i, gen, start_index + i, list(uv), x))
        base_x = camp.baseline_values()
        base = self.done.get((-1, 0))
        twins: List[tuple] = []          # design points that are the baseline itself (NSGA-II/DE's X0)
        if base is not None:
            why = self._check_baseline(base)
            if why:
                raise CampaignRefused(why)
        else:
            twins = [it for it in items if _same(it[4], base_x)]
            items = [it for it in items if not _same(it[4], base_x)]
            items.insert(0, (None, -1, 0, [p.unit(p.baseline) for p in camp.parameters], base_x))
        refusal: Dict[str, str] = {}
        if items:
            def on_result(j, result):
                slot, g, idx, uv, x = items[j]
                s = score(camp, result, self.observations)
                r = self._record(g, idx, uv, x, s)
                if slot is not None:
                    out[slot] = r
                else:
                    why = self._check_baseline(r)
                    if why:
                        refusal["why"] = why
                    for tslot, tg, tidx, tuv, tx in twins:   # the same run, booked under its design index
                        out[tslot] = self._record(tg, tidx, tuv, tx, {k: v for k, v in r.items() if k in s})
                self._progress("running", generation=gen)

            def stop() -> bool:
                return bool(refusal) or self.should_stop()
            try:
                run_batch(camp, [camp.vector(it[4]) for it in items], self.workers, on_result, stop)
            except Cancelled:
                if refusal:
                    raise CampaignRefused(refusal["why"]) from None
                raise
            if refusal:
                raise CampaignRefused(refusal["why"])
        return out  # type: ignore[return-value]

    # -- the run -----------------------------------------------------------
    def run(self) -> dict:
        from .. import evaldb
        camp = self.camp
        self.out.mkdir(parents=True, exist_ok=True)
        self._load_done()
        manifest_path = self.out / "manifest.json"
        if not manifest_path.exists():
            manifest = {"campaign": self.id, "user": self.user, "spec": camp.raw,
                        "spec_sha256": __import__("hashlib").sha256(
                            json.dumps(camp.raw, sort_keys=True).encode()).hexdigest(),
                        "study": str(camp.study), "study_name": self.study_name, "study_sha256": _sha256(camp.study),
                        "observations": camp.observations,
                        "observations_sha256": _sha256(Path(camp.observations))
                        if camp.observations != "embedded" else None,
                        "parameters": [p.record() for p in camp.parameters],
                        "run_window": [d.strftime("%Y-%m-%d") for d in camp.run_window],
                        "algorithm": camp.algorithm, "workers": self.workers,
                        "constraints": {"created_p_max": camp.created_p_max,
                                        "viability_chla_min": camp.viability_chla_min},
                        "ecological_constraints": [c.record() for c in camp.constraints],
                        "sample_from_prior": camp.sample_from_prior,
                        "layer1_solver": camp.layer1_solver, "ice": camp.ice or None,
                        "vertical_dispersion": camp.vertical_dispersion,
                        "allow_unvalidated": list(camp.allow_unvalidated),
                        "code": code_info(), "versions": versions(), "host": socket.gethostname(),
                        "cpus_allowed": sorted(os.sched_getaffinity(0)),
                        "warnings": camp.warnings, "started": datetime.now().isoformat(timespec="seconds")}
            _atomic_write(manifest_path, json.dumps(manifest, indent=1, default=str))
        if self.db_path is not None:
            self.db = evaldb.EvalDB(self.db_path)
            settings = {"campaign": self.id, "user": self.user, "algorithm": camp.algorithm,
                        "layer1_solver": camp.layer1_solver,
                        "vertical_dispersion": camp.vertical_dispersion,
                        "allow_unvalidated": list(camp.allow_unvalidated),
                        "targets": camp.targets, "layers": camp.layers, "season": camp.season,
                        "fit": [d.strftime("%Y-%m-%d") for d in camp.fit],
                        "validation": [d.strftime("%Y-%m-%d") for d in camp.validation],
                        "parameters": [p.record() for p in camp.parameters],
                        "constraints": {"created_p_max": camp.created_p_max,
                                        "viability_chla_min": camp.viability_chla_min}}
            info = code_info()
            self.db_campaign = self.db.campaign(packet="R2-service", algorithm=camp.algorithm["name"],
                                                settings=settings, seed=camp.algorithm.get("seed"),
                                                code_commit=info["commit"], code_version=info["describe"],
                                                workers=self.workers, label=self.id, source=str(self.out))
            self.db.parameters(self.db_campaign, [
                {"key": p.name, "baseline": p.baseline, "hard_min": p.lower, "hard_max": p.upper,
                 "source": " ".join(p.keys)} for p in camp.parameters])
            # packet R4: a non-default layer-1 method is part of the study row's
            # mode, so its runs are never pooled with the explicit method's
            db_mode = camp.mode if camp.layer1_solver == "explicit" else f"{camp.mode}/layer1:{camp.layer1_solver}"
            if camp.ice:        # packet W1: likewise, never pooled with the temperature rule's runs
                from ..evaluator import ice_settings
                db_mode += f"/{ice_settings(camp.ice).describe()}"
            if camp.vertical_dispersion != "aquatox":     # packet VD1: likewise
                from ..modes import vertical_dispersion_text
                db_mode += f"/vertdisp:{vertical_dispersion_text(camp.vertical_dispersion)}"
            self.db_study = self.db.study(file=str(camp.study), sha256=_sha256(camp.study), model_mode=db_mode,
                                          window=camp.run_window, step=camp.step)
        name = camp.algorithm["name"]
        state = {"morris": self._morris, "lhs": self._lhs, "nsga2": self._pymoo, "de": self._pymoo,
                 "lm": self._lm}[name]()
        self._progress("summary")
        summary = write_summary(self, state)
        self._progress("done")
        if self.db is not None:
            self.db.close()
        return summary

    def _morris(self) -> dict:
        from SALib.sample import morris as sample_morris
        camp, a = self.camp, self.camp.algorithm
        problem = {"num_vars": len(camp.parameters), "names": [p.name for p in camp.parameters],
                   "bounds": [[0.0, 1.0]] * len(camp.parameters)}
        X = sample_morris.sample(problem, N=a["r"], num_levels=a["levels"], seed=a["seed"])
        units = [[float(v) for v in row] for row in X]
        self._progress("running", generation=0)
        rows = self.evaluate(0, units)
        return {"problem": problem, "X": units, "rows": rows}

    def _lhs(self) -> dict:
        camp, a = self.camp, self.camp.algorithm
        units = self._design(a["n"])
        self._progress("running", generation=0)
        return {"rows": self.evaluate(0, units)}

    def _design(self, n: int) -> List[List[float]]:
        """A Latin hypercube of ``n`` points in the unit cube; with
        ``sample_from_prior`` (packet R3.3) each coordinate is a stratified
        quantile of that parameter's prior, truncated to its bounds."""
        from ..sampling import latin_hypercube
        camp = self.camp
        units = latin_hypercube([(0.0, 1.0)] * len(camp.parameters), n, random.Random(camp.algorithm["seed"]))
        if camp.sample_from_prior:
            units = [[p.prior_unit(q) for p, q in zip(camp.parameters, row)] for row in units]
        return units

    def _pymoo(self) -> dict:
        import numpy as np
        from pymoo.core.evaluator import Evaluator
        from pymoo.problems.static import StaticProblem
        from pymoo.termination import get_termination
        camp, a = self.camp, self.camp.algorithm
        k = len(camp.parameters)
        multi = a["name"] == "nsga2"
        state_path = self.out / "state.pkl"
        if state_path.exists():
            with open(state_path, "rb") as f:
                st = pickle.load(f)
            algorithm = st["algorithm"]
            self.log(f"{self.id}: resuming after generation {st['generation']}")
        else:
            base_u = [p.unit(p.baseline) for p in camp.parameters]
            X0 = np.array([base_u] + self._design(a["pop_size"] - 1))
            box = _Box(k, len(objective_keys(camp)) + len(camp.soft_objectives()) if multi else 1)
            if multi:
                from pymoo.algorithms.moo.nsga2 import NSGA2
                algorithm = NSGA2(pop_size=a["pop_size"], sampling=X0, eliminate_duplicates=True)
            else:
                from pymoo.algorithms.soo.nonconvex.de import DE
                algorithm = DE(pop_size=a["pop_size"], sampling=X0, variant="DE/rand/1/bin", CR=a["CR"], F=a["F"])
            algorithm.setup(box, termination=get_termination("n_gen", a["generations"]), seed=a["seed"],
                            verbose=False)
            st = {"algorithm": algorithm, "generation": -1, "history": []}
        while algorithm.has_next():
            gen = st["generation"] + 1
            if not self.may_start_generation(gen):
                self._progress("paused", generation=gen)
                raise Paused(gen)
            self._progress("running", generation=gen)
            off = algorithm.ask()
            units = [[float(min(max(v, 0.0), 1.0)) for v in x] for x in off.get("X")]
            rows = self.evaluate(gen, units)
            if multi:
                F = np.array([objectives_of(camp, r) for r in rows])
            else:
                F = np.array([[scalar_of(r)] for r in rows])
            G = np.array([[constraint_of(camp, r)] for r in rows])
            Evaluator().eval(StaticProblem(algorithm.problem, F=F, G=G), off)
            algorithm.tell(infills=off)
            st["generation"] = gen
            st["history"].append({"generation": gen, "feasible": sum(1 for r in rows if feasible(r)),
                                  "best": [float(v) for v in F.min(axis=0)],
                                  "time": datetime.now().isoformat(timespec="seconds")})
            tmp = state_path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump(st, f)
            os.replace(tmp, state_path)
        return st

    # -- packet LM1: local least squares ------------------------------------
    def _lm(self) -> dict:
        """Regularised Levenberg-Marquardt from ``camp.lm_start`` (``lm.solve``)
        and the identifiability report at its solution. Every batch call of
        the algorithm is one generation of ``evaluate`` (the worker pool,
        ``evaluations.jsonl``); the rounds go to ``state.pkl`` as each ends,
        so a rerun replays them and continues (a chained Slurm job)."""
        from . import lm
        camp, a = self.camp, self.camp.algorithm
        ps = camp.parameters
        names = [p.name for p in ps]
        lower = [p.theta(p.lower) for p in ps]
        upper = [p.theta(p.upper) for p in ps]
        theta0 = [p.theta(v) for p, v in zip(ps, camp.lm_start)]
        n = len(ps)
        extra_baseline = 0 if _same(camp.lm_start, camp.baseline_values()) else 1
        settings = lm.Settings(mu=a["mu"], fd_step=a["fd_step"], central=a["central"],
                               lambdas=tuple(a["lambdas"]), max_iterations=a["max_iterations"],
                               ftol=a["ftol"], xtol=a["xtol"],
                               max_evaluations=a["evaluations"] - extra_baseline - LM_IDENT_RUNS * n)
        state_path = self.out / "state.pkl"
        st = {"rounds": [], "ident_rounds": [], "sigma": None, "keys": None, "history": []}
        if state_path.exists():
            with open(state_path, "rb") as f:
                st = pickle.load(f)
            self.log(f"{self.id}: resuming LM after {len(st['rounds'])} + {len(st['ident_rounds'])} rounds")

        def save() -> None:
            tmp = state_path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump(st, f)
            os.replace(tmp, state_path)

        def batch(phase: str, first_gen: int):
            calls = [0]

            def f(points):
                gen = first_gen + calls[0]
                calls[0] += 1
                if not self.may_start_generation(gen):
                    self._progress("paused", generation=gen)
                    raise Paused(gen)
                self._progress("running", generation=gen, lm_phase=phase)
                units = [[p.unit(p.from_theta(t)) for p, t in zip(ps, th)] for th in points]
                rows = self.evaluate(gen, units)
                if st["sigma"] is None:
                    # the first point of the first round is the start
                    st["sigma"], st["keys"] = lm_sigma(camp, rows[0])
                return [lm_vector(camp, r, st["sigma"], st["keys"]) for r in rows]
            return f

        def on_round(key):
            def cb(k, rec, done):
                st[key] = list(done)
                st["history"].append({"phase": key, "round": k, "kind": rec["kind"], "runs": len(rec["points"]),
                                      "failed": sum(1 for r in rec["results"] if r is None),
                                      "time": datetime.now().isoformat(timespec="seconds")})
                save()
            return cb

        cached = len(st["rounds"])
        res = lm.solve(batch("lm", cached), theta0, lower, upper, settings, rounds=st["rounds"],
                       on_round=on_round("rounds"), log=lambda msg: self.log(f"{self.id}: {msg}"))
        # the solve may have replayed only: number the report's rounds after all of its rounds
        first = len(st["rounds"]) + len(st["ident_rounds"])
        ident = lm.identifiability(batch("identifiability", first), res.theta, lower, upper, names,
                                   mu=a["mu"], step=settings.ident_step, rounds=st["ident_rounds"],
                                   on_round=on_round("ident_rounds"))
        self.log(f"{self.id}: LM stopped ({res.stop_reason}) after {len(res.iterations)} iterations, "
                 f"||R||^2 {res.start_cost:.6g} -> {res.cost:.6g}; {res.runs} + {ident.runs} runs")
        st["result"], st["identifiability"] = res, ident
        st["start_x"] = [p.from_theta(t) for p, t in zip(ps, res.theta0)]
        st["solution_x"] = [p.from_theta(t) for p, t in zip(ps, res.theta)]
        save()
        return st


class CampaignRefused(Exception):
    """The campaign cannot run as specified (e.g. the baseline creates P)."""


try:
    from pymoo.core.problem import Problem as _PymooProblem
except ImportError:                       # pragma: no cover - pymoo is in venv-calib
    _PymooProblem = object


class _Box(_PymooProblem):
    def __init__(self, n_var, n_obj):
        import numpy as np
        super().__init__(n_var=n_var, n_obj=n_obj, n_ieq_constr=1, xl=np.zeros(n_var), xu=np.ones(n_var))


# ---------------------------------------------------------------------------
# Summary and solutions
# ---------------------------------------------------------------------------

def _dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def pareto(camp: Campaign, rows: Sequence[dict]) -> List[dict]:
    cand = [r for r in rows if feasible(r) and all(v < FAILED for v in objectives_of(camp, r))]
    return [r for r in cand if not any(_dominates(objectives_of(camp, o), objectives_of(camp, r)) for o in cand)]


def _fmt(v, digits=4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return str(v)


def reported(runner: Runner, state: dict) -> List[Tuple[str, dict]]:
    """(why, row) of the solutions a campaign reports (and writes back)."""
    camp = runner.camp
    rows = [r for r in runner.done.values() if r["generation"] >= 0]
    name = camp.algorithm["name"]
    out: List[Tuple[str, dict]] = []
    if name == "morris":
        return out
    if name == "lm":
        start = _row_at(runner, state.get("start_x"))
        sol = _row_at(runner, state.get("solution_x"))
        if start is not None and not _same(start["x"], camp.baseline_values()):
            out.append((f"LM start ({camp.lm_start_source})", start))
        if sol is not None:
            out.append((f"LM solution ({state['result'].stop_reason})", sol))
    elif name == "nsga2":
        front = pareto(camp, rows)
        for i, t in enumerate(objective_keys(camp)):
            if front:
                best = min(front, key=lambda r: objectives_of(camp, r)[i])
                out.append((f"best {t.replace(':rmse', '')}", best))
        if front:
            base = runner.done[(-1, 0)]
            ref = [v if v < FAILED else 1.0 for v in objectives_of(camp, base)]
            nt = len(objective_keys(camp))
            bal = min(front, key=lambda r: max(o / b for o, b in zip(objectives_of(camp, r)[:nt], ref[:nt])))
            out.append(("balanced (smallest worst ratio to the baseline)", bal))
    else:
        ok = sorted([r for r in rows if feasible(r)], key=scalar_of)
        for i, r in enumerate(ok[: 1 if name == "de" else 5]):
            out.append((f"best fit:scalar #{i + 1}", r))
    seen, unique = set(), []
    for why, r in out:
        key = (r["generation"], r["index"])
        if key in seen:
            unique = [(w + "; " + why if (x["generation"], x["index"]) == key else w, x) for w, x in unique]
            continue
        seen.add(key)
        unique.append((why, r))
    return unique


def _row_at(runner: Runner, x: Optional[Sequence[float]]) -> Optional[dict]:
    """The first finished run at parameter values ``x`` (LM: the start and
    the solution are runs of its rounds)."""
    if x is None:
        return None
    for key in sorted(runner.done):
        r = runner.done[key]
        if key[0] >= 0 and _same(r["x"], x):
            return r
    return None


def write_solution(camp: Campaign, x: Sequence[float], path: Path, note: str) -> List[str]:
    """The study with ``x`` written in (scenario_writer); returns the keys
    that could not be written back."""
    from .. import evaluator as ev
    from .. import scenario_writer as sw
    from ..core import Simulation
    vec = camp.vector(x)
    if camp.linked:
        # Not written into a linked study yet: its organisms' values sit in
        # the template and in every segment block. The vector is kept.
        path.parent.mkdir(parents=True, exist_ok=True)
        (path.with_suffix(".json")).write_text(json.dumps(
            {"note": note, "vector": vec, "written": {}, "not_written": sorted(vec),
             "why": "write-back into a linked study is not implemented; apply the vector with "
                    "aquatox.evaluator.apply_vector"}, indent=1))
        return sorted(vec)
    sim = Simulation.from_parsed(*Simulation.parse_scenario(str(camp.study)))
    changes: Dict[str, float] = {}
    diag: Dict[str, float] = {}
    skipped: List[str] = []
    for key, v in vec.items():
        fam = key.split(":", 1)[0]
        if fam == "group":
            _, g, fld = key.split(":")
            from ..state import Plant
            for sv in ev.groups(sim.state_vars).get(g, []):
                changes[f"{'plant' if isinstance(sv, Plant) else 'animal'}:{sv.params.name}:{fld}"] = \
                    getattr(sv.params, fld) * v
        elif fam == "init":
            target = key.split(":", 1)[1]
            for sv in ev.initial_members(sim.state_vars, target):
                changes[f"initial:{sv.name}:initial_cond"] = sv.value * v
        elif fam in ("plant", "animal", "chemical", "chemical_params", "remin"):
            changes[key] = v
        elif fam == "diagenesis":
            diag[key.split(":", 1)[1]] = v
        elif key.startswith("structural:fishing:"):
            changes[f"animal:{key.split(':', 2)[2]}:fishing_frac"] = v
        else:
            skipped.append(key)
    text = Path(camp.study).read_bytes().decode("latin-1")
    text = sw.apply_changes(text, changes)
    if diag:
        text = sw.set_diagenesis(text, diag)
    path.write_bytes(sw.windows_study_text(text).encode("latin-1"))   # P2 addendum 3: no dot dates
    (path.with_suffix(".json")).write_text(json.dumps({"note": note, "vector": vec, "written": changes,
                                                        "diagenesis": diag, "not_written": skipped}, indent=1))
    return skipped


def write_summary(runner: Runner, state: dict) -> dict:
    camp = runner.camp
    rows = sorted(runner.done.values(), key=lambda r: (r["generation"], r["index"]))
    base = runner.done[(-1, 0)]
    ok = [r for r in rows if r["status"] == "ok"]
    secs = sorted(r["seconds"] for r in ok if r.get("seconds"))
    wall = time.time() - runner.t0
    try:
        manifest = json.loads((runner.out / "manifest.json").read_text())
        started = datetime.fromisoformat(manifest["started"])
        wall = (datetime.now() - started).total_seconds()
    except Exception:
        manifest = {}
    L: List[str] = []
    L.append(f"# Calibration campaign {runner.id}")
    L.append("")
    L.append(f"- **User** {runner.user}; **lake** {camp.lake}; **algorithm** {camp.algorithm['name']} "
             f"(seed {camp.algorithm.get('seed')}); **mode** {camp.mode}; **layer-1 solver** {camp.layer1_solver}"
             + _vd_summary(camp))
    L.append(f"- **Study** {runner.study_name} (sha256 {_sha256(camp.study)[:12]}...), run "
             f"{camp.run_window[0]:%Y-%m-%d} .. {camp.run_window[1]:%Y-%m-%d}")
    L.append(f"- **Fit window** {camp.fit[0]:%Y-%m-%d} .. {camp.fit[1]:%Y-%m-%d}; **validation window** "
             f"{camp.validation[0]:%Y-%m-%d} .. {camp.validation[1]:%Y-%m-%d}; targets {', '.join(camp.targets)} "
             f"({camp.layers}, {camp.season})")
    L.append(f"- **Constraints** created P <= "
             f"{'OFF' if camp.created_p_max is None else f'{100 * camp.created_p_max:g} % of the P load'}; "
             f"collapsed lake if fit surface chl-a mean < "
             f"{'OFF' if camp.viability_chla_min is None else f'{camp.viability_chla_min:g} ug/L'}")
    L.append(f"- **Evaluations** {len(rows)} ({len(ok)} ok, {sum(1 for r in rows if feasible(r))} feasible, "
             f"{len(rows) - len(ok)} failed); **workers** {runner.workers}; **wall time** "
             f"{wall / 3600:.2f} h; **per evaluation** median {_fmt(secs[len(secs) // 2] / 60 if secs else None, 3)} min "
             f"(min {_fmt(secs[0] / 60 if secs else None, 3)}, max {_fmt(secs[-1] / 60 if secs else None, 3)})")
    code = manifest.get("code", {})
    L.append(f"- **Code** {code.get('release') or code.get('describe')} ({code.get('commit', '')[:10]}) at "
             f"{code.get('path')}")
    if camp.allow_unvalidated:          # packet TL1.1: never silently
        L.append(f"- **Unvalidated features allowed** {', '.join(camp.allow_unvalidated)}: implemented from "
                 f"the AQUATOX source but not validated against a Windows run (`[model] allow_unvalidated`)")
    for c in camp.constraints:
        L.append(f"- **Constraint** {c.describe()}" + (f" -- {c.note}" if c.note else ""))
    if camp.sample_from_prior:
        L.append("- **Sampling** the design / initial population drawn from the parameters' priors "
                 "(truncated to the bounds)")
    for w in camp.warnings:
        L.append(f"- Note: {w}")
    L.append("")
    L.append("In-sample (fit) scores steered the search; **validation scores are the out-of-sample check -- "
             "only they say anything about model skill.** RMSE on log values for TP and chl-a, plain for TN "
             "and O2; bias = model - observed (target units).")
    L.append("")
    L.append("## Parameters")
    L.append("")
    L.append("| name | keys | lower | upper | scale | sampling | file value |")
    L.append("|---|---|---:|---:|---|---|---:|")
    for p in camp.parameters:
        keys = ", ".join(p.keys) if len(p.keys) <= 3 else f"{', '.join(p.keys[:3])} (+{len(p.keys) - 3})"
        L.append(f"| {p.name} | {keys} | {p.lower:g} | {p.upper:g} | {p.scale} | {p.sampling} | {_fmt(p.baseline)} |")
    L.append("")
    name = camp.algorithm["name"]
    result = {"campaign": runner.id, "evaluations": len(rows), "ok": len(ok),
              "median_seconds_per_evaluation": secs[len(secs) // 2] if secs else None,
              "wall_seconds": wall, "allow_unvalidated": list(camp.allow_unvalidated)}
    if name == "morris":
        L += _morris_section(runner, state, result)
    sols = reported(runner, state)
    if sols or name != "morris":
        L.append("## Reported solutions")
        L.append("")
        hdr = ["solution", "why"] + [f"fit {t}" for t in camp.targets] + [f"val {t}" for t in camp.targets] + \
              ["created P %", "P drift", "N drift", "dominant alga (share)"]
        L.append("| " + " | ".join(hdr) + " |")
        L.append("|" + "---|" * len(hdr))
        (runner.out / "solutions").mkdir(exist_ok=True)
        written = []
        for i, (why, r) in enumerate([("baseline (the file)", base)] + sols):
            sol = "baseline" if i == 0 else f"S{i}"
            L.append("| " + " | ".join([sol, why]
                                        + [_fmt(r["metrics"].get(f"fit:{t}:rmse")) for t in camp.targets]
                                        + [_fmt(r["metrics"].get(f"val:{t}:rmse")) for t in camp.targets]
                                        + [_fmt(100 * r["metrics"].get("created_p_frac", math.nan), 3),
                                           _fmt(r["metrics"].get("P:mb_drift"), 2),
                                           _fmt(r["metrics"].get("N:mb_drift"), 2),
                                           f"{r.get('dominant_alga') or '-'} "
                                           f"({_fmt(r['metrics'].get('budget:dominant_share'), 2)})"]) + " |")
            if i and _same(r["x"], camp.baseline_values()):
                L[-1] = L[-1].replace(f"| {sol} | {why} |", f"| {sol} | {why} (= the file's values) |")
            elif i:
                path = runner.out / "solutions" / f"{Path(runner.study_name).stem}_{runner.id}_{sol}.txt"
                skipped = write_solution(camp, r["x"], path, f"{runner.id} {sol}: {why}")
                written.append((sol, path.with_suffix(".json").name if camp.linked else path.name, skipped, r))
        L.append("")
        if written:
            L.append("Parameter values of the reported solutions:")
            L.append("")
            L.append("| solution | " + " | ".join(p.name for p in camp.parameters) + " | study file |")
            L.append("|---|" + "---:|" * len(camp.parameters) + "---|")
            for sol, fname, skipped, r in written:
                L.append(f"| {sol} | " + " | ".join(_fmt(v) for v in r["x"]) + f" | solutions/{fname} |")
            L.append("")
            notes = {k for _, _, sk, _ in written for k in sk}
            if notes:
                L.append(f"Not written back (no writer for these keys; set them by hand in Windows): "
                         f"{', '.join(sorted(notes))}.")
                L.append("")
            for sol, _, _, r in written:
                share = r["metrics"].get("budget:dominant_share", 0.0)
                if isinstance(share, float) and share > 0.9:
                    L.append(f"- {sol}: one alga ({r.get('dominant_alga')}) holds {100 * share:.0f} % of the "
                             "phytoplankton -- check against the observed community before choosing it.")
            L.append("")
        if name == "nsga2":
            front = pareto(camp, [r for r in rows if r["generation"] >= 0])
            L.append(f"## Pareto set (feasible, non-dominated on the fit RMSEs): {len(front)} members")
            L.append("")
            L.append("| gen.idx | " + " | ".join(f"fit {t}" for t in camp.targets) + " | "
                     + " | ".join(f"val {t}" for t in camp.targets) + " | " +
                     " | ".join(p.name for p in camp.parameters) + " |")
            L.append("|---|" + "---:|" * (2 * len(camp.targets) + len(camp.parameters)))
            for r in sorted(front, key=lambda r: objectives_of(camp, r))[:60]:
                L.append(f"| {r['generation']}.{r['index']} | "
                         + " | ".join(_fmt(r["metrics"].get(f"fit:{t}:rmse")) for t in camp.targets) + " | "
                         + " | ".join(_fmt(r["metrics"].get(f"val:{t}:rmse")) for t in camp.targets) + " | "
                         + " | ".join(_fmt(v) for v in r["x"]) + " |")
            if len(front) > 60:
                L.append(f"\n({len(front) - 60} more in evaluations.jsonl)")
            L.append("")
            result["pareto_size"] = len(front)
        result["solutions"] = [{"why": w, "generation": r["generation"], "index": r["index"]} for w, r in sols]
    shown = [("baseline", base)] + [(f"S{i}", r) for i, (_, r) in enumerate(sols, 1)]
    if name == "lm":
        L += _lm_section(runner, state, result, sols)
    L += _indicator_section(camp, shown)
    L += _constraint_section(camp, shown)
    L += _deep_o2_section(camp, shown)
    fails = {}
    for r in rows:
        if r["status"] != "ok":
            fails[r.get("reason", "")[:120]] = fails.get(r.get("reason", "")[:120], 0) + 1
    if fails:
        L.append("## Failed runs")
        L.append("")
        for why, n in sorted(fails.items(), key=lambda kv: -kv[1]):
            L.append(f"- {n} x {why}")
        L.append("")
    L.append("Files: `manifest.json` (spec, code, versions), `evaluations.jsonl` (every run), `progress.json`, "
             f"`solutions/`; database `evaldb/{camp.lake}.sqlite` (campaign label {runner.id}).")
    _atomic_write(runner.out / "summary.md", "\n".join(L) + "\n")
    _atomic_write(runner.out / "result.json", json.dumps(result, indent=1, default=_json_default))
    return result


def _lm_section(runner: Runner, state: dict, result: dict, sols: Sequence[Tuple[str, dict]]) -> List[str]:
    """Packet LM1: the iterations, start vs solution, the identifiability
    report, the solution's vector file and the PP-figures."""
    from .lm import RETURNED_TO_PRIOR, Settings, combination
    camp, a = runner.camp, runner.camp.algorithm
    res, ident = state["result"], state["identifiability"]
    names = [p.name for p in camp.parameters]
    L = ["## Local least squares (Levenberg-Marquardt)", ""]
    L.append(f"- **Start** {camp.lm_start_source}; **mu** {a['mu']:g}; **fd_step** {a['fd_step']:g} x prior "
             f"width ({'central' if a['central'] else 'forward'} differences); **lambdas** {len(a['lambdas'])} "
             f"({min(a['lambdas']):.3g} .. {max(a['lambdas']):.3g})")
    L.append(f"- **Stopped** {res.stop_reason} after {len(res.iterations)} iterations; ||R||^2 "
             f"{res.start_cost:.6g} -> {res.cost:.6g} (data part {res.data_cost:.6g}, "
             f"{len(state['keys'])} residuals); runs: {res.runs} LM + {ident.runs} identifiability")
    L.append("- **Residuals** the fit window's, each target's divided by a fixed sigma, its RMSE at the start "
             "(" + ", ".join(f"{t} {_fmt(v)}" for t, v in state["sigma"].items()) + ")"
             + (", weights " + ", ".join(f"{t} {w:g}" for t, w in a["weights"].items()) if a["weights"] else "")
             + "; so ||R||^2 at the start is the number of residuals (x weights). Coordinates: theta = log of "
             "the value for a positive lower bound, else the value; prior width s = half the bounds' theta range.")
    L.append("")
    L.append("| iteration | ||R||^2 before | after | lambda | accepted | step (theta) | runs so far | frozen |")
    L.append("|---:|---:|---:|---:|---|---:|---:|---|")
    for it in res.iterations:
        L.append(f"| {it.iteration} | {it.cost_before:.6g} | {it.cost:.6g} | "
                 f"{'-' if it.lam is None else f'{it.lam:.3g}'} | {'yes' if it.accepted else 'no'} | "
                 f"{it.step_norm:.3g} | {it.runs} | {', '.join(names[i] for i in it.frozen) or '-'} |")
    L.append("")
    s = [(p.theta(p.upper) - p.theta(p.lower)) / 2 for p in camp.parameters]
    L.append("| parameter | start | solution | change / prior width | sensitivity | posterior sd / prior width "
             "| verdict |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    for i, p in enumerate(camp.parameters):
        L.append(f"| {p.name} | {_fmt(state['start_x'][i])} | {_fmt(state['solution_x'][i])} | "
                 f"{(res.theta[i] - res.theta0[i]) / s[i]:+.3f} | {_fmt(ident.sensitivity[i], 3)} | "
                 f"{_fmt(ident.ratio[i], 3)} | {ident.verdict[i]} |")
    L.append("")
    L.append(f"**Identifiability** at the solution (central differences, step {Settings().ident_step:g} x prior width): "
             f"condition number of J'J {_fmt(ident.condition_number, 3)}. Sensitivity = column norm of J x prior "
             "width (comparable with the Morris mu*); posterior sd from (J'J + regularisation)^-1 "
             f"(Gauss-Newton); ratio > {RETURNED_TO_PRIOR:g} = returned to prior: the data do not inform it.")
    L.append("")
    L.append("| eigenvalue of J'J | combination |")
    L.append("|---:|---|")
    for ev, vec in zip(ident.eigenvalues, ident.eigenvectors):
        L.append(f"| {_fmt(ev, 3)} | {combination(vec, names)} |")
    L.append("")
    if ident.undetermined:
        L.append("Weakest directions (\"not determined\": eigenvalue below 1e-4 of the largest; the weakest is "
                 "always listed): " + "; ".join(ident.undetermined) + ".")
        L.append("")
    if ident.failed_columns:
        L.append("Failed Jacobian columns (no report for them): " + ", ".join(ident.failed_columns) + ".")
        L.append("")
    L.append("Parameter correlation (from (J'J + regularisation)^-1):")
    L.append("")
    L.append("| | " + " | ".join(names) + " |")
    L.append("|---|" + "---:|" * len(names))
    for nm, row in zip(names, ident.correlation):
        L.append(f"| {nm} | " + " | ".join(_fmt(v, 2) for v in row) + " |")
    L.append("")
    frozen = sorted({names[i] for _, i in res.frozen_events})
    if frozen:
        L.append(f"Frozen in some iteration (a failed Jacobian column, also at half step): {', '.join(frozen)}.")
        L.append("")
    (runner.out / "solutions").mkdir(exist_ok=True)
    vec_path = runner.out / "solutions" / f"{Path(runner.study_name).stem}_{runner.id}_lm_vector.json"
    _atomic_write(vec_path, json.dumps({"note": f"{runner.id}: LM solution ({res.stop_reason})",
                                        "parameters": dict(zip(names, state["solution_x"])),
                                        "start": dict(zip(names, state["start_x"])),
                                        "vector": camp.vector(state["solution_x"])}, indent=1))
    L.append(f"The solution as a vector file: `solutions/{vec_path.name}` (`parameters`: the start of another "
             "LM campaign, `start = \"<this file>\"`).")
    L.append("")
    result["lm"] = {"stop_reason": res.stop_reason, "iterations": len(res.iterations), "runs": res.runs,
                    "identifiability_runs": ident.runs, "start_cost": res.start_cost, "cost": res.cost,
                    "sigma": state["sigma"], "residuals": len(state["keys"]),
                    "start": dict(zip(names, state["start_x"])), "solution": dict(zip(names, state["solution_x"])),
                    "identifiability": ident.record(), "vector_file": vec_path.name}
    L += _lm_figures(runner, state, result)
    return L


def _lm_figures(runner: Runner, state: dict, result: dict) -> List[str]:
    """The PP-figures and indicator rows (``postprocess.compare``) of the
    start and the solution, fit and validation periods apart. The two runs
    are made again (the campaign keeps no series): same settings, so the
    same results."""
    from .. import postprocess as pp
    camp = runner.camp
    xs = [("LM start", state["start_x"]), ("LM solution", state["solution_x"])]
    if _same(xs[0][1], xs[1][1]):
        xs = xs[1:]
    outs: Dict[int, object] = {}
    L = ["## PP-figures: start vs solution", ""]
    try:
        run_batch(camp, [camp.vector(x) for _, x in xs], min(len(xs), runner.workers),
                  lambda i, r: outs.__setitem__(i, r), runner.should_stop)
        bad = [f"{xs[i][0]}: {r.reason}" for i, r in outs.items() if not r.ok]
        if bad:
            raise RuntimeError("; ".join(bad))
        sources = [pp.Source(lbl, {None: outs[i].output}, "port-run", str(camp.study)) for i, (lbl, _) in
                   enumerate(xs)]
        periods = [pp.Period("fit", *camp.fit), pp.Period("validation", *camp.validation)]
        out_dir = runner.out / "pp"
        no_draw = None
        try:
            import matplotlib  # noqa: F401
        except Exception as e:            # absent, or built against another numpy (ImportError)
            no_draw = f"{type(e).__name__}: {str(e).strip().splitlines()[-1] if str(e).strip() else ''}"
        draw = no_draw is None
        comp = pp.compare(sources, runner.observations, targets=camp.targets, periods=periods,
                          layers=camp.layers, out_dir=out_dir, draw=draw, study=runner.study_name,
                          formats=("png",))
    except Cancelled:
        raise
    except Exception as e:                         # the figures must not lose the campaign's summary
        L += [f"Not drawn: {type(e).__name__}: {e}", ""]
        return L
    L.append("Willmott's index of agreement (IA) and RMSE on the scale of `postprocess` (plain values), per "
             "target, layer and period; the figures and every indicator are in `pp/`.")
    L.append("")
    L.append("| target | layer | period | " + " | ".join(f"{lbl} IA | {lbl} RMSE | {lbl} n" for lbl, _ in xs) + " |")
    L.append("|---|---|---|" + "---:|" * (3 * len(xs)))
    keyed: Dict[tuple, Dict[str, dict]] = {}
    for r in comp.rows:
        if r.get("period") in ("fit", "validation"):
            keyed.setdefault((r["target"], r["layer"], r["period"]), {})[r["predicted"]] = r
    for (t, layer, period), by in keyed.items():
        cells = []
        for lbl, _ in xs:
            r = by.get(lbl, {})
            cells += [_fmt(r.get("ia"), 3), _fmt(r.get("rmse"), 3), _fmt(r.get("n"))]
        L.append(f"| {t} | {layer} | {period} | " + " | ".join(cells) + " |")
    L.append("")
    if comp.figures:
        L.append("Figures: " + ", ".join(f"`{f.relative_to(runner.out)}`" for f in comp.figures))
        L.append("")
    elif no_draw:
        L.append(f"**Figures not drawn**: matplotlib cannot be imported here ({no_draw}); the indicator rows "
                 "are in `pp/indicators.csv`.")
        L.append("")
    result.setdefault("lm", {})["figures"] = [str(f.relative_to(runner.out)) for f in comp.figures]
    return L


def _indicator_section(camp: Campaign, shown: Sequence[Tuple[str, dict]]) -> List[str]:
    """Packet R3.1: RMSE, NSE, KGE and percent bias, fit and validation side
    by side, per solution and target."""
    L = ["## Performance indicators", "",
         "RMSE, NSE and KGE on log values for TP and chl-a (`log`), plain for TN and O2; pbias = "
         "100 x sum(model - observed) / sum(observed), plain values. NSE 1 = perfect, 0 = no better than the "
         "observed mean; KGE 1 = perfect (Gupta et al. 2009). Seasonal (growing May-Oct, winter Dec-Mar) "
         "RMSE, bias and NSE are in `evaluations.jsonl`.", "",
         "| solution | target | fit RMSE | fit NSE | fit KGE | fit pbias % | val RMSE | val NSE | val KGE | "
         "val pbias % |", "|---|---|" + "---:|" * 8]
    for sol, r in shown:
        if r["status"] != "ok":
            continue
        m = r["metrics"]
        for t in camp.targets:
            tag = f"{t} (log)" if t in ("TP", "Chl-a") else t
            L.append(f"| {sol} | {tag} | " + " | ".join(
                _fmt(m.get(f"{w}:{t}:{k}"), 3) for w in ("fit", "val") for k in ("rmse", "nse", "kge", "pbias"))
                + " |")
    L.append("")
    return L


def _constraint_section(camp: Campaign, shown: Sequence[Tuple[str, dict]]) -> List[str]:
    """Packet R3.2: which ecological constraints hold per solution, with the value."""
    if not camp.constraints:
        return []
    L = ["## Ecological constraints", ""]
    for c in camp.constraints:
        L.append(f"- {c.describe()}" + (f" -- {c.note}" if c.note else "")
                 + (f" (matched: {', '.join(c.members or c.group_members)})" if (c.members or c.group_members)
                    else ""))
    L += ["", "| solution | " + " | ".join(c.name for c in camp.constraints) + " |",
          "|---|" + "---|" * len(camp.constraints)]
    for sol, r in shown:
        cells = []
        for c in camp.constraints:
            cr = (r.get("constraints") or {}).get(c.name)
            if cr is None:
                cells.append("-")
            else:
                cells.append(f"{'holds' if cr['holds'] else 'BROKEN'} ({_fmt(cr['value'], 3)})")
        L.append(f"| {sol} | " + " | ".join(cells) + " |")
    L.append("")
    return L


def _deep_o2_section(camp: Campaign, shown: Sequence[Tuple[str, dict]]) -> List[str]:
    """Packet R3.1: hypolimnion O2 minimum and days below 2 mg/L per year
    (model), beside the observed near-bottom minimum."""
    years = range(camp.run_window[0].year, camp.run_window[1].year + 1)
    shown = [(sol, r) for sol, r in shown if r["status"] == "ok"]
    if not shown or not any(f"o2_hypo:{y}:min" in shown[0][1]["metrics"] for y in years):
        return []
    L = ["## Deep oxygen per year", "",
         "Model: hypolimnion O2 while stratified, the column while mixed; minimum (mg/L) / days below 2 mg/L. "
         "Observed: the deepest hypolimnion/deep sample of each sampling day, yearly minimum.", "",
         "| year | observed min | " + " | ".join(f"{sol} min / days<2" for sol, _ in shown) + " |",
         "|---:|---:|" + "---:|" * len(shown)]
    for y in years:
        m0 = shown[0][1]["metrics"]
        L.append(f"| {y} | {_fmt(m0.get(f'obs:o2_bottom:{y}:min'), 3)} | " + " | ".join(
            f"{_fmt(r['metrics'].get(f'o2_hypo:{y}:min'), 3)} / {_fmt(r['metrics'].get(f'o2_hypo:{y}:days_below_2'), 3)}"
            for _, r in shown) + " |")
    L.append("")
    return L


def _morris_section(runner: Runner, state: dict, result: dict) -> List[str]:
    import numpy as np
    from SALib.analyze import morris as analyze_morris
    camp = runner.camp
    k = len(camp.parameters)
    X = np.array(state["X"])
    rows = state["rows"]
    outputs = [f"fit:{t}:rmse" for t in camp.targets] + ["fit:scalar"] + \
              [f"val:{t}:rmse" for t in camp.targets] + \
              ["fit:chla_surface_mean", "budget:P_retention", "budget:N_retention", "created_p_frac",
               "budget:dominant_share"]
    base = runner.done[(-1, 0)]["metrics"]
    L = ["## Morris screening", "",
         "Baseline (the file): " + ", ".join(
             f"{t} fit {_fmt(base.get(f'fit:{t}:rmse'))} / val {_fmt(base.get(f'val:{t}:rmse'))}"
             for t in camp.targets) + f"; created P {_fmt(100 * base.get('created_p_frac', math.nan), 3)} % "
         f"of the load.", "",
         f"r = {camp.algorithm['r']} trajectories x {k + 1} runs, {camp.algorithm['levels']} levels, in the unit "
         "cube of each parameter's bounds (log or linear). mu* = mean |elementary effect| per unit of the bounds; "
         "sigma = its spread (non-linearity, interactions). A trajectory with a failed run is left out of every "
         "output (count in the table).", ""]
    table = {}
    for out in outputs:
        Y = np.array([r["metrics"].get(out, math.nan) if r["status"] == "ok" else math.nan for r in rows],
                     dtype=float)
        keep = []
        for t in range(camp.algorithm["r"]):
            seg = slice(t * (k + 1), (t + 1) * (k + 1))
            if np.all(np.isfinite(Y[seg])):
                keep.extend(range(seg.start, seg.stop))
        n_traj = len(keep) // (k + 1)
        if n_traj < 2:
            table[out] = (n_traj, None)
            continue
        res = analyze_morris.analyze(state["problem"], X[keep], Y[keep], num_levels=camp.algorithm["levels"],
                                     print_to_console=False)
        table[out] = (n_traj, res)
    main = f"fit:scalar"
    order = list(range(k))
    if table.get(main, (0, None))[1] is not None:
        order.sort(key=lambda i: -float(table[main][1]["mu_star"][i]))
    ranking = [camp.parameters[i].name for i in order]

    def block(title, outs):
        shown = [o for o in outs if table[o][1] is not None]
        if not shown:
            return
        L.append(title)
        L.append("")
        L.append("| rank | parameter | " + " | ".join(f"{o}" for o in shown) + " |")
        L.append("|---:|---|" + "---:|" * len(shown))
        for rank, i in enumerate(order, 1):
            L.append(f"| {rank} | {camp.parameters[i].name} | "
                     + " | ".join(f"{float(table[o][1]['mu_star'][i]):.3g} ({float(table[o][1]['sigma'][i]):.2g})"
                                  for o in shown) + " |")
        L.append("")
    block("**Fit window**, mu* (sigma), ranked by the fit likelihood `fit:scalar` (all targets together):",
          ["fit:scalar"] + [f"fit:{t}:rmse" for t in camp.targets])
    block("**Validation window and lake-level outputs**, mu* (sigma), same order:",
          [f"val:{t}:rmse" for t in camp.targets] + ["fit:chla_surface_mean", "budget:P_retention",
                                                     "budget:N_retention", "created_p_frac",
                                                     "budget:dominant_share"])
    L.append("Trajectories used per output: " + ", ".join(f"{o} {table[o][0]}" for o in outputs) + ".")
    L.append("")
    # collapse and community sensitivity
    flips = {}
    for t in range(camp.algorithm["r"]):
        for j in range(k):
            a, b = rows[t * (k + 1) + j], rows[t * (k + 1) + j + 1]
            if a["status"] != "ok" or b["status"] != "ok":
                continue
            moved = [i for i in range(k) if abs(X[t * (k + 1) + j][i] - X[t * (k + 1) + j + 1][i]) > 1e-12]
            if len(moved) != 1:
                continue
            p = camp.parameters[moved[0]].name
            if a["metrics"].get("collapsed") != b["metrics"].get("collapsed"):
                flips.setdefault(p, set()).add("collapse")
            if a.get("dominant_alga") != b.get("dominant_alga"):
                flips.setdefault(p, set()).add("dominant alga")
            if ("created_p" in a["violations"]) != ("created_p" in b["violations"]):
                flips.setdefault(p, set()).add("created P")
    if flips:
        L.append("Parameters whose single step flipped a lake-level outcome: "
                 + "; ".join(f"{p} ({', '.join(sorted(v))})" for p, v in sorted(flips.items())) + ".")
        L.append("")
    L.append("Next: NSGA-II on the parameters at the top of this ranking (the researcher decides which and "
             "their bounds).")
    L.append("")
    result["morris_ranking"] = ranking
    return L


# ---------------------------------------------------------------------------

def _same(a: Sequence[float], b: Sequence[float]) -> bool:
    return len(a) == len(b) and all(abs(x - y) <= 1e-12 * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))


def _json_default(o):
    if isinstance(o, datetime):
        return o.isoformat()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
    except ImportError:
        pass
    return str(o)


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    from ..evaluator import file_sha256
    return file_sha256(path)
