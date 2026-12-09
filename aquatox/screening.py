# aquatox/screening.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Phase J, J4: screening by grouped Morris (SALib, the optional extra
``aquatox[calibration]``).

**The design** (``design``): factors are vector entries -- class 3 grouped
multipliers (``group:<group>:<field>``) and class 4 initial-value
multipliers (``init:fish`` ...) -- each in a Morris group (by default its
own; ``groups=`` ties several together). Prior range x0.5-x2 unless a
factor says otherwise, sampled uniformly in log space (so x0.5 and x2 are
equally far from 1). ``r`` trajectories, ``seed`` fixed: r x (groups + 1)
runs. The same ``Design`` can be applied to another study
(``Design.vector_for(row, segment=...)`` prefixes the class 4 keys of a
linked study's segment): the standalone-vs-linked comparison uses one
design on lake B 7 alone and on segment 7 of the linked study, and the
two tables join on the group.

For a linked segment the P and N entering also count what comes over its
incoming links: the upstream segment's reported TP/TN times the link's
flow that day.

**Outputs** of every run (``run_outputs``): the four objectives of J2,
**and** process budgets -- P and N retention over the window (1 - out/in;
in = every boundary loading of dissolved nutrient, water detritus and
phytoplankton as the run applies it, out = discharge x TP/TN of the
reported layer), the minimum hypolimnetic O2 (when the run stratified),
the dominant alga (mean biomass share) -- and the lowest level each trophic
level (phytoplankton, zooplankton, zoobenthos, fish) reached relative to
its start.

**The analysis** (``analyze``): mu* and sigma per group and output
(SALib's morris.analyze); a trajectory with a failed or NOT_COMPARED run
is left out of that output, and the count says so. A group that changes a
budget but not yet a score is visible in the same table. **Collapse
sensitivity**: the groups whose move in some trajectory makes
phytoplankton or a trophic level fall below 1e-6 of its start where the
point before did not; and the groups whose move changes the dominant alga.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

#: The prior range of a multiplier unless the factor says otherwise.
DEFAULT_BOUNDS = (0.5, 2.0)
#: A trophic level "vanishes" below this fraction of its start.
COLLAPSE_FRACTION = 1e-6
#: The fields a default design multiplies per group.
PLANT_FIELDS = ("p_max", "light_sat", "kp", "kn", "resp20", "kmort", "ksed")
ANIMAL_FIELDS = ("c_max", "f_half_sat", "b_min", "endog_resp", "k_mort")
INIT_FACTORS = ("fish", "sediment_p", "sediment_detritus")
TROPHIC_LEVELS = ("phytoplankton", "zooplankton", "zoobenthos", "fish")


def _salib():
    try:
        from SALib.analyze import morris as analyze_morris
        from SALib.sample import morris as sample_morris
    except ImportError as exc:        # pragma: no cover - depends on the install
        raise ImportError("screening needs SALib: pip install 'aquatox[calibration]' "
                          "(SALib==1.6.0)") from exc
    return sample_morris, analyze_morris


@dataclass(frozen=True)
class Factor:
    """One screened multiplier: a class 3 or class 4 vector key without a
    segment (``init:fish``, not ``init:7/fish``), its Morris group and prior."""

    key: str
    group: str
    lower: float = DEFAULT_BOUNDS[0]
    upper: float = DEFAULT_BOUNDS[1]


@dataclass
class Design:
    factors: List[Factor]
    r: int
    seed: int
    num_levels: int
    #: rows of multipliers (runs), r x (groups + 1) of them, trajectory by trajectory
    rows: List[List[float]] = field(default_factory=list)

    @property
    def groups(self) -> List[str]:
        out: List[str] = []
        for f in self.factors:
            if f.group not in out:
                out.append(f.group)
        return out

    def problem(self) -> dict:
        return {
            "num_vars": len(self.factors),
            "names": [f.key for f in self.factors],
            "bounds": [[math.log(f.lower), math.log(f.upper)] for f in self.factors],
            "groups": [f.group for f in self.factors],
        }

    @property
    def trajectory_length(self) -> int:
        return len(self.groups) + 1

    def vector_for(self, row: Sequence[float], segment: Optional[str] = None) -> Dict[str, float]:
        """The evaluator vector of one run; class 4 keys get the segment."""
        out = {}
        for f, m in zip(self.factors, row):
            key = f.key
            if segment is not None and key.startswith("init:"):
                key = f"init:{segment}/{key[5:]}"
            out[key] = m
        return out

    def to_csv(self, path: str | Path) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["run", "trajectory"] + [f.key for f in self.factors])
            for i, row in enumerate(self.rows):
                w.writerow([i, i // self.trajectory_length] + [repr(x) for x in row])


def default_factors(study, *, plant_fields=PLANT_FIELDS, animal_fields=ANIMAL_FIELDS,
                    init=INIT_FACTORS, segment: Optional[str] = None) -> List[Factor]:
    """Class 3 multipliers of ``plant_fields``/``animal_fields`` for every
    group of the study, and the class 4 aggregates it has; each its own
    Morris group. A field that is 0 for every member (multiplying it does
    nothing) is left out."""
    from . import evaluator as ev
    from .state import Plant

    st = ev.load_study(study)
    sim = st.template(segment)
    out: List[Factor] = []
    for g, members in sorted(ev.groups(sim.state_vars).items()):
        fields = plant_fields if isinstance(members[0], Plant) else animal_fields
        have = set(ev.group_fields(members))
        for f in fields:
            if f in have and any(getattr(sv.params, f) not in (0, 0.0) for sv in members):
                key = f"group:{g}:{f}"
                out.append(Factor(key, key))
    for agg in init:
        if ev.initial_members(sim.state_vars, agg):
            out.append(Factor(f"init:{agg}", f"init:{agg}"))
    return out


def design(factors: Sequence[Factor], *, r: int = 10, seed: int = 1, num_levels: int = 4) -> Design:
    """The Morris trajectories (SALib ``morris.sample``), as multipliers."""
    import numpy as np
    sample_morris, _ = _salib()
    d = Design(list(factors), r=r, seed=seed, num_levels=num_levels)
    x = sample_morris.sample(d.problem(), N=r, num_levels=num_levels, seed=seed)
    d.rows = [[float(v) for v in np.exp(row)] for row in x]
    return d


# ---------------------------------------------------------------------------
# Outputs of one run
# ---------------------------------------------------------------------------

def _trophic_level(sv) -> Optional[str]:
    from .state import Animal, Plant

    if isinstance(sv, Plant) and sv.params is not None and sv.params.plant_type == "Phytoplankton":
        return "phytoplankton"
    if isinstance(sv, Animal) and sv.params is not None:
        t = (sv.params.animal_type or "").strip().lower()
        if t == "fish":
            return "fish"
        if t in ("benthic invert.", "benthic insect"):
            return "zoobenthos"
        if "invert" in t:
            return "zooplankton"
    return None


def budget_extra(sim) -> Dict[str, object]:
    """``evaluate(extra=...)``: what the budgets need from the finished run,
    per reported day -- the P and N entering (g/d, every boundary loading
    as the run applies it) and each trophic level's biomass."""
    from . import classify as _classify
    from . import nutrient_cycling as _nc
    from .state import Detritus, Plant

    env = sim.env
    volume = env.seg_volume()
    nutrients = [sv for sv in sim.state_vars if getattr(sv, "structure", None) is not None
                 and sv.structure.kind in (_classify.KIND_PHOSPHORUS, _classify.KIND_AMMONIA,
                                           _classify.KIND_NITRATE)]
    detritus = [sv for sv in sim.state_vars if isinstance(sv, Detritus) and sv.layer == "water"]
    phyto = [sv for sv in sim.state_vars if isinstance(sv, Plant) and sv.params is not None
             and sv.params.plant_type == "Phytoplankton" and getattr(sv, "loadings", None) is not None]
    rows = sim.output_results()
    loads: Dict[str, Dict[datetime, float]] = {"P": {}, "N": {}}
    for t, _ in rows:
        p = n = 0.0
        for sv in nutrients:
            rate = _nc.nutrient_loading(sv, t, env, sim.state_vars) * volume
            if sv.structure.kind == _classify.KIND_PHOSPHORUS:
                p += rate
            else:
                n += rate
        for sv in detritus:
            rate = env.water_detritus_loading(sv, t) * volume
            p += rate * (_nc.organism_ratio(sv, env, "P") or 0.0)
            n += rate * (_nc.organism_ratio(sv, env, "N") or 0.0)
        for sv in phyto:
            rate = env.boundary_loading(sv.loadings, t) * volume
            p += rate * (sv.params.p2org or 0.0)
            n += rate * (sv.params.n2org or 0.0)
        loads["P"][t], loads["N"][t] = p, n
    # A linked segment also receives water from other segments: what comes
    # over each incoming link is the upstream segment's reported TP/TN times
    # the link's flow that day (the run's own washin, per derivative
    # evaluation, is not kept).
    run, seg_id = getattr(sim, "linked_run", None), getattr(sim, "segment_id", None)
    if run is not None:
        from .core import Environment
        from .regression import TargetContext
        for link in run.study.links:
            up = run.sims.get(link.from_id)
            if link.to_id != seg_id or up is None:
                continue
            ctx = TargetContext(up.state_vars, up.env)
            up_rows = dict(up.output_results())
            for t in list(loads["P"]):
                snap = up_rows.get(t)
                if snap is None:
                    continue
                flow = Environment._get_series_value(link.water_flow, t)
                if flow <= 0:
                    continue
                vals = ctx.values(snap)
                loads["P"][t] += flow * (vals["phosphorus_total_mg_l"] or 0.0)
                loads["N"][t] += flow * (vals["nitrogen_total_mg_l"] or 0.0)
    levels: Dict[str, Dict[datetime, float]] = {lvl: {} for lvl in TROPHIC_LEVELS}
    members = [(sv.name, _trophic_level(sv)) for sv in sim.state_vars]
    for t, snap in rows:
        for lvl in TROPHIC_LEVELS:
            levels[lvl][t] = sum(snap.get(name, 0.0) for name, l in members if l == lvl)
    phyto_names = [sv.name for sv in sim.state_vars if _trophic_level(sv) == "phytoplankton"]
    shares: Dict[str, float] = {}
    for t, snap in rows:
        total = sum(max(snap.get(nm, 0.0), 0.0) for nm in phyto_names)
        if total > 0:
            for nm in phyto_names:
                shares[nm] = shares.get(nm, 0.0) + max(snap.get(nm, 0.0), 0.0) / total
    days = max(1, sum(1 for t, snap in rows if sum(max(snap.get(nm, 0.0), 0.0) for nm in phyto_names) > 0))
    # every plant and animal per reported day, for the ecological
    # constraints of a calibration campaign (packet R3.2)
    from .evaluator import group_of
    organisms = [sv.name for sv in sim.state_vars if group_of(sv) is not None]
    biomass = {nm: {t: max(snap.get(nm, 0.0), 0.0) for t, snap in rows} for nm in organisms}
    return {"loads": loads, "levels": levels,
            "phyto_share": {k: v / days for k, v in shares.items()}, "biomass": biomass}


BUDGET_OUTPUTS = ("inflow_m3_per_day", "outflow_m3_per_day")


def run_outputs(result, observations, config=None, *, segment: Optional[str] = None) -> Dict[str, object]:
    """The scalar outputs of one evaluator result (NaN when not available):
    the four objectives, P and N retention, hypolimnetic O2 minimum, the
    dominant alga and its mean share, and each trophic level's minimum
    relative to its start."""
    from . import objectives as ob

    nan = float("nan")
    out: Dict[str, object] = {}
    if not result.ok:
        return {"failed": result.reason}
    seg = result.segments[segment or ""]
    res = ob.objectives(observations or [], seg, config, segment=segment)
    for t, ts in res.targets.items():
        out[f"objective:{t}"] = ts.value if ts.status == ob.SCORED else nan
    extra = seg.extras
    q_out = seg.series.get("outflow_m3_per_day", {})
    for nut, col in (("P", "phosphorus_total_mg_l"), ("N", "nitrogen_total_mg_l")):
        conc = seg.series.get(col, {})
        loads = extra.get("loads", {}).get(nut, {})
        days = sorted(set(loads) & set(conc) & set(q_out))
        p_in = sum(loads[d] for d in days)
        p_out = sum(conc[d] * max(q_out[d], 0.0) for d in days)
        out[f"budget:{nut}_retention"] = 1.0 - p_out / p_in if p_in > 0 else nan
    hypo = seg.hypolimnion.get("oxygen_mg_l", {})
    out["budget:hypolimnion_O2_min"] = min(hypo.values()) if hypo else nan
    shares = extra.get("phyto_share", {})
    if shares:
        name, share = max(shares.items(), key=lambda kv: kv[1])
        out["budget:dominant_alga"] = name
        out["budget:dominant_share"] = share
    else:
        out["budget:dominant_alga"], out["budget:dominant_share"] = None, nan
    for lvl, series in extra.get("levels", {}).items():
        days = sorted(series)
        start = series[days[0]] if days else 0.0
        out[f"level_min:{lvl}"] = (min(series.values()) / start) if start > 0 else nan
    return out


def evaluate_design(study, dsg: Design, observations, *, objective_config=None,
                    segment: Optional[str] = None, window=None, max_workers=None,
                    cache=None, time_limit=None, step: str = "file",
                    progress=None) -> List[Dict[str, object]]:
    """Every run of the design on one study (a linked study's ``segment``),
    through the J1 evaluator; one output dict per run, in design order."""
    from . import evaluator as ev

    st = ev.load_study(study)
    vectors = [dsg.vector_for(row, segment if st.linked else None) for row in dsg.rows]
    kwargs = dict(window=window, extra=budget_extra, time_limit=time_limit,
                  outputs=ev.TARGETS + BUDGET_OUTPUTS, step=step, cache=cache)
    if st.linked:
        kwargs["segments"] = [segment]
    results = ev.evaluate_many(st.path, vectors, max_workers=max_workers, progress=progress, **kwargs)
    outs = [run_outputs(r, observations, objective_config, segment=segment if st.linked else None)
            for r in results]
    evaluate_design.last_results = results          # for a manifest (wall times, failures)
    return outs


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

@dataclass
class GroupRow:
    group: str
    output: str
    mu_star: float
    sigma: float
    mu_star_conf: float
    trajectories: int


@dataclass
class ScreeningResult:
    """mu*/sigma per (group, output), and the collapse and dominance flags."""

    design: Design
    study: str = ""
    rows: List[GroupRow] = field(default_factory=list)
    left_out: Dict[str, int] = field(default_factory=dict)        # output -> trajectories dropped
    collapse: Dict[str, List[str]] = field(default_factory=dict)  # group -> levels it collapsed
    base_collapse: List[str] = field(default_factory=list)        # levels vanishing somewhere at trajectory starts
    dominance_flips: Dict[str, int] = field(default_factory=dict)  # group -> steps changing the dominant alga
    failed_runs: List[Tuple[int, str]] = field(default_factory=list)

    def table(self, output: str) -> List[GroupRow]:
        return sorted((r for r in self.rows if r.output == output), key=lambda r: -r.mu_star)

    def ranking(self, output: str) -> List[str]:
        return [r.group for r in self.table(output)]

    def to_csv(self, path: str | Path) -> None:
        """One row per group and output, joinable on ``group`` with another
        study's table of the same design."""
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["study", "group", "output", "mu_star", "sigma", "mu_star_conf",
                        "trajectories", "collapses", "dominance_flips"])
            for r in self.rows:
                w.writerow([Path(self.study).name, r.group, r.output, repr(r.mu_star), repr(r.sigma),
                            repr(r.mu_star_conf), r.trajectories,
                            ";".join(self.collapse.get(r.group, [])), self.dominance_flips.get(r.group, 0)])

    def to_markdown(self, outputs: Optional[Sequence[str]] = None, top: int = 15) -> str:
        outs = outputs or sorted({r.output for r in self.rows})
        lines = [f"# Morris screening: {Path(self.study).name}", "",
                 f"* r = {self.design.r} trajectories, {len(self.design.groups)} groups, "
                 f"{len(self.design.rows)} runs, seed {self.design.seed}", ""]
        if self.failed_runs:
            lines += [f"* {len(self.failed_runs)} failed runs: "
                      + "; ".join(f"#{i}: {why[:80]}" for i, why in self.failed_runs[:5]), ""]
        for o in outs:
            lines += [f"## {o}" + (f" ({self.left_out[o]} trajectories left out)" if self.left_out.get(o) else ""),
                      "", "| group | mu* | sigma | mu* conf |", "|---|---:|---:|---:|"]
            lines += [f"| {r.group} | {r.mu_star:.4g} | {r.sigma:.4g} | {r.mu_star_conf:.3g} |"
                      for r in self.table(o)[:top]]
            lines.append("")
        lines += ["## Collapse sensitivity", ""]
        if self.collapse:
            lines += [f"* {g}: {', '.join(v)}" for g, v in sorted(self.collapse.items())]
        else:
            lines.append("* no step made a trophic level vanish")
        if self.base_collapse:
            lines.append(f"* vanishing at trajectory starts: {', '.join(self.base_collapse)}")
        lines += ["", "## Dominant alga changes", ""]
        lines += [f"* {g}: {n} steps" for g, n in sorted(self.dominance_flips.items(), key=lambda kv: -kv[1])] \
            or ["* none"]
        return "\n".join(lines) + "\n"


def _numeric(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _moved_group(dsg: Design, a: Sequence[float], b: Sequence[float]) -> Optional[str]:
    moved = {f.group for f, x, y in zip(dsg.factors, a, b) if x != y}
    return moved.pop() if len(moved) == 1 else None


def analyze(dsg: Design, outputs: Sequence[Mapping[str, object]], *, study: str = "",
            names: Optional[Sequence[str]] = None) -> ScreeningResult:
    """mu*, sigma per group and numeric output; collapse and dominance flags."""
    import numpy as np
    _, analyze_morris = _salib()

    res = ScreeningResult(design=dsg, study=str(study))
    L = dsg.trajectory_length
    n_traj = len(dsg.rows) // L
    res.failed_runs = [(i, o["failed"]) for i, o in enumerate(outputs) if "failed" in o]
    if names is None:
        names = sorted({k for o in outputs for k, v in o.items() if _numeric(v)})
    problem = dsg.problem()
    x_all = np.log(np.array(dsg.rows))
    for name in names:
        keep = [t for t in range(n_traj)
                if all(_numeric(outputs[t * L + j].get(name)) for j in range(L))]
        res.left_out[name] = n_traj - len(keep)
        if not keep:
            continue
        idx = [t * L + j for t in keep for j in range(L)]
        y = np.array([float(outputs[i][name]) for i in idx])
        si = analyze_morris.analyze(problem, x_all[idx], y, num_levels=dsg.num_levels,
                                    print_to_console=False, seed=dsg.seed)
        groups = list(si["names"])
        for g, mu, s, c in zip(groups, si["mu_star"], si["sigma"], si["mu_star_conf"]):
            res.rows.append(GroupRow(str(g), name, float(mu), float(s), float(c), len(keep)))
    # collapse sensitivity and dominance flips, step by step
    for t in range(n_traj):
        for j in range(L):
            i = t * L + j
            o = outputs[i]
            if "failed" in o:
                continue
            gone = [lvl for lvl in TROPHIC_LEVELS
                    if _numeric(o.get(f"level_min:{lvl}")) and o[f"level_min:{lvl}"] < COLLAPSE_FRACTION]
            if j == 0:
                res.base_collapse += [g for g in gone if g not in res.base_collapse]
                continue
            prev = outputs[i - 1]
            if "failed" in prev:
                continue
            g = _moved_group(dsg, dsg.rows[i - 1], dsg.rows[i])
            if g is None:
                continue
            was = {lvl for lvl in TROPHIC_LEVELS
                   if _numeric(prev.get(f"level_min:{lvl}")) and prev[f"level_min:{lvl}"] < COLLAPSE_FRACTION}
            new = [lvl for lvl in gone if lvl not in was]
            if new:
                res.collapse.setdefault(g, [])
                res.collapse[g] += [lvl for lvl in new if lvl not in res.collapse[g]]
            if o.get("budget:dominant_alga") != prev.get("budget:dominant_alga"):
                res.dominance_flips[g] = res.dominance_flips.get(g, 0) + 1
    return res


def screen(func: Callable[[Dict[str, float]], Mapping[str, object]], factors: Sequence[Factor], *,
           r: int = 10, seed: int = 1, num_levels: int = 4) -> ScreeningResult:
    """Screen any function of a vector (a synthetic model, in the tests):
    the same design and analysis as a study, serially."""
    dsg = design(factors, r=r, seed=seed, num_levels=num_levels)
    outs = [dict(func(dsg.vector_for(row))) for row in dsg.rows]
    return analyze(dsg, outs, study="<function>")


def screen_study(study, observations, factors: Optional[Sequence[Factor]] = None, *, r: int = 10,
                 seed: int = 1, num_levels: int = 4, segment: Optional[str] = None,
                 objective_config=None, window=None, max_workers=None, cache=None,
                 time_limit=None, curation=None, overrides=None) -> ScreeningResult:
    """Screen a study (``segment`` of a linked one). ``curation`` is its J3
    report: the screening refuses to start while a check fires that
    ``overrides`` does not cover (pass ``curation=False`` to skip the gate
    explicitly, e.g. on a synthetic study)."""
    if curation is None:
        raise ValueError("screen_study needs the study's curation report (J3), "
                         "or curation=False to skip the gate on purpose")
    used = curation.assert_ready(overrides) if curation is not False else {}
    factors = list(factors) if factors is not None else default_factors(study, segment=segment)
    dsg = design(factors, r=r, seed=seed, num_levels=num_levels)
    outs = evaluate_design(study, dsg, observations, objective_config=objective_config,
                           segment=segment, window=window, max_workers=max_workers,
                           cache=cache, time_limit=time_limit)
    res = analyze(dsg, outs, study=str(study))
    res.overrides = used          # type: ignore[attr-defined]
    return res
