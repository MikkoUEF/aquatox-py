# aquatox/p_audit.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: Numerical.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Packet H12: where the model creates phosphorus -- a pool-by-pool audit.

Diagnosis only; off unless ``start()`` made an :class:`Audit` active, and
nothing here changes a result (every hook reads, none writes a state).

The P mass of a segment is ``sum(ratio_i x state_i x volume_i)`` over every
P-carrying state (``p_ledger.p_content_and_volume``: phosphate, detritus,
plants, animals, the diagenesis PO4/POP states), in kg. Every accepted step
of the integrator changes it in exactly these ways, each booked separately:

``clamp``
    states below 0 set to 0 before the step's first derivative
    (Numerical.inc CheckZeroState; ``solver.zero_negative_states``), per
    state;
``step_start_set``
    the per-step work before the first derivative (CalculateSOD's
    steady-state layer-1 values), per state;
``rk``
    the Runge-Kutta update ``h x sum(c_k x f_k)`` itself. It is split into
    the external fluxes of the same stage evaluations (loads, washout,
    fishing, emergence, burial out of the diagenesis bed or into a buried
    detritus pool, ``p_ledger.burial_terms``), integrated with
    the step's own weights, and the **rate residual**: whatever the
    derivatives create or destroy. The rate residual is also split by the
    term that produced it (each state's own ``rate()``, the food web,
    detrital formation, organism nutrient release/assimilation, diagenesis,
    the hypolimnion exchange) -- these do not close one by one (a transfer
    can be written in two of them), only their sum is meaningful;
``dilution``
    Perform_Dilute_or_Concentrate after the step, at the volume the rates
    used;

and outside the steps: ``volume_update`` (the run's volume read back after
the day, which undoes ``dilution``) and ``events`` (stratification onset,
overturn and anything else between two days' integrations).

The phosphate pool's derivative is also split per process (load, washout,
decomposition and colonization of each detritus compartment, each
organism's release and assimilation, the diagenesis flux, the hypolimnion
exchange). Integrated with the step weights, these show which processes
draw on phosphate; when a step leaves phosphate below zero, the clamp that
refills it at the next step is attributed to that step's debit processes in
proportion to their size.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional

from . import p_ledger as _pl

ACTIVE: "Optional[Audit]" = None


def start() -> "Audit":
    global ACTIVE
    ACTIVE = Audit()
    return ACTIVE


def stop() -> None:
    global ACTIVE
    ACTIVE = None


def seg_label(env) -> str:
    """The segment a pool is booked under: ``epi``/``hypo`` (or ``-``) and,
    in a linked study, its segment id first (``<id>/epi``), so that the
    segments of a linked run stay apart (``LinkedRun`` sets
    ``env.link_segment``; a hypolimnion copies it)."""
    seg = getattr(env, "segment", None) or "-"
    link = getattr(env, "link_segment", None)
    return f"{link}/{seg}" if link else seg


def link_of(label: str):
    """The linked segment id of a ``seg_label``, None outside a linked run."""
    return label.split("/", 1)[0] if "/" in label else None


def volume_pairs(volume_index, envs):
    """[(index of a Water Volume state, [envs that hold that volume])]:
    ``volume_index`` is one index (every env holds it, a single segment and
    its hypolimnion) or already such a list (one per linked segment)."""
    if volume_index is None:
        return []
    if isinstance(volume_index, list):
        return volume_index
    return [(volume_index, list(envs))]


def _kind(sv):
    return getattr(getattr(sv, "structure", None), "kind", None)


def pool_of(sv) -> str:
    """The pool a P-carrying state belongs to, as the audit reports it."""
    from . import classify as _classify
    from .state import Animal, Detritus, Plant

    kind = _kind(sv)
    if kind == _classify.KIND_PHOSPHORUS:
        return "dissolved"
    if isinstance(sv, Detritus):
        if sv.layer == "water":
            return f"detritus:{sv.name}"
        return f"{sv.layer} detritus:{sv.name}"
    if isinstance(sv, Plant):
        return "plants"
    if isinstance(sv, Animal):
        return "animals"
    return f"diagenesis:{sv.name}"


class Audit:
    def __init__(self) -> None:
        self.cat: Dict[str, float] = defaultdict(float)              # kg
        self.clamp_by_state: Dict[str, float] = defaultdict(float)
        self.set_by_state: Dict[str, float] = defaultdict(float)
        self.ext: Dict[str, float] = defaultdict(float)               # kg, signed
        self.source: Dict[str, float] = defaultdict(float)            # kg, P-weighted rk by source
        self.po4: Dict[str, float] = defaultdict(float)               # kg on phosphate, signed
        self.po4_at_zero: Dict[str, float] = defaultdict(float)       # same, steps starting at PO4 < VSmall
        self.clamp_attrib: Dict[str, float] = defaultdict(float)      # kg of PO4 clamp per debit process
        self.clamp_regime: Dict[str, float] = defaultdict(float)
        self.pool_rk: Dict[str, float] = defaultdict(float)           # kg, rk change per pool
        # packet H13.1: each N and P transfer term of the organisms and of
        # colonization, kg, credits to the water and debits apart
        self.nut_terms: Dict[str, Dict[str, List[float]]] = {
            "N": defaultdict(lambda: [0.0, 0.0]), "P": defaultdict(lambda: [0.0, 0.0])}
        self.rk_check = [0.0, 0.0]                                    # (measured, from stage sums)
        self.days: List[dict] = []
        self.steps = 0
        self.steps_po4_negative = 0
        self._calls: List[dict] = []
        self._call: Optional[dict] = None
        self._pending_po4: Dict[str, Dict[str, float]] = {}
        self._expect_start = False
        self._day_start_mass = None
        self._last_day_end = None
        self._layout = None

    # -- P content -------------------------------------------------------
    def layout(self, state_vars, segment_envs):
        """[(index, ratio, volume, pool, segment, name)] of the P-carrying
        states, with each segment's volumes as they are now."""
        out = []
        for lo, hi, env in segment_envs:
            seg = seg_label(env)
            for i in range(lo, hi):
                sv = state_vars[i]
                pv = _pl.p_content_and_volume(sv, env)
                if pv is not None and pv[0]:
                    out.append((i, pv[0], pv[1], pool_of(sv), seg, sv.name))
        return out

    @staticmethod
    def mass(layout, y) -> float:
        return sum(r * y[i] * v for i, r, v, *_ in layout) * 1e-3

    @staticmethod
    def mass_by_pool(layout, y) -> Dict[str, float]:
        out: Dict[str, float] = defaultdict(float)
        for i, r, v, pool, seg, _ in layout:
            out[pool] += r * y[i] * v * 1e-3
        return out

    # -- integrator hooks -------------------------------------------------
    def begin_day(self, t, state_vars, segment_envs, y) -> None:
        lay = self.layout(state_vars, segment_envs)
        m = self.mass(lay, y)
        if self._last_day_end is not None:
            self.cat["events"] += m - self._last_day_end
        self._day = {"t": t, "mass_start": m, "pools_start": dict(self.mass_by_pool(lay, y))}
        self._day_cat0 = dict(self.cat)

    def end_day(self, state_vars, segment_envs, y, volume_index, envs) -> None:
        lay = self.layout(state_vars, segment_envs)
        # the integrator's last CheckZeroState, as the day's states are
        # written back (ODESolver.integrate_blocks)
        self._book_clamp(lay, y)
        y = [0.0 if v < 0 else v for v in y]
        m_old_v = self.mass(lay, y)
        # The volume Simulation.run reads back after the day (each linked
        # segment its own).
        saved = []
        for index, held_by in volume_pairs(volume_index, envs):
            for env in held_by:
                saved.append((env, env.volume))
                env.volume = y[index]
        try:
            lay_new = self.layout(state_vars, segment_envs)
            m = self.mass(lay_new, y)
            pools = dict(self.mass_by_pool(lay_new, y))
        finally:
            for env, v in saved:
                env.volume = v
        self.cat["volume_update"] += m - m_old_v
        self._last_day_end = m
        row = dict(self._day)
        row["mass_end"] = m
        row["pools_end"] = pools
        row["cat"] = {k: v - self._day_cat0.get(k, 0.0) for k, v in self.cat.items()}
        row["ext"] = dict(self.ext)
        self.days.append(row)

    def begin_step(self, state_vars, segment_envs, y) -> None:
        self._lay = self.layout(state_vars, segment_envs)
        self._calls = []
        self._expect_start = True
        self._book_clamp(self._lay, y)
        self._po4_start = {seg: max(y[i], 0.0) for i, r, v, pool, seg, name in self._lay if pool == "dissolved"}

    def _book_clamp(self, lay, y) -> None:
        po4_neg = {}
        for i, r, v, pool, seg, name in lay:
            if y[i] < 0:
                kg = -y[i] * r * v * 1e-3
                self.cat["clamp"] += kg
                self.clamp_by_state[f"{seg}:{name}"] += kg
                if pool == "dissolved":
                    po4_neg[seg] = kg
        from .solver import VSMALL
        for seg, kg in po4_neg.items():
            # the error test of the step that went below zero: phosphate at
            # exactly 0 has YScale 0 and is not tested (Numerical.inc
            # SetYScale), one below VSmall that ends negative is skipped too
            start = getattr(self, "_po4_start", {}).get(seg)
            if start is None:
                regime = "day-end or first step"
            elif start == 0.0:
                regime = "step started at PO4 = 0 (YScale 0, untested)"
            elif start < VSMALL:
                regime = "step started at 0 < PO4 < VSmall (untested when it ends < 0)"
            else:
                regime = "step started at PO4 >= VSmall (tested)"
            self.clamp_regime[regime] += kg
            debit = {p: -x for p, x in self._pending_po4.get(seg, {}).items() if x < 0}
            total = sum(debit.values())
            if total > 0:
                for p, x in debit.items():
                    self.clamp_attrib[p] += kg * x / total
            else:
                self.clamp_attrib["(no debit recorded)"] += kg
        self._pending_po4 = {}

    def wrap_step_start(self, hook):
        def on_step_start(t_days, y):
            out = hook(t_days, y)
            if self._expect_start:
                self._expect_start = False
                for i, r, v, pool, seg, name in self._lay:
                    d = (out[i] - y[i]) * r * v * 1e-3
                    if d:
                        self.cat["step_start_set"] += d
                        self.set_by_state[f"{seg}:{name}"] += d
            return out
        return on_step_start

    def wrap_rate_fn(self, f):
        def wrapped(t_days, y):
            self._call = {"segments": [], "exchange": None}
            try:
                return f(t_days, y)
            finally:
                self._calls.append(self._call)
                self._call = None
        hook = getattr(f, "on_step_start", None)
        if hook is not None:
            wrapped.on_step_start = self.wrap_step_start(hook)
        return wrapped

    def end_step(self, y_start, y_out, y_diluted, h: float) -> None:
        from .solver import VSMALL, _C

        self.steps += 1
        if self._expect_start:          # no per-step hook in this study
            self._expect_start = False
        lay = self._lay
        dm = self.mass(lay, y_out) - self.mass(lay, y_start)
        for i, r, v, pool, seg, name in lay:
            self.pool_rk[pool] += (y_out[i] - y_start[i]) * r * v * 1e-3
        stages = self._calls[-6:]
        ext: Dict[str, float] = defaultdict(float)
        src: Dict[str, float] = defaultdict(float)
        po4: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        total = 0.0
        for c, call in zip(_C, stages):
            if not c:
                continue
            w = h * c * 1e-3
            for rec in call["segments"]:
                for k, x in rec["ext"].items():
                    ext[k] += w * x
                for k, x in rec["source"].items():
                    src[k] += w * x
                    total += w * x
                for k, x in rec["po4"].items():
                    po4[rec["seg"]][k] += w * x
                for nutrient, terms in rec.get("nut", {}).items():
                    acc = self.nut_terms[nutrient]
                    for k, x in terms.items():
                        acc[k][0 if x > 0 else 1] += w * x
            if call["exchange"] is not None:
                ex = call["exchange"]
                src["hypolimnion exchange"] += w * ex["p"]
                total += w * ex["p"]
                for seg, x in ex["po4"].items():
                    po4[seg]["hypolimnion exchange"] += w * x
        ext_total = sum(ext.values())
        self.cat["rk_external"] += ext_total
        self.cat["rk_residual"] += dm - ext_total
        self.rk_check[0] += dm
        self.rk_check[1] += total
        for k, x in ext.items():
            self.ext[k] += x
        for k, x in src.items():
            self.source[k] += x
        for seg, procs in po4.items():
            at_zero = self._po4_start.get(seg, 1.0) < VSMALL
            for k, x in procs.items():
                self.po4[k] += x
                if at_zero:
                    self.po4_at_zero[k] += x
        self._pending_po4 = {seg: dict(p) for seg, p in po4.items()}
        if any(y_out[i] < 0 for i, r, v, pool, seg, name in lay if pool == "dissolved"):
            self.steps_po4_negative += 1
        self.cat["dilution"] += self.mass(lay, y_diluted) - self.mass(lay, y_out)

    # -- rate-function hooks ------------------------------------------------
    def on_eval(self, seg_vars, seg_env, when, rates, parts, biota_p, biota_n=None) -> None:
        """One segment's derivative evaluation: ``rates`` the final rates
        (``parts`` the coupled terms by source, ``parts['own']`` each
        state's own rate plus the food web's), ``biota_p`` (``biota_n``) the
        organism terms of phosphate (dissolved inorganic N) by (organism,
        path)."""
        if self._call is None:
            return
        from . import classify as _classify
        from . import nutrient_cycling as _nc
        from .state import Animal, Detritus, Plant, _detrital_nutrient_flux, _nutrient_to_organic

        seg = seg_label(seg_env)
        vol = seg_env.seg_volume()
        ratio = {}
        volume = {}
        for sv in seg_vars:
            pv = _pl.p_content_and_volume(sv, seg_env)
            if pv is not None and pv[0]:
                ratio[sv.name], volume[sv.name] = pv
        source: Dict[str, float] = {}
        for name, part in parts.items():
            if isinstance(part, dict):
                s = sum(x * ratio[n] * volume[n] for n, x in part.items() if n in ratio)
            else:
                s = sum(x * ratio[sv.name] * volume[sv.name]
                        for sv, x in zip(seg_vars, part) if sv.name in ratio)
            source[name] = s

        ext: Dict[str, float] = defaultdict(float)
        washout = getattr(seg_env, "washout", {}) or {}
        losses = getattr(seg_env, "organism_losses", {}) or {}
        po4_sv = None
        for sv in seg_vars:
            if sv.name not in ratio:
                continue
            r, v = ratio[sv.name], volume[sv.name]
            if _kind(sv) == _classify.KIND_PHOSPHORUS:
                po4_sv = sv
                ext["load: phosphate"] += _nc.nutrient_loading(sv, when, seg_env, seg_vars) * v
            elif isinstance(sv, Detritus) and sv.layer == "water":
                ext["load: detritus"] += seg_env.water_detritus_loading(sv, when) * r * v
            elif isinstance(sv, (Plant, Animal)):
                rec = losses.get(sv.name) or {}
                group = "plants" if isinstance(sv, Plant) else "animals"
                ext[f"load: {group}"] += (rec.get("loading", 0.0) or 0.0) * r * v
                for key in ("fishing", "emergence"):
                    x = rec.get(key, 0.0) or 0.0
                    if x:
                        # fishing per organism (CAL2a F1); still summed under "fishing:"
                        term = f"{key}: {group}: {sv.name}" if key == "fishing" else f"{key}: {group}"
                        ext[term] -= x * r * v
            if sv.name in washout:
                ext[f"washout: {pool_of(sv).split(':')[0]}"] -= washout[sv.name] * r * v
        for key, x in _pl.burial_terms(seg_vars, seg_env, _pl.p_content_and_volume).items():
            ext[key] += x
        diag = getattr(seg_env, "diagenesis", None)
        if diag is not None:
            from .diagenesis import diagenesis_volume
            w2, h2 = diag.p("w2"), diag.p("H2")
            vol2 = diagenesis_volume(seg_env, diag, 2)
            for sv in seg_vars:
                if sv.name.startswith("L2 ") and ("POP" in sv.name or sv.name.endswith("PO4")):
                    ext["burial: diagenesis L2"] -= w2 / h2 * sv.value * vol2

        po4: Dict[str, float] = {}
        if po4_sv is not None:
            po4["load"] = _nc.nutrient_loading(po4_sv, when, seg_env, seg_vars) * vol
            po4["washout"] = -washout.get(po4_sv.name, 0.0) * vol
            temp = next((s.value for s in seg_vars if getattr(getattr(s, "structure", None), "driver", None) == "temperature"), None)
            if temp is not None and seg_env.remin_t_opt is not None and seg_env.remin_t_max is not None:
                for sv in seg_vars:
                    if not isinstance(sv, Detritus) or sv.layer == "buried":
                        continue
                    r = _nutrient_to_organic(sv, seg_env, "P")
                    if r is None:
                        continue
                    if sv.type == "labile":
                        po4[f"decomposition: {sv.name}"] = sv.decomposition(seg_vars, seg_env) * r * vol
                    else:
                        target = sv.colonization_target(seg_vars)
                        tr = _nutrient_to_organic(target, seg_env, "P") if target is not None else None
                        if tr is not None:
                            po4[f"colonization: {sv.name}"] = sv.colonization(seg_vars, seg_env) * (r - tr) * vol
            for key, x in biota_p.items():
                po4[key] = x * vol
            for name in ("diagenesis", "sed_layers", "washin", "availability guard"):
                part = parts.get(name)
                if isinstance(part, dict) and po4_sv.name in part:
                    po4[f"{name} flux"] = part[po4_sv.name] * vol
            # what the split does not name (a check: should be ~0)
            named = sum(po4.values())
            total = rates[seg_vars.index(po4_sv)] * vol
            po4["(unsplit remainder)"] = total - named
        # packet H13.1: the transfer terms of N and P, g/d
        nut: Dict[str, Dict[str, float]] = {"N": {}, "P": {}}
        for nutrient, biota in (("N", biota_n), ("P", biota_p)):
            for key, x in (biota or {}).items():
                nut[nutrient][key] = x * vol
        for key, x in po4.items():
            if key.startswith("colonization: "):
                nut["P"][key] = x
                sv = next(s for s in seg_vars if s.name == key[len("colonization: "):])
                target = sv.colonization_target(seg_vars)
                r = _nutrient_to_organic(sv, seg_env, "N")
                tr = _nutrient_to_organic(target, seg_env, "N")
                if r is not None and tr is not None:
                    nut["N"][key] = sv.colonization(seg_vars, seg_env) * (r - tr) * vol
        self._call["segments"].append({"seg": seg, "source": source, "ext": dict(ext), "po4": po4, "nut": nut})

    def on_exchange(self, epi_vars, epi_env, epi_x, hyp_vars, hyp_env, hyp_x) -> None:
        if self._call is None:
            return
        from . import classify as _classify
        p = 0.0
        po4 = {}
        for vars_, env, x in ((epi_vars, epi_env, epi_x), (hyp_vars, hyp_env, hyp_x)):
            seg = seg_label(env)
            for sv in vars_:
                if sv.name not in x:
                    continue
                pv = _pl.p_content_and_volume(sv, env)
                if pv is None or not pv[0]:
                    continue
                p += x[sv.name] * pv[0] * pv[1]
                if _kind(sv) == _classify.KIND_PHOSPHORUS:
                    po4[seg] = x[sv.name] * pv[1]
        self._call["exchange"] = {"p": p, "po4": po4}

    # -- report -------------------------------------------------------------
    def summary(self) -> dict:
        return {
            "categories_kg": dict(self.cat),
            "external_kg": dict(self.ext),
            "rate_by_source_kg": dict(self.source),
            "rk_change_by_pool_kg": dict(self.pool_rk),
            "rk_check_kg": list(self.rk_check),
            "clamp_by_state_kg": dict(self.clamp_by_state),
            "step_start_set_by_state_kg": dict(self.set_by_state),
            "po4_process_kg": dict(self.po4),
            "po4_process_at_zero_kg": dict(self.po4_at_zero),
            "po4_clamp_attribution_kg": dict(self.clamp_attrib),
            "po4_clamp_by_error_test_regime_kg": dict(self.clamp_regime),
            "nutrient_terms_kg": {n: {k: list(v) for k, v in t.items()} for n, t in self.nut_terms.items()},
            "steps": self.steps,
            "steps_po4_negative": self.steps_po4_negative,
        }


def run(path, first: datetime, last: datetime, mode: Optional[str] = None) -> dict:
    """Run a study with the audit on (in ``mode``, aquatox.modes); the
    summary plus the start and end P mass by pool and a daily list (kg)."""
    from .core import Simulation

    sim = Simulation.from_parsed(*Simulation.parse_scenario(str(path))).set_mode(mode)
    audit = start()
    try:
        sim.run(time_start=first, time_end=last)
    finally:
        stop()
    out = audit.summary()
    first, last = audit.days[0], audit.days[-1]
    out.update({
        "mass_start_kg": first["mass_start"], "mass_end_kg": last["mass_end"],
        "pools_start_kg": first["pools_start"], "pools_end_kg": last["pools_end"],
        "daily": [{"t": str(r["t"]), "mass_start": r["mass_start"], "mass_end": r["mass_end"],
                   "pools_end": r["pools_end"], "cat": r["cat"]} for r in audit.days],
    })
    return out


if __name__ == "__main__":       # python -m aquatox.p_audit study.txt 2020-10-15 2021-10-14 out.json [mode]
    import json
    import sys

    # the solver's copy of this module, not __main__'s
    from aquatox.p_audit import run as _run

    path, a, b, target = sys.argv[1:5]
    mode = sys.argv[5] if len(sys.argv) > 5 else None
    result = _run(path, datetime.fromisoformat(a), datetime.fromisoformat(b), mode)
    with open(target, "w", newline="") as fh:
        json.dump(result, fh, indent=1, default=str)
    cat = result["categories_kg"]
    gain = result["mass_end_kg"] - result["mass_start_kg"] - cat.get("rk_external", 0.0)
    print(f"P mass {result['mass_start_kg']:.0f} -> {result['mass_end_kg']:.0f} kg; "
          f"load - loss {cat.get('rk_external', 0.0):.0f}; unexplained {gain:.0f}; "
          f"clamp {cat.get('clamp', 0.0):.0f}")
