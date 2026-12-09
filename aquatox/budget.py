# aquatox/budget.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Packet R1.6: the complete N and P budget of a run.

    b = budget.start(); sim.run(...); budget.stop(); b.summary()

The P side is the P audit (``aquatox.p_audit``, packet H12) unchanged; this
module adds the same accounting for N and condenses both into one budget
per nutrient, kg over the run:

``load_kg``      everything entering: loadings of the dissolved forms,
                 detritus and organisms, and for N fixation by cyanobacteria
                 (their photosynthesis takes N from N2, not the water)
``losses_kg``    everything leaving: washout, burial out of the diagenesis
                 bed's layer 2 or into a buried detritus pool
                 (``burial: <pool>``; the pool, g/m2, is not lake mass,
                 State.inc:4467), fishing, insect emergence, and for N
                 denitrification in the water column and in layer 2
``layer1_kg``    the steady-state diagenesis layer 1: the change CalculateSOD
                 sets at each step start (L1 PO4, NH4, NO3), plus what flows
                 through the layer while it is held (its would-be
                 derivative); its N denitrification is a loss. Windows
                 leaves this layer out of its mass balance (State.inc:4519);
                 it is a term here, so the budget closes without the
                 separate audit
``layer1_exchange_kg`` the second part of ``layer1_kg`` alone (packet
                 R3.8): what the held layer gives the rest of the lake, ~0
                 when its steady solve and the derivatives use the same
                 coefficients. In Aquatox mode while stratified it does not
                 (Windows' shared W12/KL12, ``diagenesis.share_mixing``):
                 then it is the mass the steady layer 1 creates, Windows'
                 P MB Test drift
``created_kg``   states below zero set to zero at a step start
                 (CheckZeroState): mass the model adds
``other_kg``     dilution / concentration at a volume change, the run's
                 volume read back after each day, stratification events
``change_kg``    mass at the end - mass at the start (water, sediment
                 detritus, organisms, the diagenesis bed)
``residual_kg``  change - (load - losses + layer1 + created + other): what
                 no term explains; ~0 when the accounting is complete
``by_year``      per calendar year of the run (packet CAL2a F1): mass at
                 the start and end, load, losses, created and every term,
                 kg. Fishing is booked per organism
                 (``fishing: animals: <name>``)

Diagnosis only: every hook reads, none writes a state, so a run with the
budget on is bit-identical to one without (tested). Aquatox mode's own
outputs, Windows' MB-test columns among them, are untouched.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

from . import p_audit as _pa
from . import p_ledger as _pl

N_STATES_DIAGENESIS = ("Ammonia", "NO3", "PON_G1", "PON_G2", "PON_G3")


def start() -> "Budget":
    _pa.ACTIVE = Budget()
    return _pa.ACTIVE


def stop() -> None:
    _pa.ACTIVE = None


def n_content_and_volume(sv, env):
    """(g N per unit of the state, m3 it fills) or None, as
    ``p_ledger.p_content_and_volume`` for P."""
    from . import classify as _classify
    from .diagenesis import diagenesis_volume
    from .nutrient_cycling import organism_ratio
    from .state import Animal, Detritus, Plant

    kind = getattr(getattr(sv, "structure", None), "kind", None)
    if kind in (_classify.KIND_NITRATE, _classify.KIND_AMMONIA):
        return 1.0, env.seg_volume()
    if kind == _classify.KIND_DIAGENESIS and env.diagenesis is not None:
        if sv.name[3:] in N_STATES_DIAGENESIS:
            layer = 1 if sv.name.startswith("L1") else 2
            return 1.0, diagenesis_volume(env, env.diagenesis, layer)
        return None
    if isinstance(sv, Detritus) and sv.layer == "buried":
        return None                 # g/m2, not lake mass (State.inc:4467; CAL2b B1)
    if isinstance(sv, (Detritus, Plant, Animal)):
        ratio = organism_ratio(sv, env, "N")
        if ratio:
            return ratio, env.seg_volume()
    return None


class _NLedger:
    """The N side's mass, step-start sets, clamps and external fluxes."""

    def __init__(self) -> None:
        self.cat: Dict[str, float] = defaultdict(float)
        self.ext: Dict[str, float] = defaultdict(float)
        self.set_by_state: Dict[str, float] = defaultdict(float)
        self.clamp_by_state: Dict[str, float] = defaultdict(float)
        self.mass_start: Optional[float] = None
        self.mass_end: Optional[float] = None
        self._last_day_end: Optional[float] = None
        self._lay = None

    @staticmethod
    def layout(state_vars, segment_envs):
        out = []
        for lo, hi, env in segment_envs:
            seg = _pa.seg_label(env)
            for i in range(lo, hi):
                nv = n_content_and_volume(state_vars[i], env)
                if nv is not None and nv[0]:
                    out.append((i, nv[0], nv[1], seg, state_vars[i].name))
        return out

    @staticmethod
    def mass(lay, y) -> float:
        return sum(r * y[i] * v for i, r, v, *_ in lay) * 1e-3

    def book_clamp(self, lay, y) -> None:
        for i, r, v, seg, name in lay:
            if y[i] < 0:
                kg = -y[i] * r * v * 1e-3
                self.cat["clamp"] += kg
                self.clamp_by_state[f"{seg}:{name}"] += kg


class SegmentBook:
    """The budget of each segment of a linked run, P and N (kg): its mass,
    its external terms (as the lake's, booked where they happen), the
    washin it receives over the links (``on_coupling``, as the solver adds
    it), clamps, step-start sets, dilution, the volume read back, events
    and its own Runge-Kutta residual (the change no booked term explains;
    ~0 when every transfer is booked). Kept only in a linked run (labels
    ``<id>/epi|hypo``, ``p_audit.seg_label``); the epilimnion and the
    hypolimnion of a segment are booked together."""

    def __init__(self) -> None:
        self.terms: Dict[str, Dict[str, Dict[str, float]]] = {}
        self.mass_start: Dict[str, Dict[str, float]] = {}
        self.mass_end: Dict[str, Dict[str, float]] = {}
        self._last_end: Dict[str, Dict[str, float]] = {}
        self.active = False

    def _t(self, seg, nut):
        return self.terms.setdefault(seg, {"P": defaultdict(float), "N": defaultdict(float)})[nut]

    @staticmethod
    def masses(lay_p, lay_n, y) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for i, r, v, pool, label, name in lay_p:
            seg = _pa.link_of(label)
            if seg is not None:
                d = out.setdefault(seg, {"P": 0.0, "N": 0.0})
                d["P"] += r * y[i] * v * 1e-3
        for i, r, v, label, name in lay_n:
            seg = _pa.link_of(label)
            if seg is not None:
                d = out.setdefault(seg, {"P": 0.0, "N": 0.0})
                d["N"] += r * y[i] * v * 1e-3
        return out

    def clamp(self, lay_p, lay_n, y) -> None:
        for nut, lay in (("P", [(i, r, v, label) for i, r, v, _, label, _ in lay_p]),
                         ("N", [(i, r, v, label) for i, r, v, label, _ in lay_n])):
            for i, r, v, label in lay:
                seg = _pa.link_of(label)
                if seg is not None and y[i] < 0:
                    self._t(seg, nut)["created (clamp)"] += -y[i] * r * v * 1e-3

    def begin_day(self, lay_p, lay_n, y) -> None:
        m = self.masses(lay_p, lay_n, y)
        if m:
            self.active = True
        for seg, x in m.items():
            self.mass_start.setdefault(seg, dict(x))
            last = self._last_end.get(seg)
            if last is not None:
                for nut in ("P", "N"):
                    self._t(seg, nut)["events"] += x[nut] - last[nut]

    def end_day(self, m_old: Dict[str, Dict[str, float]], m_new: Dict[str, Dict[str, float]]) -> None:
        for seg, x in m_new.items():
            for nut in ("P", "N"):
                self._t(seg, nut)["volume_update"] += x[nut] - m_old.get(seg, {}).get(nut, 0.0)
            self._last_end[seg] = dict(x)
            self.mass_end[seg] = dict(x)

    def step_start_set(self, label, nut, kg) -> None:
        seg = _pa.link_of(label)
        if seg is not None:
            self._t(seg, nut)["step_start_set"] += kg

    def end_step(self, lay_p, lay_n, y_start, y_out, y_diluted, h, stages) -> None:
        from .solver import _C
        start = self.masses(lay_p, lay_n, y_start)
        out = self.masses(lay_p, lay_n, y_out)
        dil = self.masses(lay_p, lay_n, y_diluted)
        dm = {seg: {nut: x[nut] - start.get(seg, {}).get(nut, 0.0) for nut in x} for seg, x in out.items()}
        booked: Dict[str, Dict[str, float]] = {}
        for c, call in zip(_C, stages):
            if not c:
                continue
            w = h * c * 1e-3
            for rec in call["segments"]:
                seg = _pa.link_of(rec.get("seg", ""))
                if seg is None:
                    continue
                b = booked.setdefault(seg, {"P": 0.0, "N": 0.0})
                for nut, key in (("P", "ext"), ("N", "n_ext")):
                    for k, x in rec.get(key, {}).items():
                        self._t(seg, nut)[k] += w * x
                        b[nut] += w * x
                for nut, key in (("P", "p_l1"), ("N", "n_l1")):
                    x = rec.get(key, 0.0)
                    if x:
                        self._t(seg, nut)["layer1_exchange"] += w * x
                        b[nut] += w * x
                for nut, x in (rec.get("washin") or {}).items():
                    self._t(seg, nut)["washin: cascade"] += w * x
                    b[nut] += w * x
            for seg, x in (call.get("coupling") or {}).items():
                b = booked.setdefault(seg, {"P": 0.0, "N": 0.0})
                for nut in ("P", "N"):
                    self._t(seg, nut)["washin: links"] += w * x[nut]
                    b[nut] += w * x[nut]
            # A linked stratified pair: the epilimnion segment's sinking into
            # the hypolimnion segment (aquatox.linked_strat), out of one and
            # into the other; the two cancel in the lake.
            for seg, x in (call.get("vertical") or {}).items():
                b = booked.setdefault(seg, {"P": 0.0, "N": 0.0})
                for nut in ("P", "N"):
                    self._t(seg, nut)["stratified pair: exchange"] += w * x[nut]
                    b[nut] += w * x[nut]
        for seg, d in dm.items():
            for nut in ("P", "N"):
                self._t(seg, nut)["rk_residual"] += d[nut] - booked.get(seg, {}).get(nut, 0.0)
                self._t(seg, nut)["dilution"] += dil[seg][nut] - out[seg][nut]

    def summary(self) -> Dict[str, dict]:
        """Per segment and nutrient: mass start/end, change, every term, the
        closure (change - sum of terms; ~0, a check of the bookkeeping) and
        the lake-relevant totals: load, washout (all its discharge, to the
        outlet and to other segments), washin."""
        out: Dict[str, dict] = {}
        for seg in sorted(self.terms):
            out[seg] = {}
            for nut in ("P", "N"):
                t = dict(sorted(self.terms[seg][nut].items()))
                m0 = self.mass_start.get(seg, {}).get(nut)
                m1 = self.mass_end.get(seg, {}).get(nut)
                change = (m1 - m0) if m0 is not None and m1 is not None else None
                load = sum(x for k, x in t.items() if (k.startswith("load") or k == "N fixation"))
                washout = sum(x for k, x in t.items() if k.startswith("washout"))
                out[seg][nut] = {
                    "mass_start_kg": m0, "mass_end_kg": m1, "change_kg": change,
                    "load_kg": load, "washout_kg": washout,
                    "washin_kg": sum(x for k, x in t.items() if k.startswith("washin")),
                    "created_kg": t.get("created (clamp)", 0.0), "rk_residual_kg": t.get("rk_residual", 0.0),
                    "closure_kg": (change - sum(t.values())) if change is not None else None,
                    "terms_kg": t}
        return out


def lake_from_segments(segments: Dict[str, dict]) -> Dict[str, dict]:
    """The lake's budget from its segments': loads and the sinks summed,
    the outflow = all washout - all washin (what leaves through the outlets,
    plus what a link does not hand on: a state with no washin)."""
    out = {}
    for nut in ("P", "N"):
        rows = [x[nut] for x in segments.values()]
        terms: Dict[str, float] = defaultdict(float)
        for r in rows:
            for k, x in r["terms_kg"].items():
                terms[k] += x
        load = sum(r["load_kg"] for r in rows)
        outflow = -(sum(r["washout_kg"] for r in rows) + sum(r["washin_kg"] for r in rows))
        m0 = sum(r["mass_start_kg"] or 0.0 for r in rows)
        m1 = sum(r["mass_end_kg"] or 0.0 for r in rows)
        out[nut] = {"load_kg": load, "outflow_kg": outflow, "retention": (1 - outflow / load) if load else None,
                    "mass_start_kg": m0, "mass_end_kg": m1, "change_kg": m1 - m0,
                    "created_kg": terms.get("created (clamp)", 0.0),
                    "rk_residual_kg": terms.get("rk_residual", 0.0),
                    "terms_kg": dict(sorted(terms.items()))}
    return out


class Budget(_pa.Audit):
    def __init__(self) -> None:
        super().__init__()
        self.n = _NLedger()
        self.p_mass_start: Optional[float] = None
        #: year -> cumulative totals at the end of its last day, and the masses at its start
        self._year_end: Dict[int, dict] = {}
        self._year_start: Dict[int, dict] = {}
        #: per day: (t, {"P"|"N": (mass_end, cumulative ext, cumulative clamp)}),
        #: for ``windows_columns`` (packet R2 A1)
        self.daily: List[tuple] = []
        #: a linked run's segments (``SegmentBook``), empty otherwise
        self.seg = SegmentBook()

    # -- day ---------------------------------------------------------------
    def begin_day(self, t, state_vars, segment_envs, y) -> None:
        super().begin_day(t, state_vars, segment_envs, y)
        if self.p_mass_start is None:
            self.p_mass_start = self._day["mass_start"]
        lay = self.n.layout(state_vars, segment_envs)
        m = self.n.mass(lay, y)
        if self.n.mass_start is None:
            self.n.mass_start = m
        self._year_start.setdefault(t.year, {"P": self._day["mass_start"], "N": m})
        if self.n._last_day_end is not None:
            self.n.cat["events"] += m - self.n._last_day_end
        self.seg.begin_day(self.layout(state_vars, segment_envs), lay, y)

    def end_day(self, state_vars, segment_envs, y, volume_index, envs) -> None:
        lay = self.n.layout(state_vars, segment_envs)
        self.n.book_clamp(lay, y)
        y_pos = [0.0 if v < 0 else v for v in y]
        m_old = self.n.mass(lay, y_pos)
        if self.seg.active:
            lay_p = self.layout(state_vars, segment_envs)
            self.seg.clamp(lay_p, lay, y)
            seg_old = self.seg.masses(lay_p, lay, y_pos)
        saved = []
        for index, held_by in _pa.volume_pairs(volume_index, envs):
            for env in held_by:
                saved.append((env, env.volume))
                env.volume = y_pos[index]
        try:
            lay_new = self.n.layout(state_vars, segment_envs)
            m = self.n.mass(lay_new, y_pos)
            if self.seg.active:
                self.seg.end_day(seg_old, self.seg.masses(self.layout(state_vars, segment_envs), lay_new, y_pos))
        finally:
            for env, v in saved:
                env.volume = v
        self.n.cat["volume_update"] += m - m_old
        self.n._last_day_end = self.n.mass_end = m
        super().end_day(state_vars, segment_envs, y, volume_index, envs)
        self._year_end[self.days[-1]["t"].year] = {
            "P": {"ext": dict(self.ext), "clamp": self.cat.get("clamp", 0.0), "mass": self.days[-1]["mass_end"]},
            "N": {"ext": dict(self.n.ext), "clamp": self.n.cat.get("clamp", 0.0), "mass": m}}
        self.daily.append((self.days[-1]["t"], {
            "P": (self.days[-1]["mass_end"], dict(self.ext), self.cat.get("clamp", 0.0)),
            "N": (m, dict(self.n.ext), self.n.cat.get("clamp", 0.0))}))

    # -- step --------------------------------------------------------------
    def begin_step(self, state_vars, segment_envs, y) -> None:
        self.n._lay = self.n.layout(state_vars, segment_envs)
        self.n.book_clamp(self.n._lay, y)
        super().begin_step(state_vars, segment_envs, y)
        if self.seg.active:
            self.seg.clamp(self._lay, self.n._lay, y)

    def wrap_step_start(self, hook):
        def on_step_start(t_days, y):
            expecting = self._expect_start
            out = hook(t_days, y)
            if expecting:
                self._expect_start = False
                for i, r, v, pool, seg, name in self._lay:
                    d = (out[i] - y[i]) * r * v * 1e-3
                    if d:
                        self.cat["step_start_set"] += d
                        self.set_by_state[f"{seg}:{name}"] += d
                        self.seg.step_start_set(seg, "P", d)
                for i, r, v, seg, name in self.n._lay or []:
                    d = (out[i] - y[i]) * r * v * 1e-3
                    if d:
                        self.n.cat["step_start_set"] += d
                        self.n.set_by_state[f"{seg}:{name}"] += d
                        self.seg.step_start_set(seg, "N", d)
            return out
        return on_step_start

    def end_step(self, y_start, y_out, y_diluted, h: float) -> None:
        from .solver import _C
        stages = self._calls[-6:]
        super().end_step(y_start, y_out, y_diluted, h)
        # P: the steady layer 1's exchange, out of the audit's rate residual
        p_l1 = sum(h * c * 1e-3 * rec.get("p_l1", 0.0)
                   for c, call in zip(_C, stages) if c for rec in call["segments"])
        self.cat["layer1_exchange"] += p_l1
        self.cat["rk_residual"] -= p_l1
        lay = self.n._lay
        dm = self.n.mass(lay, y_out) - self.n.mass(lay, y_start)
        ext: Dict[str, float] = defaultdict(float)
        l1 = 0.0
        for c, call in zip(_C, stages):
            if not c:
                continue
            w = h * c * 1e-3
            for rec in call["segments"]:
                for k, x in rec.get("n_ext", {}).items():
                    ext[k] += w * x
                l1 += w * rec.get("n_l1", 0.0)
        self.n.cat["layer1_exchange"] += l1
        total = sum(ext.values()) + l1
        self.n.cat["rk_external"] += total
        self.n.cat["rk_residual"] += dm - total
        for k, x in ext.items():
            self.n.ext[k] += x
        self.n.cat["dilution"] += self.n.mass(lay, y_diluted) - self.n.mass(lay, y_out)
        if self.seg.active:
            self.seg.end_step(self._lay, lay, y_start, y_out, y_diluted, h, stages)

    def on_coupling(self, out, offsets, block_names, state_vars, segment_envs) -> None:
        """The washin the solver adds to each linked segment's states in this
        derivative evaluation (``{block: {state: g/m3/d}}``), as P and N
        mass rates per segment (g/d), for ``end_step``'s stage weights."""
        if self._call is None:
            return
        book = self._call.setdefault("coupling", {})
        vertical = getattr(out, "vertical", None) or {}
        vert_added, vert_internal = vertical.get("added", {}), vertical.get("internal", {})
        if vert_added or vert_internal:
            vbook = self._call.setdefault("vertical", {})
            for index, rates in list(vert_added.items()) + list(vert_internal.items()):
                self._book_rates(vbook, index, rates, offsets, block_names, state_vars, segment_envs)
        for index, extra in out.items():
            lo, _ = offsets[index]
            arrived = vert_added.get(index, {})
            for k, name in enumerate(block_names[index]):
                rate = extra.get(name)
                if rate and name in arrived:
                    rate -= arrived[name]          # the sinking, booked above
                if not rate:
                    continue
                gi = lo + k
                env = next((e for a, b, e in segment_envs if a <= gi < b), None)
                if env is None:
                    continue
                seg = _pa.link_of(_pa.seg_label(env))
                if seg is None:
                    continue
                sv = state_vars[gi]
                b = book.setdefault(seg, {"P": 0.0, "N": 0.0})
                pv = _pl.p_content_and_volume(sv, env)
                if pv is not None and pv[0]:
                    b["P"] += rate * pv[0] * pv[1]
                nv = n_content_and_volume(sv, env)
                if nv is not None and nv[0]:
                    b["N"] += rate * nv[0] * nv[1]

    @staticmethod
    def _book_rates(book, index, rates, offsets, block_names, state_vars, segment_envs) -> None:
        """``rates`` (g/m3/d by state name) of block ``index`` as P and N mass
        rates (g/d) of its segment, added into ``book``."""
        lo, _ = offsets[index]
        for k, name in enumerate(block_names[index]):
            rate = rates.get(name)
            if not rate:
                continue
            gi = lo + k
            env = next((e for a, b, e in segment_envs if a <= gi < b), None)
            if env is None:
                continue
            seg = _pa.link_of(_pa.seg_label(env))
            if seg is None:
                continue
            sv = state_vars[gi]
            b = book.setdefault(seg, {"P": 0.0, "N": 0.0})
            pv = _pl.p_content_and_volume(sv, env)
            if pv is not None and pv[0]:
                b["P"] += rate * pv[0] * pv[1]
            nv = n_content_and_volume(sv, env)
            if nv is not None and nv[0]:
                b["N"] += rate * nv[0] * nv[1]

    # -- rate evaluation ---------------------------------------------------
    def on_eval(self, seg_vars, seg_env, when, rates, parts, biota_p, biota_n=None) -> None:
        super().on_eval(seg_vars, seg_env, when, rates, parts, biota_p, biota_n)
        if self._call is None or not self._call["segments"]:
            return
        from . import classify as _classify
        from . import nutrient_cycling as _nc
        from .state import Animal, Detritus, Nitrate, Plant

        ext: Dict[str, float] = defaultdict(float)
        washout = getattr(seg_env, "washout", {}) or {}
        losses = getattr(seg_env, "organism_losses", {}) or {}
        for sv in seg_vars:
            nv = n_content_and_volume(sv, seg_env)
            if nv is None or not nv[0]:
                continue
            r, v = nv
            kind = getattr(getattr(sv, "structure", None), "kind", None)
            if kind in (_classify.KIND_NITRATE, _classify.KIND_AMMONIA):
                ext[f"load: {kind}"] += _nc.nutrient_loading(sv, when, seg_env, seg_vars) * v
                if isinstance(sv, Nitrate):
                    ext["denitrification: water"] -= _water_denitrification(sv, seg_vars, seg_env) * v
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
                if isinstance(sv, Plant) and sv.params is not None and sv.params.n2org:
                    if _nc._is_fixing_n(sv, seg_vars, seg_env):
                        ext["N fixation"] += (rec.get("photosynthesis", 0.0) or 0.0) * sv.params.n2org * v
            if sv.name in washout:
                # the P audit's pool_of names nitrate and ammonia "diagenesis"
                pool = ("dissolved" if kind in (_classify.KIND_NITRATE, _classify.KIND_AMMONIA)
                        else _pa.pool_of(sv).split(':')[0])
                ext[f"washout: {pool}"] -= washout[sv.name] * r * v
        for key, x in _pl.burial_terms(seg_vars, seg_env, n_content_and_volume).items():
            ext[key] += x
        l1 = l1_p = 0.0
        diag = getattr(seg_env, "diagenesis", None)
        if diag is not None:
            from .diagenesis import _states, _temperature, denit_rate, diagenesis_volume, mass_transfer
            st = _states(seg_vars, seg_env)
            w2, h1, h2 = diag.p("w2"), diag.p("H1"), diag.p("H2")
            vol1 = diagenesis_volume(seg_env, diag, 1)
            vol2 = diagenesis_volume(seg_env, diag, 2)
            temp = _temperature(seg_env, st)
            for sv in seg_vars:
                if sv.name.startswith("L2 ") and sv.name[3:] in N_STATES_DIAGENESIS:
                    ext["burial: diagenesis L2"] -= w2 / h2 * sv.value * vol2
                    if sv.name == "L2 NO3":
                        ext["denitrification: diagenesis L2"] -= denit_rate(diag, 2, temp) * sv.value / h2 * vol2
            no3_1 = next((sv.value for sv in seg_vars if sv.name == "L1 NO3"), None)
            if no3_1 is not None:
                if (not diag.steady_state and diag.l1_frozen is not None
                        and diag.l1_denitr_g_d is not None):
                    # packet R4, exponential layer 1: what coupled_rates applied
                    # (step-mean NO3, step-start s), not the stage state's
                    denitr1 = diag.l1_denitr_g_d
                else:
                    s = mass_transfer(diag, st.water_value("oxygen"))
                    denitr1 = denit_rate(diag, 1, temp) / s * no3_1 / h1 * vol1
                ext["denitrification: diagenesis L1"] -= denitr1
                if diag.steady_state:
                    # held steady, layer 1 still denitrifies what flows in from the
                    # water (booked above); its would-be derivative, ~0 at steady
                    # state, is what it lends to or takes from the rest
                    l1, l1_p = _steady_layer1_exchange(diag, seg_vars, seg_env, vol1)
            elif diag.steady_state:
                l1, l1_p = _steady_layer1_exchange(diag, seg_vars, seg_env, vol1)
        # a cascade link's washin (env.washin, part of the rates): booked
        # per segment only (SegmentBook), mass rates g/d
        part = parts.get("washin")
        if isinstance(part, dict) and part:
            wp = wn = 0.0
            for sv in seg_vars:
                x = part.get(sv.name)
                if not x:
                    continue
                pv = _pl.p_content_and_volume(sv, seg_env)
                if pv is not None and pv[0]:
                    wp += x * pv[0] * pv[1]
                nv = n_content_and_volume(sv, seg_env)
                if nv is not None and nv[0]:
                    wn += x * nv[0] * nv[1]
            self._call["segments"][-1]["washin"] = {"P": wp, "N": wn}
        self._call["segments"][-1]["n_ext"] = dict(ext)
        self._call["segments"][-1]["n_l1"] = l1
        self._call["segments"][-1]["p_l1"] = l1_p

    # -- report ------------------------------------------------------------
    def summary(self) -> dict:
        out = super().summary()
        p_cat, n_cat = out["categories_kg"], dict(self.n.cat)
        out["budget"] = {
            "P": _condense(p_cat, out["external_kg"], self.p_mass_start,
                           self.days[-1]["mass_end"] if self.days else None),
            "N": _condense(n_cat, dict(self.n.ext), self.n.mass_start, self.n.mass_end),
        }
        for nut in ("P", "N"):
            out["budget"][nut]["by_year"] = self._by_year(nut)
        out["n_categories_kg"] = n_cat
        out["n_external_kg"] = dict(self.n.ext)
        out["n_step_start_set_by_state_kg"] = dict(self.n.set_by_state)
        out["n_clamp_by_state_kg"] = dict(self.n.clamp_by_state)
        if self.seg.active:
            out["segments"] = self.seg.summary()
            out["lake_from_segments"] = lake_from_segments(out["segments"])
        return out


    def _by_year(self, nut: str) -> Dict[str, dict]:
        out: Dict[str, dict] = {}
        prev = {"ext": {}, "clamp": 0.0}
        for year in sorted(self._year_end):
            end = self._year_end[year][nut]
            terms = {k: x - prev["ext"].get(k, 0.0) for k, x in end["ext"].items()}
            load = sum(x for k, x in terms.items() if x > 0 and (k.startswith("load") or k == "N fixation"))
            gains_other = sum(x for k, x in terms.items() if x > 0 and not (k.startswith("load") or k == "N fixation"))
            out[str(year)] = {
                "mass_start_kg": self._year_start[year][nut], "mass_end_kg": end["mass"],
                "load_kg": load, "losses_kg": -sum(x for x in terms.values() if x < 0) - gains_other,
                "created_kg": end["clamp"] - prev["clamp"], "terms_kg": dict(sorted(terms.items()))}
            prev = end
        return out


def _steady_layer1_exchange(diag, seg_vars, env, vol1):
    """(g N/d, g P/d) the steady-state layer 1 gives the rest of the system
    (for N beyond its denitrification). Its ammonia, nitrate and phosphate
    are held at CalculateSOD's values through the step (no derivative: ``coupled_rates``' ``if not
    steady``), so the imbalance of what flows through it -- the derivative
    it would have had, ~0 when the steady state holds -- appears nowhere
    else; its sign turned, computed from ``coupled_rates`` on a copy of the
    model told it is not steady (the copy takes the call's only side
    effect, ``model.last``). The caller books layer 1's denitrification as
    a loss: the would-be derivative already counts it as an outflow, so
    exchange + loss together are the layer's net intake."""
    import copy
    from . import diagenesis as _dg
    probe = copy.copy(diag)
    probe.steady_state = False
    rates = _dg.coupled_rates(probe, seg_vars, env)
    return (-(rates.get("L1 Ammonia", 0.0) + rates.get("L1 NO3", 0.0)) * vol1,
            -rates.get("L1 PO4", 0.0) * vol1)


def _water_denitrification(no3, seg_vars, env) -> float:
    """The nitrate's own denitrification term, g N/m3/d, as Nitrate.rate
    computes it (state.py)."""
    from . import classify as _classify
    from . import nutrient_cycling as _nc
    from .state import _find_driver_value
    oxygen = _nc._find(seg_vars, _classify.KIND_OXYGEN)
    temp = _find_driver_value(seg_vars, "temperature")
    ph = _find_driver_value(seg_vars, "ph")
    if temp is None or ph is None:
        return 0.0
    return _nc.denitrification(no3.value, oxygen.value if oxygen is not None else None, temp, ph,
                               env.k_denitri)


def _condense(cat: Dict[str, float], ext: Dict[str, float], m0, m1) -> dict:
    load = sum(x for k, x in ext.items() if x > 0 and (k.startswith("load") or k == "N fixation"))
    gains_other = sum(x for k, x in ext.items() if x > 0 and not (k.startswith("load") or k == "N fixation"))
    losses = -sum(x for x in ext.values() if x < 0) - gains_other
    change = (m1 - m0) if (m0 is not None and m1 is not None) else None
    layer1 = cat.get("step_start_set", 0.0) + cat.get("layer1_exchange", 0.0)
    created = cat.get("clamp", 0.0)
    other = cat.get("dilution", 0.0) + cat.get("volume_update", 0.0) + cat.get("events", 0.0)
    residual = None if change is None else change - (load - losses + layer1 + created + other)
    return {"load_kg": load, "losses_kg": losses, "layer1_kg": layer1, "created_kg": created,
            "layer1_exchange_kg": cat.get("layer1_exchange", 0.0),
            "other_kg": other, "change_kg": change, "residual_kg": residual,
            "mass_start_kg": m0, "mass_end_kg": m1,
            "terms_kg": {k: x for k, x in sorted(ext.items())}}


#: ``windows_columns``: the columns, named as Windows AQUATOX 3.2 names its
#: mass-balance outputs (CLAUDE.md 5.111), kg, cumulative from the start.
#: ``Created`` has no Windows column (3.2 does not book the clamp).
WINDOWS_COLUMNS = ("Tot. Mass", "Tot. Load", "Tot. Loss", "Burial", "Loss Fishing", "Loss EmergeI",
                   "Created (port)", "MB Test")


def _loads_losses(ext: Dict[str, float]) -> tuple:
    load = sum(x for k, x in ext.items() if x > 0 and (k.startswith("load") or k == "N fixation"))
    gains_other = sum(x for k, x in ext.items() if x > 0 and not (k.startswith("load") or k == "N fixation"))
    losses = -sum(x for x in ext.values() if x < 0) - gains_other
    return load, losses


def windows_columns(b: "Budget") -> Dict[object, Dict[str, float]]:
    """Date -> {"P Tot. Mass": kg, ...} for P and N: lake mass, cumulative
    load, loss (washout, burial, fishing, emergence; N also
    denitrification), burial, fishing, emergence, created P/N, and
    ``MB Test`` = mass + loss - load, Windows' own check (constant when the
    books close; here it also moves by the layer-1 and other terms of
    ``summary``, which Windows does not book). The values at the end of day
    t are put on day t + 1, as Windows writes a day's row at its start
    (CLAUDE.md 5.111); the first day carries the start mass and zeros. N
    adds ``N Loss Denitrif.``. Whole lake, also while stratified (Windows
    writes the epilimnion's mass then: compare on mixed days)."""
    from datetime import timedelta
    out: Dict[object, Dict[str, float]] = {}
    if not b.daily:
        return out
    first = b.daily[0][0]
    out[first] = {}
    for nut, m0 in (("P", b.p_mass_start), ("N", b.n.mass_start)):
        row = {f"{nut} {c}": 0.0 for c in WINDOWS_COLUMNS}
        row[f"{nut} Tot. Mass"] = row[f"{nut} MB Test"] = m0
        if nut == "N":
            row["N Loss Denitrif."] = 0.0
        out[first].update(row)
    for t, parts in b.daily:
        day = t + timedelta(days=1)
        row = out.setdefault(day, {})
        for nut, (mass, ext, clamp) in parts.items():
            load, losses = _loads_losses(ext)

            def neg(prefix):
                return -sum(x for k, x in ext.items() if k.startswith(prefix))
            row.update({f"{nut} Tot. Mass": mass, f"{nut} Tot. Load": load, f"{nut} Tot. Loss": losses,
                        f"{nut} Burial": neg("burial:"), f"{nut} Loss Fishing": neg("fishing:"),
                        f"{nut} Loss EmergeI": neg("emergence:"), f"{nut} Created (port)": clamp,
                        f"{nut} MB Test": mass + losses - load})
            if nut == "N":
                row["N Loss Denitrif."] = neg("denitrification:")
    return out
