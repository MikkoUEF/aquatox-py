# aquatox/solver.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: AQSTUDY.inc, global.pas, Numerical.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Adaptive Runge-Kutta integration, matching the original AQUATOX.

AQUATOX 3.2 Technical Documentation, section 2.1:

    "AQUATOX uses a very efficient fourth- and fifth-order Runge-Kutta
    integration routine with adaptive step size to solve the differential
    equations (Press et al., 1986, 1992). The routine uses the fifth-order
    solution to determine the error associated with the fourth-order
    solution; it decreases the step size [...] when rapid changes occur and
    increases the step size when there are slow changes"

That is the Cash-Karp embedded Runge-Kutta 4(5) pair with the step-size
controller from Numerical Recipes (``rkqs``). The permissible relative error
comes from the scenario file (``RelativeError``, typically 0.001 to 0.01), and
the user may instead demand a constant step (``UseFixStepSize`` with
``FixStepSize``). Both paths are implemented here.

The previous implementation used fixed-step explicit Euler at a step size
supplied on the command line, which is neither the documented method nor
driven by the scenario file.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

from . import detrital_formation as _detrital_formation
from . import diagenesis as _diagenesis
from . import sediment_layers as _sediment_layers
from . import nutrient_cycling as _nutrient_cycling
from . import oxygen as _oxygen
from . import toxicant as _toxicant
from . import ecotoxicology as _ecotoxicology
from . import p_audit as _p_audit

# --- Cash-Karp coefficients (Numerical Recipes, eq. 16.2.4-16.2.7) ---
_A = (0.0, 1 / 5, 3 / 10, 3 / 5, 1.0, 7 / 8)
_B: Tuple[Tuple[float, ...], ...] = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (3 / 10, -9 / 10, 6 / 5),
    (-11 / 54, 5 / 2, -70 / 27, 35 / 27),
    (1631 / 55296, 175 / 512, 575 / 13824, 44275 / 110592, 253 / 4096),
)
# Fifth-order solution weights.
_C = (37 / 378, 0.0, 250 / 621, 125 / 594, 0.0, 512 / 1771)
# Difference between fifth- and fourth-order weights -> the error estimate.
_DC = (
    37 / 378 - 2825 / 27648,
    0.0,
    250 / 621 - 18575 / 48384,
    125 / 594 - 13525 / 55296,
    -277 / 14336,
    512 / 1771 - 1 / 4,
)

# Step-size controller constants (Numerical Recipes ``rkqs``).
SAFETY = 0.9
P_GROW = -0.2
P_SHRINK = -0.25
ERR_CON = 1.89e-4
MAX_GROWTH = 5.0
MIN_SHRINK = 0.1
# Windows' Tiny (global.pas), added to every nonzero YScale (SetYScale).
TINY = 5.0e-19
# Windows' Tiny and VSmall (global.pas). TAQUATOXSegment's integrator sets
# every state below zero to zero before each step's first derivative, and
# below Tiny before each later Runge-Kutta stage (Numerical.inc
# CheckZeroStateAllSVs); a state it holds at zero is left out of the error
# test. CLAUDE.md 5.58.
STAGE_TINY = 5.0e-19
VSMALL = 1.0e-10

# Packet SX1 (Corrected mode only): a near-extinct organism whose loss rate
# makes its equation stiff stops controlling the step. An organism below
# STIFF_BIOMASS (mg/L) whose net loss rate lambda (1/d: minus the diagonal
# Jacobian element, by a finite difference at the step start) satisfies
# lambda x h >= STIFF_LAMBDA_H is moved over the step by the exact solution
# of dB/dt = S - lambda B with S and lambda frozen at the step start,
# B(h) = S/lambda + (B0 - S/lambda) exp(-lambda h) (for lambda h >= 5 that is
# input / loss within 0.7 %), held at its mean over the step in the
# Runge-Kutta stages, and left out of the error test. STIFF_LAMBDA_H is
# below the Cash-Karp stability edge (lambda x mean h = 4.0-4.6 measured
# while burbot limited every step of lake B 4, July 2014), so a stiff
# limiter qualifies; STIFF_BIOMASS keeps the rule to organisms too small
# to matter to anything else. Numerical settings, not model parameters.
# CLAUDE.md 5.122.
STIFF_BIOMASS = 1.0e-6
STIFF_LAMBDA_H = 2.0
STIFF_FD = 0.01         # relative perturbation of the finite difference

RateFn = Callable[[float, Sequence[float]], List[float]]

#: The step the current Runge-Kutta stages belong to, days (set by
#: ``cash_karp_step``): Corrected mode's availability guard limits uptake
#: over it (packet H13.4). Nothing else reads it.
CURRENT_STEP: List[float | None] = [None]


@dataclass
class StepResult:
    """Outcome of one accepted integration step."""

    t_end: float
    values: List[float]
    step_used: float
    step_next: float
    attempts: int
    # the states the step started from, after the clamp and the per-step
    # work (packet H12's audit)
    y_start: List[float] | None = None
    # packet R3.5: the component with the largest scaled error of the
    # accepted attempt, and of each rejected one
    limit_index: int | None = None
    rejected_limits: List[int] = field(default_factory=list)
    # packet SX1: the states moved by the quasi-steady rule in this step
    quasi_steady: List[int] = field(default_factory=list)


class SolverStats:
    """Packet R3.5: step statistics of a run, accumulated over every
    ``integrate_blocks`` call -- accepted and rejected steps, derivative
    evaluations, the step sizes (a histogram of 20 bins per decade, for the
    median and percentiles), the state variable that limited the step
    (largest scaled error) in accepted and in rejected attempts, and one
    row per reporting interval (start, steps, rejected, min and mean step).
    Diagnostics only: nothing in the integration reads it."""

    BINS_PER_DECADE = 20

    def __init__(self):
        self.accepted = 0
        self.rejected = 0
        self.evaluations = 0
        self.min_h = math.inf
        self.max_h = 0.0
        self.hist: Dict[int, int] = {}
        self.limit_accepted: Dict[str, int] = {}
        self.limit_rejected: Dict[str, int] = {}
        # packet SX1: accepted steps in which each state was moved by the
        # quasi-steady rule, and the finite-difference evaluations it cost
        self.quasi_steady: Dict[str, int] = {}
        self.stiff_checks = 0
        self.intervals: List[Tuple[object, int, int, float, float]] = []

    def step(self, h: float) -> None:
        self.accepted += 1
        self.min_h = min(self.min_h, h)
        self.max_h = max(self.max_h, h)
        if h > 0:
            b = math.floor(math.log10(h) * self.BINS_PER_DECADE)
            self.hist[b] = self.hist.get(b, 0) + 1

    def quantile(self, q: float) -> float:
        """The step size below which a fraction ``q`` of the accepted steps
        lie (bin centre; within 6 % of the exact value)."""
        n = sum(self.hist.values())
        if not n:
            return math.nan
        seen = 0
        for b in sorted(self.hist):
            seen += self.hist[b]
            if seen >= q * n:
                return 10 ** ((b + 0.5) / self.BINS_PER_DECADE)
        return self.max_h

    def summary(self, top: int = 10) -> Dict[str, object]:
        def ranked(d):
            total = sum(d.values()) or 1
            return [[k, v, round(v / total, 4)] for k, v in sorted(d.items(), key=lambda kv: -kv[1])[:top]]
        return {"accepted_steps": self.accepted, "rejected_steps": self.rejected,
                "derivative_evaluations": self.evaluations,
                "median_h": self.quantile(0.5), "p05_h": self.quantile(0.05),
                "min_h": self.min_h if self.accepted else math.nan, "max_h": self.max_h if self.accepted else math.nan,
                "limiting_accepted": ranked(self.limit_accepted), "limiting_rejected": ranked(self.limit_rejected),
                "quasi_steady": ranked(self.quasi_steady), "stiff_checks": self.stiff_checks}


def dilute_or_concentrate(y_prev: Sequence[float], y: List[float], volume_index: int | None,
                          indices: Sequence[int]) -> List[float]:
    """Perform_Dilute_or_Concentrate (AQSTUDY.inc :3940-3960), after an
    accepted step: every water-column state is divided by FracChange =
    NewVolume / Vol_Prev_Step, the derivatives having ignored the volume's
    change. CLAUDE.md 5.73."""
    if volume_index is None or not indices:
        return y
    previous, new = y_prev[volume_index], y[volume_index]
    if previous <= 0 or new <= 0 or new == previous:
        return y
    frac_change = new / previous
    y = list(y)
    for i in indices:
        y[i] = y[i] / frac_change
    return y


def zero_negative_states(y: Sequence[float], floor: float = 0.0) -> List[float]:
    """Windows' CheckZeroState: any state below ``floor`` becomes 0."""
    return [0.0 if value < floor else value for value in y]


def _step_start(f: RateFn, t: float, y: List[float]) -> List[float]:
    """Numerical.inc's per-step work before the first derivative (``If
    Step=1 then CalculateSOD``), when the rate function carries it."""
    hook = getattr(f, "on_step_start", None)
    return hook(t, y) if hook is not None else y


def cash_karp_step(
    f: RateFn, t: float, y: Sequence[float], h: float, zero_floor: bool = False,
    quasi: "Dict[int, Tuple[float, float]] | None" = None,
) -> Tuple[List[float], List[float]]:
    """One Cash-Karp step.

    Returns ``(y_fifth_order, error_estimate)`` where the error estimate is the
    difference between the fifth- and fourth-order solutions. With
    ``zero_floor`` the trial states of stages 2-6 are floored at Windows'
    Tiny (TryRKStep's CheckZeroStateAllSVs).

    ``quasi`` (packet SX1): ``{index: (lambda, S)}`` of states moved by the
    exact solution of dB/dt = S - lambda B over the step. Each stage sees
    such a state at its mean over the step and takes its rate as the
    constant (B(h) - B0)/h, so the result is B(h) with zero error, and the
    flows the other states draw from it in the stages (lambda x mean x h)
    equal its change less S h (as packet R4's layer 1, CLAUDE.md 5.122).
    """
    n = len(y)
    CURRENT_STEP[0] = h
    _diagenesis.L1_STEP[0] = h      # packet R4: the exponential layer 1's attempt
    held: Dict[int, Tuple[float, float]] = {}
    for i, (lam, source) in (quasi or {}).items():
        b_end, b_mean = quasi_steady_update(y[i], source, lam, h)
        held[i] = (b_mean, (b_end - y[i]) / h)
    k: List[List[float]] = []
    for stage in range(6):
        if stage == 0:
            y_stage = list(y)
        else:
            y_stage = list(y)
            for j, coeff in enumerate(_B[stage]):
                if coeff:
                    for i in range(n):
                        y_stage[i] += h * coeff * k[j][i]
            if zero_floor:
                y_stage = zero_negative_states(y_stage, STAGE_TINY)
        for i, (b_mean, _) in held.items():
            y_stage[i] = b_mean
        k_stage = list(f(t + _A[stage] * h, y_stage))
        for i, (_, rate) in held.items():
            k_stage[i] = rate
        k.append(k_stage)

    y_out = list(y)
    err = [0.0] * n
    for stage in range(6):
        c = _C[stage]
        dc = _DC[stage]
        if c:
            for i in range(n):
                y_out[i] += h * c * k[stage][i]
        if dc:
            for i in range(n):
                err[i] += h * dc * k[stage][i]
    for i in held:
        err[i] = 0.0
    return y_out, err


def quasi_steady_update(b0: float, source: float, lam: float, h: float) -> Tuple[float, float]:
    """Packet SX1: (B(h), mean of B over [0, h]) for dB/dt = S - lambda B
    with S and lambda constant, lambda > 0: B(t) = B* + (B0 - B*) e^(-lambda t),
    B* = S/lambda. For lambda h >= 5, B(h) is B* within 0.7 % of B0 - B*.
    A negative S (a linearisation that overshoots) is cut at a B of 0."""
    steady = max(0.0, source) / lam
    x = lam * h
    decay = math.exp(-x)
    # (1 - e^-x)/x, by its series for a tiny x
    phi = 1.0 - x / 2.0 if x < 1e-8 else -math.expm1(-x) / x
    return steady + (b0 - steady) * decay, steady + (b0 - steady) * phi


def adaptive_step(
    f: RateFn,
    t: float,
    y: Sequence[float],
    h_try: float,
    rel_error: float,
    min_step: float,
    h_max: float | None = None,
    stiff_watch: Sequence[int] = (),
    stats: "SolverStats | None" = None,
) -> StepResult:
    """Take one error-controlled step, shrinking until the estimate passes.

    Follows Numerical Recipes ``rkqs``: the error of each component is scaled
    by ``|y| + |h * dydx| + TINY`` so the tolerance acts as a relative error,
    and the step is retried at a smaller size until the scaled error is within
    tolerance. The step never shrinks below ``min_step``, matching the
    scenario file's ``MinStepSize``.

    ``stiff_watch`` (packet SX1, Corrected mode): organisms to test for the
    quasi-steady rule at this step (see STIFF_BIOMASS); empty, the step is
    exactly as before.
    """
    n = len(y)
    y = _step_start(f, t, zero_negative_states(y))
    # packet R4: the error-scale derivative of the exponential layer 1 is
    # taken over the step about to be tried
    _diagenesis.L1_STEP[0] = h_try if h_max is None else min(h_try, h_max)
    dydx = list(f(t, y))
    # Windows' SetYScale: 0 for a state at exactly zero, else
    # |State| + |dydx h| + Tiny; AdaptiveStep tests a component's error only
    # when |YScale| > VSmall (AQUATOX 3.2 Numerical.inc). CLAUDE.md 5.66.
    scale = [0.0 if y[i] == 0.0 else abs(y[i]) + abs(dydx[i] * h_try) + TINY for i in range(n)]

    h = h_try
    if h_max is not None:
        h = min(h, h_max)
    quasi = _quasi_steady_states(f, t, y, dydx, h, stiff_watch, stats) if stiff_watch else {}
    attempts = 0
    rejected: List[int] = []
    while True:
        attempts += 1
        y_out, err = cash_karp_step(f, t, y, h, zero_floor=True, quasi=quasi)
        err_max = 0.0
        limit = None
        for i in range(n):
            if scale[i] <= VSMALL or (y_out[i] < 0.0 and y[i] < VSMALL) or i in quasi:
                continue
            e = abs(err[i]) / scale[i]
            if e > err_max:
                err_max, limit = e, i
        err_max /= rel_error
        if err_max <= 1.0:
            break
        if h <= min_step:
            # Cannot refine further; accept and let the caller see it.
            break
        if limit is not None:
            rejected.append(limit)
        shrink = SAFETY * (err_max ** P_SHRINK)
        h = max(h * max(shrink, MIN_SHRINK), min_step)

    if err_max > ERR_CON:
        h_next = SAFETY * h * (err_max ** P_GROW)
    else:
        h_next = MAX_GROWTH * h
    h_next = min(h_next, MAX_GROWTH * h)
    if h_max is not None:
        h_next = min(h_next, h_max)
    return StepResult(t_end=t + h, values=y_out, step_used=h, step_next=h_next, attempts=attempts,
                      y_start=y, limit_index=limit, rejected_limits=rejected, quasi_steady=list(quasi))


def _quasi_steady_states(f: RateFn, t: float, y: Sequence[float], dydx: Sequence[float], h: float,
                         watch: Sequence[int], stats: "SolverStats | None") -> Dict[int, Tuple[float, float]]:
    """Packet SX1: ``{index: (lambda, S)}`` of the watched organisms that
    are below STIFF_BIOMASS and stiff over ``h`` (lambda h >= STIFF_LAMBDA_H).
    lambda = -d(dB/dt)/dB by a forward difference of the rate function in
    that state alone (one evaluation each, at the step start, before the
    stages: the budget audit and the cascade recorder read only the last
    six evaluations); S = dB/dt + lambda B, so the linearisation passes
    through this step's derivative."""
    out: Dict[int, Tuple[float, float]] = {}
    for i in watch:
        b = y[i]
        if not (0.0 < b < STIFF_BIOMASS):
            continue
        trial = list(y)
        trial[i] = b * (1.0 + STIFF_FD)
        if stats is not None:
            stats.stiff_checks += 1
            stats.evaluations += 1
        lam = -(f(t, trial)[i] - dydx[i]) / (b * STIFF_FD)
        if lam > 0.0 and lam * h >= STIFF_LAMBDA_H and math.isfinite(lam):
            out[i] = (lam, dydx[i] + lam * b)
    return out


@dataclass
class ODESolver:
    """Integrates the state variables between reporting instants.

    ``method`` selects the algorithm:

    - ``"RK45"`` (default): Cash-Karp adaptive Runge-Kutta 4(5), the method the
      technical documentation specifies.
    - ``"FixedStep"``: constant step of ``fix_step_size``, the file's
      ``UseFixStepSize`` option.
    - ``"Euler"``: the previous fixed-step explicit Euler, retained so old
      results can be reproduced.

    ``relative_error``, ``min_step_size`` and ``fix_step_size`` normally come
    straight from the scenario file's SetupRecord.
    """

    method: str = "RK45"
    relative_error: float = 0.001
    min_step_size: float = 1e-10
    fix_step_size: float = 0.1
    last_step_size: float | None = field(default=None, repr=False)
    step_attempts: int = field(default=0, repr=False)
    substeps: int = field(default=0, repr=False)
    stats: SolverStats = field(default_factory=SolverStats, repr=False)
    # packet SX1: the quasi-steady rule for stiff, near-extinct organisms
    # (Corrected mode only; False only to compare against the plain solver)
    quasi_steady_rule: bool = field(default=True, repr=False)
    # packet SX1: (index, name) of the organisms to test at the next step
    _stiff_watch: set = field(default_factory=set, repr=False)

    @classmethod
    def from_setup(cls, setup) -> "ODESolver":
        """Build a solver configured by a :class:`SetupRecord`."""
        return cls(
            method="FixedStep" if setup.use_fix_step_size else "RK45",
            relative_error=setup.relative_error,
            min_step_size=setup.min_step_size,
            fix_step_size=setup.fix_step_size,
        )

    # -- rate evaluation ------------------------------------------------
    @staticmethod
    def _make_rate_fn(state_vars, env, dt_hint: float, epoch, relative_error: float = 0.001) -> RateFn:
        """Wrap the state variables' ``rate()`` methods as f(t, y).

        The integrator works in days measured from ``epoch`` (the start of the
        current reporting interval), while ``rate()`` wants a datetime, so the
        offset is converted on each call.

        The state objects hold their own value, so evaluating an intermediate
        Runge-Kutta stage means writing the trial values in, calling ``rate``,
        and restoring the originals. The restore is unconditional so a raising
        ``rate`` cannot leave the model in a half-stepped state.
        """
        from datetime import timedelta

        # While stratified the list holds the epilimnion's states, then the
        # hypolimnion's (aquatox.hypolimnion); each segment's rates use its
        # own Environment, and the coupling terms are added after both.
        segments = [(state_vars, env)]
        if getattr(env, "split", False) and env.other is not None:
            n_epi = len(env.segment_states)
            segments = [(state_vars[:n_epi], env), (state_vars[n_epi:], env.other)]

        def segment_rates(seg_vars, seg_env, when) -> List[float]:
            # Environment quantities are computed once per evaluation
            # (Environment.eval_cache, packet P1.2), never across two.
            seg_env.eval_cache = {}
            try:
                return _segment_rates(seg_vars, seg_env, when)
            finally:
                seg_env.eval_cache = None

        def _segment_rates(seg_vars, seg_env, when) -> List[float]:
            if getattr(seg_env, "water_vol_zero", False) or _stage_water_zero(seg_env):
                # WaterVolZero: every derivative but the volume's is zero.
                volume_sv = getattr(seg_env, "volume_sv", None)
                return [sv.rate(when, dt_hint, seg_env, seg_vars) if sv is volume_sv else 0.0
                        for sv in seg_vars]
            diagenesis = getattr(seg_env, "diagenesis", None)
            sed_layers = getattr(seg_env, "sed_layers", None)
            # Chapter 9's effects of this stage (CLAUDE.md 5.82), read by
            # the food web, the organisms and the toxicant chain.
            _ecotoxicology.stage_effects(seg_vars, seg_env, when)
            audit = _p_audit.ACTIVE
            food_web_rates: Dict[str, float] = {}
            if seg_env.food_web is not None:
                food_web_rates = seg_env.food_web.compute_rates(when, dt_hint, seg_env, seg_vars)
            seg_env.food_web_rates = food_web_rates
            # Organisms record their losses during rate(); detrital
            # formation is routed after all of them have run.
            seg_env.organism_losses = {}
            seg_env.sink_to_hypo = {}
            seg_env.washout = {}
            rates = [
                sv.rate(when, dt_hint, seg_env, seg_vars) + food_web_rates.get(sv.name, 0.0)
                for sv in seg_vars
            ]
            coupled = _detrital_formation.formation_rates(seg_vars, seg_env)
            parts = None
            biota_p = biota_n = None
            if audit is not None:
                # packet H12: each source's terms kept apart, for the audit only
                parts = {"own + food web": list(rates), "detrital formation": dict(coupled)}
                biota_p, biota_n = {}, {}
            corrected = _modes.is_corrected(seg_env)
            uptake = [] if corrected else None
            biota = _nutrient_cycling.biota_rates(seg_vars, seg_env, biota_p, biota_n, uptake)
            if parts is not None:
                parts["organism nutrients"] = dict(biota)
            for name, rate in biota.items():
                coupled[name] = coupled.get(name, 0.0) + rate
            for name, rate in _oxygen.biota_rate(seg_vars, seg_env).items():
                coupled[name] = coupled.get(name, 0.0) + rate
            for name, rate in _oxygen.co2_biota_rate(seg_vars, seg_env).items():
                coupled[name] = coupled.get(name, 0.0) + rate
            if sed_layers is not None:
                sed_rates = _sediment_layers.coupled_rates(sed_layers, seg_vars, seg_env, when, dt_hint)
                if parts is not None:
                    parts["sed_layers"] = dict(sed_rates)
                for name, rate in sed_rates.items():
                    coupled[name] = coupled.get(name, 0.0) + rate
            if diagenesis is not None:
                seg_env._diag_t, seg_env._diag_dt = when, dt_hint
                diag_rates = _diagenesis.coupled_rates(diagenesis, seg_vars, seg_env)
                if parts is not None:
                    parts["diagenesis"] = dict(diag_rates)
                for name, rate in diag_rates.items():
                    coupled[name] = coupled.get(name, 0.0) + rate
            # The toxicant chain last: it reads every organism's recorded
            # losses and the food web's ingestion (CLAUDE.md 5.81).
            for name, rate in _toxicant.coupled_rates(seg_vars, seg_env, when, dt_hint).items():
                coupled[name] = coupled.get(name, 0.0) + rate
            # Linked mode (aquatox.linked, CLAUDE.md 5.86): what comes in
            # from upstream segments, and this evaluation's washout kept for
            # the segments downstream.
            washin = getattr(seg_env, "washin", None)
            if washin is not None:
                washin_rates = washin(when, seg_vars, seg_env)
                if parts is not None:
                    parts["washin"] = dict(washin_rates)
                for name, rate in washin_rates.items():
                    coupled[name] = coupled.get(name, 0.0) + rate
            stages = getattr(seg_env, "washout_stages", None)
            if stages is not None:
                # WashoutStep = Washout x SegVol of this evaluation.
                seg_volume = seg_env.seg_volume()
                stages.append({name: rate * seg_volume for name, rate in seg_env.washout.items()})
            if coupled:
                rates = [r + coupled.get(sv.name, 0.0) for sv, r in zip(seg_vars, rates)]
            if corrected:
                # packet H13.4: uptake limited by what the step finds
                guard = _corrected.availability_guard(
                    seg_vars, seg_env, rates, CURRENT_STEP[0] or dt_hint, uptake)
                if parts is not None:
                    parts["availability guard"] = guard
            if audit is not None:
                audit.on_eval(seg_vars, seg_env, when, rates, parts, biota_p, biota_n)
            return rates

        def f(t_days: float, y: Sequence[float]) -> List[float]:
            saved = [sv.value for sv in state_vars]
            try:
                for sv, value in zip(state_vars, y):
                    sv.value = value
                when = epoch + timedelta(days=t_days)
                if len(segments) == 1:
                    return segment_rates(state_vars, env, when)
                (epi_vars, epi_env), (hyp_vars, hyp_env) = segments
                epi_rates = segment_rates(epi_vars, epi_env, when)
                hyp_rates = segment_rates(hyp_vars, hyp_env, when)
                epi_x, hyp_x = _hypolimnion.exchange_rates(epi_env, hyp_env, epi_vars, hyp_vars)
                if _p_audit.ACTIVE is not None:
                    _p_audit.ACTIVE.on_exchange(epi_vars, epi_env, epi_x, hyp_vars, hyp_env, hyp_x)
                return (
                    [r + epi_x.get(sv.name, 0.0) for sv, r in zip(epi_vars, epi_rates)]
                    + [r + hyp_x.get(sv.name, 0.0) for sv, r in zip(hyp_vars, hyp_rates)]
                )
            finally:
                for sv, value in zip(state_vars, saved):
                    sv.value = value

        if any(
            getattr(seg_env, "diagenesis", None) is not None or getattr(seg_env, "sed_layers", None) is not None
            for _, seg_env in segments
        ):
            def on_step_start(t_days: float, y: Sequence[float]) -> List[float]:
                """Per-step work on this step's starting states, each
                segment on its own: CalculateSOD (its steady-state layer-1
                values come back in the returned states) and UpdateSedData."""
                saved = [sv.value for sv in state_vars]
                try:
                    for sv, value in zip(state_vars, y):
                        sv.value = value
                    for seg_vars, seg_env in segments:
                        sed_layers = getattr(seg_env, "sed_layers", None)
                        diagenesis = getattr(seg_env, "diagenesis", None)
                        if sed_layers is not None:
                            _sediment_layers.update_sed_data(sed_layers, seg_vars, seg_env)
                        if diagenesis is not None:
                            _diagenesis.calculate_sod(diagenesis, seg_vars, seg_env, relative_error)
                    if len(segments) == 2:
                        _diagenesis.share_mixing(segments[0][1], segments[1][1])
                    # packet R4: the exponential layer 1's step-start
                    # coefficients, after both CalculateSODs and the sharing
                    for seg_vars, seg_env in segments:
                        diagenesis = getattr(seg_env, "diagenesis", None)
                        if diagenesis is not None:
                            _diagenesis.freeze_layer1(diagenesis, seg_vars, seg_env)
                    return [sv.value for sv in state_vars]
                finally:
                    for sv, value in zip(state_vars, saved):
                        sv.value = value

            f.on_step_start = on_step_start
        return f

    def integrate(self, state_vars, env, t, dt_days: float, trace: list | None = None) -> None:
        """Advance ``state_vars`` in place from ``t`` to ``t + dt_days``.

        ``dt_days`` is the reporting interval. RK45 sub-steps inside it as
        the error estimate demands, so the reporting cadence stays exactly on
        the grid the scenario file asks for (``StoreStepSize``) regardless of
        how the integrator moves internally.

        ``trace``, when given, receives ``(days since t, states)`` at the
        start and after every accepted sub-step, for Windows' averaged
        output (``Simulation.run``, CLAUDE.md 5.65).
        """
        self.integrate_blocks([(state_vars, env)], t, dt_days, [trace])

    def integrate_blocks(self, blocks, t, dt_days: float, traces=None, coupling=None) -> None:
        """``integrate`` for several state-variable blocks solved as one
        system -- one adaptive step for all, as Windows solves a linked
        study's feedback segments (CLAUDE.md 5.86). Each block is
        ``(state_vars, env)`` with its own rate function; ``coupling``, if
        given, is called as ``coupling(t_days)`` after every block's rates
        of a derivative evaluation and returns ``{block index: {state
        name: rate}}`` to add (the washin between segments). ``traces``
        holds one trace list (or None) per block."""
        blocks = [(list(svs), env) for svs, env in blocks if svs]
        if not blocks:
            return
        traces = list(traces) if traces is not None else [None] * len(blocks)
        from .state import dilutes_with_volume
        from . import algae as _algae
        from . import low_oxygen as _low_oxygen
        from . import classify as _classify_mod
        from .core import day_number as _day_number
        from datetime import timedelta

        state_vars = [sv for svs, _ in blocks for sv in svs]
        offsets = []
        pos = 0
        for svs, _ in blocks:
            offsets.append((pos, pos + len(svs)))
            pos += len(svs)
        fs = [self._make_rate_fn(svs, env, dt_days, t, self.relative_error) for svs, env in blocks]
        block_names = [[sv.name for sv in svs] for svs, _ in blocks]
        if coupling is not None and hasattr(_p_audit.ACTIVE, "on_coupling"):
            # The budget books the washin as it is added (diagnosis only).
            inner_coupling, audit_now = coupling, _p_audit.ACTIVE

            def coupling(t_days: float):
                out = inner_coupling(t_days)
                audit_now.on_coupling(out, offsets, block_names, state_vars, segment_envs)
                return out

        if len(blocks) == 1 and coupling is None:
            f = fs[0]
        else:
            def f(t_days: float, y: Sequence[float]) -> List[float]:
                rates: List[float] = []
                for fi, (lo, hi) in zip(fs, offsets):
                    rates.extend(fi(t_days, y[lo:hi]))
                if coupling is not None:
                    for index, extra in coupling(t_days).items():
                        lo, _ = offsets[index]
                        for k, name in enumerate(block_names[index]):
                            if name in extra:
                                rates[lo + k] += extra[name]
                return rates

            starters = [getattr(fi, "on_step_start", None) for fi in fs]
            if any(starters):
                def on_step_start(t_days: float, y: Sequence[float]) -> List[float]:
                    out: List[float] = []
                    for start, (lo, hi) in zip(starters, offsets):
                        part = list(y[lo:hi])
                        out.extend(start(t_days, part) if start is not None else part)
                    return out
                f.on_step_start = on_step_start

        audit = _p_audit.ACTIVE
        if audit is not None:
            f = audit.wrap_rate_fn(f)
        y = [sv.value for sv in state_vars]
        # Dilute or concentrate each block by its own volume.
        dilution = []
        for (svs, env), (lo, _) in zip(blocks, offsets):
            volume_sv = getattr(env, "volume_sv", None)
            volume_index = next((lo + i for i, sv in enumerate(svs) if sv is volume_sv), None)
            dilution.append((volume_index, [lo + i for i, sv in enumerate(svs) if dilutes_with_volume(sv)]))

        def dilute_all(y_prev, y_new):
            for (volume_index, dilute), (_, env) in zip(dilution, blocks):
                if volume_index is None:
                    continue
                # Perform_Dilute_or_Concentrate: at or below Min_Vol_Frac of
                # its initial volume a segment's water is "zero" -- no
                # dilution, and until it recovers only its volume changes;
                # on recovery the previous volume is the last non-zero one
                # (AQSTUDY.inc :3880-3895; CLAUDE.md 5.86).
                new = y_new[volume_index]
                initial = getattr(state_vars[volume_index], "initial_condition", None) or 0.0
                if new <= initial * (getattr(env, "min_vol_frac", 0.0) or 0.0):
                    if not env.water_vol_zero:
                        env.last_nonzero_volume = y_prev[volume_index]
                    env.water_vol_zero = True
                    continue
                previous = list(y_prev)
                if env.water_vol_zero:
                    previous[volume_index] = getattr(env, "last_nonzero_volume", y_prev[volume_index])
                    env.water_vol_zero = False
                y_new = dilute_or_concentrate(previous, y_new, volume_index, dilute)
            return y_new

        start_day = _day_number(t)
        segment_envs = []
        for (svs, env), (lo, hi) in zip(blocks, offsets):
            n_epi = len(env.segment_states) if getattr(env, "split", False) and env.segment_states else len(svs)
            segment_envs.append((lo, lo + n_epi, env))
            if n_epi < len(svs):
                segment_envs.append((lo + n_epi, hi, env.other))

        last_position = [0.0]
        if audit is not None:
            audit.begin_day(t, state_vars, segment_envs, y)

        def after_step(y_accepted, position: float) -> None:
            # DoThisEveryStep: per-step state of the plants (slough events,
            # NutrLim_Step), each segment's oxygen history and the
            # organisms' toxic resistance (CLAUDE.md 5.82), on the accepted
            # states at the step's end.
            for sv, value in zip(state_vars, y_accepted):
                sv.value = value
            h = position - last_position[0]
            last_position[0] = position
            for lo, hi, seg_env in segment_envs:
                seg_vars = state_vars[lo:hi]
                _ecotoxicology.after_step(seg_vars, h, start_day + position, None)
                recorder = getattr(seg_env, "cascade_recorder", None)
                if recorder is not None:
                    recorder.accept(seg_env, h, t + timedelta(days=position))
                _ecotoxicology.midwinter_reset(seg_vars, seg_env, t + timedelta(days=position))
                _algae.after_step(seg_vars, _modes.is_corrected(seg_env))
                if getattr(seg_env, "diagenesis", None) is not None:
                    _diagenesis.accept_step(seg_env.diagenesis, h)
                if getattr(seg_env, "p_ledger", None) is not None:
                    from . import p_ledger as _p_ledger
                    _p_ledger.accept_step(seg_env, h)
                oxygen = next((sv for sv in seg_vars
                               if getattr(getattr(sv, "structure", None), "kind", None) == _classify_mod.KIND_OXYGEN), None)
                if oxygen is not None and hasattr(seg_env, "o2_history"):
                    _low_oxygen.record(seg_env, start_day + position, oxygen.value)

        def record(position: float, values) -> None:
            for trace, (lo, hi) in zip(traces, offsets):
                if trace is not None:
                    trace.append((position, list(values[lo:hi])))

        if any(tr is not None for tr in traces):
            # Windows writes a step's results after that step's first
            # derivative (Numerical.inc), i.e. after CalculateSOD's steady
            # state, so trace points carry the per-step work too.
            record(0.0, _step_start(f, 0.0, list(y)))

        if self.method == "Euler":
            CURRENT_STEP[0] = dt_days
            _diagenesis.L1_STEP[0] = dt_days
            y = _step_start(f, 0.0, y)
            for sv, value in zip(state_vars, y):
                sv.value = value
            rates = f(0.0, y)
            y_new = dilute_all(y, [v + dt_days * r for v, r in zip(y, rates)])
            after_step(y_new, dt_days)
            for sv, value in zip(state_vars, y_new):
                sv.value = value
            self.last_step_size = dt_days
            self.substeps = 1
            self.stats.step(dt_days)
            self.stats.evaluations += 1
            self.stats.intervals.append((t, 1, 0, dt_days, dt_days))
            record(dt_days, [sv.value for sv in state_vars])
            return

        target = dt_days
        position = 0.0
        if self.method == "FixedStep":
            step = min(self.fix_step_size, target)
            substeps = 0
            while position < target - 1e-12:
                h = min(step, target - position)
                if any(getattr(e, "p_ledger", None) is not None for _, _, e in segment_envs):
                    from . import p_ledger as _p_ledger
                    for lo, hi, seg_env in segment_envs:
                        _p_ledger.record_clamp(state_vars[lo:hi], y[lo:hi], seg_env)
                if audit is not None:
                    audit.begin_step(state_vars, segment_envs, y)
                y_start = _step_start(f, position, zero_negative_states(y))
                y_out, _ = cash_karp_step(f, position, y_start, h, zero_floor=True)
                y = dilute_all(y_start, y_out)
                if audit is not None:
                    audit.end_step(y_start, y_out, y, h)
                after_step(y, position + h)
                position += h
                substeps += 1
                self.stats.step(h)
                self.stats.evaluations += 6
                if any(tr is not None for tr in traces):
                    record(position, _step_start(f, position, zero_negative_states(y)))
            self.last_step_size = step
            self.substeps = substeps
            self.stats.intervals.append((t, substeps, 0, min(step, target), target / max(substeps, 1)))
        else:
            h = self.last_step_size or min(self.fix_step_size, target)
            substeps = 0
            attempts = 0
            stats = self.stats
            # (a name of its own: the coupled rate function above reads
            # ``block_names`` at every derivative evaluation, and rebinding
            # it here once dropped every segment's washin)
            state_names = [sv.name for sv in state_vars]
            # packet SX1: the organisms of Corrected-mode segments may be
            # moved by the quasi-steady rule; one is tested at a step only
            # after it limited the previous step or was moved in it, so a
            # run where no small organism limits the step is unchanged.
            from .state import Biota as _Biota
            stiff_candidates = {i for lo, hi, seg_env in segment_envs if _modes.is_corrected(seg_env)
                                for i in range(lo, hi) if isinstance(state_vars[i], _Biota)
                                } if self.quasi_steady_rule else set()
            watch = sorted(i for i in stiff_candidates
                           if (i, state_names[i]) in self._stiff_watch)
            day_min_h = math.inf
            while position < target - 1e-12:
                remaining = target - position
                if audit is not None:
                    audit.begin_step(state_vars, segment_envs, y)
                result = adaptive_step(
                    f,
                    position,
                    y,
                    min(h, remaining),
                    self.relative_error,
                    self.min_step_size,
                    h_max=remaining,
                    stiff_watch=watch,
                    stats=stats,
                )
                if stiff_candidates:
                    watch = sorted(stiff_candidates.intersection(
                        [result.limit_index, *result.rejected_limits, *result.quasi_steady]))
                    for i in result.quasi_steady:
                        stats.quasi_steady[state_names[i]] = stats.quasi_steady.get(state_names[i], 0) + 1
                y = dilute_all(y, result.values)
                if audit is not None:
                    audit.end_step(result.y_start, result.values, y, result.step_used)
                after_step(y, result.t_end)
                position = result.t_end
                h = result.step_next
                if any(tr is not None for tr in traces):
                    record(position, _step_start(f, position, zero_negative_states(y)))
                attempts += result.attempts
                substeps += 1
                stats.step(result.step_used)
                day_min_h = min(day_min_h, result.step_used)
                stats.rejected += result.attempts - 1
                stats.evaluations += 1 + 6 * result.attempts
                if result.limit_index is not None:
                    nm = state_names[result.limit_index]
                    stats.limit_accepted[nm] = stats.limit_accepted.get(nm, 0) + 1
                for i in result.rejected_limits:
                    stats.limit_rejected[state_names[i]] = stats.limit_rejected.get(state_names[i], 0) + 1
                if substeps > 100000:
                    raise RuntimeError(
                        "Integrator exceeded 100000 sub-steps in one reporting "
                        f"interval of {target} days; relative_error="
                        f"{self.relative_error}, min_step_size={self.min_step_size}"
                    )
            self.last_step_size = h
            self.step_attempts = attempts
            self.substeps = substeps
            self._stiff_watch = {(i, state_names[i]) for i in watch}
            stats.intervals.append((t, substeps, attempts - substeps, day_min_h, target / max(substeps, 1)))

        if audit is not None:
            # Each block's Water Volume, held by its env and its hypolimnion's.
            volume_pairs = []
            for (svs, env), (lo, _) in zip(blocks, offsets):
                index = next((lo + i for i, sv in enumerate(svs) if sv is getattr(env, "volume_sv", None)), None)
                if index is not None:
                    held = [e for _, _, e in segment_envs if e is env or e is getattr(env, "other", None)]
                    volume_pairs.append((index, held))
            envs = [e for _, _, e in segment_envs]
            audit.end_day(state_vars, segment_envs, y, volume_pairs, envs)
        for sv, value in zip(state_vars, zero_negative_states(y)):
            sv.value = value


# Bound once, not per call (packet P1.2, item 3); at the end of the module so
# that circular imports resolve whichever module is loaded first.
from . import hypolimnion as _hypolimnion  # noqa: E402
from . import corrected as _corrected  # noqa: E402
from . import modes as _modes  # noqa: E402


def _stage_water_zero(env) -> bool:
    """A stage whose volume is at or below the water-zero threshold
    (MIN_VOL_FRAC x the initial volume) is evaluated as water-zero: only the
    volume's derivative is taken. Windows sets WaterVolZero only after an
    accepted step (AQSTUDY.inc :3883) and then takes the volume's derivative
    alone (Numerical.inc :19, :51); a stage of the step that drains a segment
    can reach zero volume first, and its other derivatives divide by it (a
    cascade segment with no inflow, CLAUDE.md 5.86). Port choice: the stage
    follows the rule Windows applies from the next step on."""
    volume_sv = getattr(env, "volume_sv", None)
    if volume_sv is None:
        return False
    initial = getattr(volume_sv, "initial_condition", None) or 0.0
    frac = getattr(env, "min_vol_frac", 0.0) or 0.0
    return initial > 0 and frac > 0 and volume_sv.value <= initial * frac
