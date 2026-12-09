# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Packet LM1: parallel, regularised Levenberg-Marquardt calibration and the
identifiability report at the solution.

A pure function of a **batch evaluator** ``f(list_of_theta) ->
list_of_residual_vectors`` (``None`` for a failed run), so the engine can run
a whole round in parallel. No AQUATOX import here; ``engine._lm`` supplies
``f`` (CLAUDE.md 5.123, ``docs/calibration/local_refinement_lm.md``).

**Coordinates.** ``theta`` is what the caller chose (the engine: log of a
multiplier or of a positive absolute value, else the value), boxed by
``lower``/``upper``. The prior width of parameter i is ``s_i = (upper_i -
lower_i) / 2`` (half the range of the bounds in theta); the prior centre is
the start ``theta0``.

**Objective.** ``R(theta) = [r(theta); sqrt(mu) (theta - theta0) / s]``: the
data residuals (already scaled by the caller, each target by a fixed sigma)
and a Tikhonov block; the cost is ``||R||^2``.

**One iteration.**

1. *Jacobian round*: r at ``theta + h_i e_i`` (forward; ``central``: also
   ``theta - h_i e_i``), ``h_i = fd_step x s_i`` -- large on purpose, the
   adaptive solver's tolerance makes small differences noise. A step that
   would leave the box goes the other way. The first round also evaluates
   ``theta`` itself (n + 1 points); later rounds reuse the accepted point's
   r. A failed column is retried once at half the step (one more round);
   if it fails again the parameter is frozen for this iteration and
   reported.
2. *Lambda round*: ``(J^T J + lambda diag(J^T J)) delta = -J^T R`` for the
   whole lambda ladder at once, each ``theta + delta`` projected on the box,
   all evaluated in one round. A candidate whose step is below ``xtol`` is
   not run: with the adaptive solver it would measure the noise, not the
   step (the segment 3 smoke test accepted a 5e-8 step that "lowered" the
   cost by 3e-5 relative). The best candidate that lowers the cost is
   accepted and the ladder is re-centred on its lambda. If none does, the
   ladder moves up by its own span and only the lambda round is repeated
   (``lambda_retries`` times), then the search stops; it stops with
   ``xtol`` when no candidate's step is left.
3. Stop when the relative decrease of the cost is below ``ftol`` in two
   iterations in a row, when ``||delta|| < xtol`` (theta units), after
   ``max_iterations``, or before a round that would exceed
   ``max_evaluations``.

**Resume.** The algorithm is deterministic: every round's points and results
are kept (``rounds``, passed to ``on_round`` after each round). Run again
with those rounds and it replays them without calling ``f`` and goes on
from the first round not done, so a resumed run ends exactly where an
uninterrupted one would.

**Identifiability** (``identifiability``): a central-difference Jacobian at
the solution (``ident_step x s``, one round of 2n runs). Eigenvalues of
J^T J (data only) and its condition number; the eigenvectors of the smallest
eigenvalues as parameter combinations; the correlation matrix and posterior
standard deviations from ``(J^T J + mu diag(1/s^2))^-1`` (Gauss-Newton, the
residuals already sigma-scaled); ``posterior sd / s > 0.5`` = "returned to
prior" (the data do not inform it), else "informed"; a composite sensitivity
``||J_i|| x s_i`` (the linearised change of the residual norm over one prior
width), comparable in rank with Morris mu*.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

#: The default lambda ladder: 13 values, 1e-3 .. 1e3.
DEFAULT_LAMBDAS = tuple(float(10.0 ** (k / 2.0)) for k in range(-6, 7))
#: posterior sd / prior width above which a parameter "returned to prior".
RETURNED_TO_PRIOR = 0.5
#: An eigenvalue of J^T J below this fraction of the largest is "not determined".
UNDETERMINED_REL = 1e-4

BatchFn = Callable[[List[List[float]]], List[Optional[Sequence[float]]]]


class LMError(RuntimeError):
    """The search cannot go on (the start run failed, a resume mismatch)."""


@dataclass
class Settings:
    mu: float = 0.1
    fd_step: float = 0.1
    central: bool = False
    lambdas: Sequence[float] = DEFAULT_LAMBDAS
    max_iterations: int = 20
    ftol: float = 1e-3
    xtol: float = 1e-4
    lambda_retries: int = 3
    ident_step: float = 0.05
    max_evaluations: Optional[int] = None

    def check(self, n: int) -> List[str]:
        p = []
        if self.mu < 0:
            p.append("mu must be >= 0")
        if not (0 < self.fd_step <= 1):
            p.append("fd_step must be in (0, 1] (a fraction of the prior width)")
        if not (0 < self.ident_step <= 1):
            p.append("ident_step must be in (0, 1]")
        if not self.lambdas or any(not (x > 0) for x in self.lambdas):
            p.append("lambdas must be positive")
        if self.max_iterations < 1:
            p.append("max_iterations must be >= 1")
        if self.ftol < 0 or self.xtol < 0:
            p.append("ftol and xtol must be >= 0")
        return p


@dataclass
class Iteration:
    iteration: int
    cost_before: float
    cost: float
    lam: Optional[float]
    accepted: bool
    step_norm: float
    runs: int
    frozen: List[int] = field(default_factory=list)


@dataclass
class Result:
    theta: List[float]
    cost: float
    data_cost: float
    residuals: List[float]
    theta0: List[float]
    start_cost: float
    iterations: List[Iteration]
    stop_reason: str
    runs: int
    jacobian: Optional[List[List[float]]] = None
    frozen_events: List[tuple] = field(default_factory=list)   # (iteration, parameter index)


# ---------------------------------------------------------------------------
# Rounds: the batch calls, replayable
# ---------------------------------------------------------------------------

class _Rounds:
    def __init__(self, f: BatchFn, rounds: Optional[list], on_round, max_evaluations: Optional[int]):
        self.f = f
        self.cache = list(rounds or [])
        self.done: List[dict] = []
        self.on_round = on_round
        self.max_evaluations = max_evaluations
        self.runs = 0

    def would_exceed(self, n: int) -> bool:
        return self.max_evaluations is not None and self.runs + n > self.max_evaluations

    def call(self, kind: str, points: List[np.ndarray]) -> List[Optional[np.ndarray]]:
        pts = [[float(v) for v in p] for p in points]
        k = len(self.done)
        if k < len(self.cache):
            rec = self.cache[k]
            same = rec["kind"] == kind and len(rec["points"]) == len(pts) and all(
                np.allclose(a, b, rtol=0, atol=1e-12) for a, b in zip(rec["points"], pts))
            if not same:
                raise LMError(f"resume: round {k} ({kind}, {len(pts)} points) is not the stored one "
                              f"({rec['kind']}, {len(rec['points'])} points): settings or code changed")
            results = rec["results"]
        else:
            results = [_clean(r) for r in self.f(pts)] if pts else []
            if len(results) != len(pts):
                raise LMError(f"the evaluator returned {len(results)} results for {len(pts)} points")
            rec = {"kind": kind, "points": pts, "results": results}
            if self.on_round is not None:
                self.on_round(k, rec, self.done + [rec])
        self.done.append(rec)
        self.runs += len(pts)
        return [None if r is None else np.asarray(r, dtype=float) for r in results]


def _clean(r) -> Optional[List[float]]:
    if r is None:
        return None
    a = [float(v) for v in r]
    return a if a and all(math.isfinite(v) for v in a) else None


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------

def solve(f: BatchFn, theta0: Sequence[float], lower: Sequence[float], upper: Sequence[float],
          settings: Optional[Settings] = None, *, rounds: Optional[list] = None,
          on_round: Optional[Callable[[int, dict, list], None]] = None,
          log: Optional[Callable[[str], None]] = None) -> Result:
    """Minimise ``||[r(theta); sqrt(mu)(theta - theta0)/s]||^2`` in the box
    (see the module docstring). ``rounds``: the rounds of an interrupted run
    (as ``on_round`` received them) to replay."""
    st = settings or Settings()
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    n = len(lo)
    problems = st.check(n)
    if len(theta0) != n or len(hi) != n:
        problems.append("theta0, lower and upper must have the same length")
    if np.any(hi <= lo):
        problems.append("every upper bound must be above its lower bound")
    if problems:
        raise ValueError("; ".join(problems))
    th0 = np.clip(np.asarray(theta0, float), lo, hi)
    s = (hi - lo) / 2.0
    sq_mu = math.sqrt(st.mu)
    rr = _Rounds(f, rounds, on_round, st.max_evaluations)
    say = log or (lambda msg: None)

    def reg(theta):
        return sq_mu * (theta - th0) / s

    def cost(r, theta):
        return float(r @ r + reg(theta) @ reg(theta))

    theta, r = th0.copy(), None
    iters: List[Iteration] = []
    frozen_events: List[tuple] = []
    ladder = np.asarray(sorted(st.lambdas), float)
    centre = 1.0
    start_cost = math.nan
    small = 0
    stop = "max_iterations"
    J = None
    for it in range(st.max_iterations):
        need = (0 if r is not None else 1) + n * (2 if st.central else 1)
        if rr.would_exceed(need + len(ladder)):
            stop = "max_evaluations"
            break
        J, r_at, frozen = _jacobian(rr, theta, r, s, lo, hi, st.fd_step, st.central)
        if r is None:
            if r_at is None:
                raise LMError("the run at the start point failed: nothing to refine")
            r = r_at
            start_cost = cost(r, theta)
        for i in frozen:
            frozen_events.append((it, i))
        c0 = cost(r, theta)
        J_full = np.vstack([J, np.diag(sq_mu / s)])
        R_full = np.concatenate([r, reg(theta)])
        accepted = None
        tiny = False
        for attempt in range(st.lambda_retries + 1):
            lams = ladder * centre
            if rr.would_exceed(len(lams)):
                break
            cands, cand_lams = [], []
            for lam in lams:
                th = np.clip(theta + _lm_step(J_full, R_full, lam, frozen), lo, hi)
                if np.linalg.norm(th - theta) < st.xtol:
                    continue         # below xtol: a run there measures the solver's noise, not a step
                if not any(np.allclose(th, c, rtol=0, atol=1e-14) for c in cands):
                    cands.append(th)
                    cand_lams.append(float(lam))
            if not cands:
                tiny = True
                break
            res = rr.call("lambda", cands)
            costs = [cost(x, c) if x is not None and len(x) == len(r) else math.inf for x, c in zip(res, cands)]
            j = int(np.argmin(costs))
            if costs[j] < c0:
                accepted = (cands[j], res[j], costs[j], cand_lams[j])
                break
            centre *= float(ladder[-1] / ladder[0]) * 10.0      # raise lambda beyond the ladder
        if accepted is None:
            iters.append(Iteration(it, c0, c0, None, False, 0.0, rr.runs, list(frozen)))
            if tiny:
                say(f"LM iteration {it}: ||R||^2 {c0:.6g}, every remaining lambda's step is below xtol -> "
                    f"stop; runs {rr.runs}")
                stop = "xtol"
            else:
                say(f"LM iteration {it}: ||R||^2 {c0:.6g}, no lambda lowers it -> stop; runs {rr.runs}")
                stop = "no_improvement" if not rr.would_exceed(len(ladder)) else "max_evaluations"
            break
        th_new, r_new, c1, lam = accepted
        dnorm = float(np.linalg.norm(th_new - theta))
        theta, r = th_new, r_new
        centre = lam / float(np.sqrt(ladder[0] * ladder[-1]))
        iters.append(Iteration(it, c0, c1, lam, True, dnorm, rr.runs, list(frozen)))
        say(f"LM iteration {it}: ||R||^2 {c0:.6g} -> {c1:.6g}, lambda {lam:.3g}, step {dnorm:.3g}, "
            f"runs {rr.runs}" + (f", frozen {frozen}" if frozen else ""))
        rel = (c0 - c1) / c0 if c0 > 0 else 0.0
        small = small + 1 if rel < st.ftol else 0
        if small >= 2:
            stop = "ftol"
            break
        if dnorm < st.xtol:
            stop = "xtol"
            break
    if r is None:
        raise LMError("no round was run (max_evaluations too small for one Jacobian and one lambda round)")
    return Result(theta=[float(v) for v in theta], cost=cost(r, theta), data_cost=float(r @ r),
                  residuals=[float(v) for v in r], theta0=[float(v) for v in th0], start_cost=start_cost,
                  iterations=iters, stop_reason=stop, runs=rr.runs,
                  jacobian=None if J is None else J.tolist(), frozen_events=frozen_events)


def _jacobian(rr: _Rounds, theta, r, s, lo, hi, fd_step, central):
    """(J of the data residuals, r at theta, frozen parameter indices)."""
    n = len(theta)
    h = fd_step * s
    pts, cols = [], []                # cols: (i, point index +, point index - or None, signed step)
    include_theta = r is None
    if include_theta:
        pts.append(theta.copy())

    def plan(i, hi_):
        if central:
            up, dn = min(theta[i] + hi_, hi[i]), max(theta[i] - hi_, lo[i])
            a, b = theta.copy(), theta.copy()
            a[i], b[i] = up, dn
            return [a, b], up - dn
        step = hi_ if theta[i] + hi_ <= hi[i] else -hi_
        a = theta.copy()
        a[i] = theta[i] + step
        return [a], step

    for i in range(n):
        p, d = plan(i, h[i])
        cols.append((i, len(pts), len(pts) + 1 if central else None, d))
        pts.extend(p)
    res = rr.call("jacobian", pts)
    r0 = res[0] if include_theta else r
    if r0 is None:
        return None, None, []
    m = len(r0)
    J = np.zeros((m, n))
    failed = []

    def column(i, a, b, d):
        ra = a
        rb = b if central else r0
        if ra is None or rb is None or len(ra) != m or len(rb) != m or d == 0:
            return None
        return (ra - rb) / d

    for i, ia, ib, d in cols:
        c = column(i, res[ia], res[ib] if ib is not None else None, d)
        if c is None:
            failed.append(i)
        else:
            J[:, i] = c
    frozen = []
    if failed:
        pts2, cols2 = [], []
        for i in failed:
            p, d = plan(i, h[i] / 2.0)
            cols2.append((i, len(pts2), len(pts2) + 1 if central else None, d))
            pts2.extend(p)
        res2 = rr.call("jacobian_retry", pts2)
        for i, ia, ib, d in cols2:
            c = column(i, res2[ia], res2[ib] if ib is not None else None, d)
            if c is None:
                frozen.append(i)
            else:
                J[:, i] = c
    return J, r0, frozen


def _lm_step(J, R, lam, frozen) -> np.ndarray:
    n = J.shape[1]
    free = [i for i in range(n) if i not in frozen]
    delta = np.zeros(n)
    if not free:
        return delta
    Jf = J[:, free]
    A = Jf.T @ Jf
    g = Jf.T @ R
    D = np.diag(np.maximum(np.diag(A), 1e-12 * max(1.0, float(np.max(np.diag(A))))))
    try:
        d = np.linalg.solve(A + lam * D, -g)
    except np.linalg.LinAlgError:
        d = np.linalg.lstsq(A + lam * D, -g, rcond=None)[0]
    delta[free] = d
    return delta


# ---------------------------------------------------------------------------
# Identifiability
# ---------------------------------------------------------------------------

@dataclass
class Identifiability:
    names: List[str]
    eigenvalues: List[float]                  # ascending
    eigenvectors: List[List[float]]           # eigenvectors[k] belongs to eigenvalues[k]
    condition_number: float
    correlation: List[List[float]]
    posterior_sd: List[float]
    prior_width: List[float]
    ratio: List[float]
    verdict: List[str]                        # "informed" | "returned to prior" | "no column"
    sensitivity: List[float]
    undetermined: List[str]                   # combinations, smallest eigenvalue first
    failed_columns: List[str]
    runs: int

    def record(self) -> dict:
        return dict(self.__dict__)


def combination(vec: Sequence[float], names: Sequence[str], min_weight: float = 0.2) -> str:
    """An eigenvector as a readable combination, e.g. ``+0.71 a - 0.70 b``."""
    v = np.asarray(vec, float)
    if v[np.argmax(np.abs(v))] < 0:
        v = -v
    parts = [(w, nm) for w, nm in zip(v, names) if abs(w) >= min_weight]
    parts.sort(key=lambda p: -abs(p[0]))
    out = " ".join(f"{'+' if w >= 0 else '-'} {abs(w):.2f} {nm}" for w, nm in parts)
    return out[2:] if out.startswith("+ ") else out


def identifiability(f: BatchFn, theta: Sequence[float], lower: Sequence[float], upper: Sequence[float],
                    names: Sequence[str], mu: float = 0.1, step: float = 0.05, *,
                    rounds: Optional[list] = None, on_round=None,
                    jacobian: Optional[np.ndarray] = None) -> Identifiability:
    """The report at ``theta`` (see the module docstring). ``jacobian``: use
    this J instead of evaluating one (tests); ``rounds``/``on_round`` replay
    and checkpoint the one round as ``solve`` does."""
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    th = np.clip(np.asarray(theta, float), lo, hi)
    s = (hi - lo) / 2.0
    n = len(th)
    runs = 0
    failed: List[int] = []
    if jacobian is None:
        rr = _Rounds(f, rounds, on_round, None)
        pts = []
        steps = []
        for i in range(n):
            up, dn = min(th[i] + step * s[i], hi[i]), max(th[i] - step * s[i], lo[i])
            a, b = th.copy(), th.copy()
            a[i], b[i] = up, dn
            pts += [a, b]
            steps.append(up - dn)
        res = rr.call("identifiability", pts)
        runs = rr.runs
        m = next((len(x) for x in res if x is not None), 0)
        J = np.zeros((m, n))
        for i in range(n):
            a, b = res[2 * i], res[2 * i + 1]
            if a is None or b is None or len(a) != m or len(b) != m or steps[i] == 0:
                failed.append(i)
            else:
                J[:, i] = (a - b) / steps[i]
    else:
        J = np.asarray(jacobian, float)
    A = J.T @ J
    w, V = np.linalg.eigh(A)
    order = np.argsort(w)
    w, V = w[order], V[:, order]
    wmax = float(max(w[-1], 0.0)) if len(w) else 0.0
    wmin = float(max(w[0], 0.0)) if len(w) else 0.0
    cond = math.inf if wmin <= wmax * 1e-15 else wmax / wmin
    P = np.diag(mu / s ** 2) if mu > 0 else np.zeros((n, n))
    H = A + P
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H)
    sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.outer(sd, sd)
    ratio = sd / s
    verdict = []
    for i in range(n):
        if i in failed:
            verdict.append("no column")
        elif ratio[i] > RETURNED_TO_PRIOR:
            verdict.append("returned to prior")
        else:
            verdict.append("informed")
    undetermined = []
    for k in range(n):
        if w[k] <= UNDETERMINED_REL * wmax or (k == 0 and n > 1):
            tag = "not determined" if w[k] <= UNDETERMINED_REL * wmax else "least determined"
            undetermined.append(f"{combination(V[:, k], names)} is {tag} (eigenvalue {w[k]:.3g}, "
                                f"{w[k] / wmax if wmax > 0 else 0.0:.2g} of the largest)")
    sens = [float(np.linalg.norm(J[:, i]) * s[i]) for i in range(n)]
    return Identifiability(
        names=list(names), eigenvalues=[float(x) for x in w],
        eigenvectors=[[float(x) for x in V[:, k]] for k in range(n)], condition_number=float(cond),
        correlation=[[float(x) for x in row] for row in corr], posterior_sd=[float(x) for x in sd],
        prior_width=[float(x) for x in s], ratio=[float(x) for x in ratio], verdict=verdict,
        sensitivity=sens, undetermined=undetermined, failed_columns=[names[i] for i in failed], runs=runs)
