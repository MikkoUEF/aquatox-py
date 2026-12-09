# aquatox/linked_water.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""A linked study's water balance: what each segment receives and
loses, and between-segment flows that close every segment's balance.

``inventory(study)`` reports per segment the volume screen's inflow
(InflowLoad) and discharge (DischargeLoad), each incoming and outgoing link's
flow and the evaporation, as means over the run (m3/s), and their net: the
mean rate of change of the segment's volume in linked mode with the Dynamic
method (TVolume.Calculate_Linked_Inflow / CalculateLinkedDischarge). A segment
with a net far from its natural level change drifts; a cascade segment whose
outgoing link exceeds its inflow drains to zero.

``reconcile_day`` finds directional link flows q >= 0, as close as possible
(least squares) to prior flows q0 (e.g. a hydrodynamic model's border
fluxes), such that every segment s holds

    sum(q into s) - sum(q out of s) = target_s

where target_s = dV_s/dt - (external inflow - outflow - evaporation + rain)_s,
e.g. dV_s/dt = A_s dh/dt with h a measured lake level. The targets must sum
to zero over the segments (the whole lake's balance); the problem is solved
exactly through its dual (``project_nonneg``).
"""
from __future__ import annotations

from datetime import timedelta
from typing import Dict, List, Sequence, Tuple

import numpy as np

D = 86400.0


def inventory(study) -> Dict[str, dict]:
    """Per segment: volume (m3), area (m2), volume method and the run-mean
    flows in m3/s (``inflow``, ``discharge``, ``evaporation``, ``links_in``,
    ``links_out`` by the other segment's id, and ``net``)."""
    from .core import Environment
    out: Dict[str, dict] = {}
    for sid in study.segments:
        env, _ = study.load_segment(sid)
        days, d = [], env.setup.first_day
        while d <= env.setup.last_day:
            days.append(d)
            d += timedelta(days=1)

        def mean(f) -> float:
            return float(np.mean([f(t) for t in days])) / D

        rec = {
            "name": study.segments[sid].name, "volume_m3": env.volume, "area_m2": env.area,
            "volume_method": env.volume_method,
            "inflow": mean(env.get_inflow), "discharge": mean(env.get_outflow),
            "evaporation": mean(env.evaporation),
            "links_in": {}, "links_out": {},
        }
        for link in study.links:
            m = mean(lambda t, s=link.water_flow: Environment._get_series_value(s, t))
            if link.to_id == sid:
                rec["links_in"][link.from_id] = rec["links_in"].get(link.from_id, 0.0) + m
            if link.from_id == sid:
                rec["links_out"][link.to_id] = rec["links_out"].get(link.to_id, 0.0) + m
        rec["net"] = (rec["inflow"] - rec["discharge"] - rec["evaporation"]
                      + sum(rec["links_in"].values()) - sum(rec["links_out"].values()))
        out[sid] = rec
    return out


def project_nonneg(A: np.ndarray, b: np.ndarray, x0: np.ndarray, tol: float = 1e-10,
                   maxit: int = 200) -> Tuple[np.ndarray, bool, str]:
    """argmin ||x - x0||^2 subject to A x = b and x >= 0, A of full row rank.
    Through the dual: x(l) = max(0, x0 + A^T l); A x(l) = b is solved by a
    semismooth Newton method with a backtracking line search on the dual
    objective phi(l) = 1/2 ||x(l)||^2 - b.l (convex, once differentiable).
    Returns (x, converged, message); not converged means infeasible or slow."""
    A = np.asarray(A, float)
    b = np.asarray(b, float)
    x0 = np.asarray(x0, float)
    lam = np.zeros(A.shape[0])

    def phi(l):
        x = np.maximum(0.0, x0 + A.T @ l)
        return 0.5 * x @ x - b @ l, x

    f, x = phi(lam)
    scale = max(1.0, float(np.abs(b).max()) if b.size else 1.0)
    for it in range(maxit):
        g = A @ x - b
        if np.abs(g).max() < tol * scale:
            return x, True, f"converged in {it} iterations"
        active = (x0 + A.T @ lam) > 0
        H = A[:, active] @ A[:, active].T + 1e-12 * np.eye(A.shape[0])
        step = -np.linalg.solve(H, g)
        t = 1.0
        while t > 1e-12:
            f_new, x_new = phi(lam + t * step)
            if f_new <= f + 1e-4 * t * (g @ step):
                break
            t *= 0.5
        lam, f, x = lam + t * step, f_new, x_new
    g = A @ x - b
    ok = bool(np.abs(g).max() < 1e-6 * scale)
    return x, ok, f"max residual {np.abs(g).max():.3g} after {maxit} iterations"


def incidence(segments: Sequence[str], links: Sequence[Tuple[str, str]]) -> np.ndarray:
    """Segment x link matrix: +1 where the link enters the segment, -1 where it leaves."""
    idx = {s: i for i, s in enumerate(segments)}
    A = np.zeros((len(segments), len(links)))
    for k, (f, t) in enumerate(links):
        A[idx[t], k] += 1.0
        A[idx[f], k] -= 1.0
    return A


def reconcile_day(segments: Sequence[str], links: Sequence[Tuple[str, str]], q0: Sequence[float],
                  target: Dict[str, float], check_sum: float = 1e-6) -> np.ndarray:
    """Directional link flows for one day (see the module text). ``target``
    per segment, same units as ``q0``; their sum must be ~0 (the external
    flows already balance the whole lake's volume change)."""
    total = sum(target[s] for s in segments)
    scale = max(1.0, max(abs(target[s]) for s in segments))
    if abs(total) > check_sum * scale:
        raise ValueError(f"segment targets sum to {total:.6g}, not 0: the external flows do not "
                         "balance the whole lake")
    A = incidence(segments, links)
    b = np.array([target[s] for s in segments])
    x, ok, msg = project_nonneg(A[:-1], b[:-1], np.asarray(q0, float))
    if not ok:
        raise ValueError(f"no non-negative link flows close every balance ({msg})")
    return x


def reconcile(segments: Sequence[str], links: Sequence[Tuple[str, str]], q0: np.ndarray,
              targets: Dict[str, np.ndarray]) -> np.ndarray:
    """``reconcile_day`` for each day: q0 is (links, days), targets per segment
    (days,); returns (links, days)."""
    q0 = np.asarray(q0, float)
    out = np.zeros_like(q0)
    for d in range(q0.shape[1]):
        out[:, d] = reconcile_day(segments, links, q0[:, d], {s: float(targets[s][d]) for s in segments})
    return out
