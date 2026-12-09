"""Linked studies: editing a linked study in place (aquatox.linked_edit) and its
water balance (aquatox.linked_water)."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from aquatox import linked_edit as le
from aquatox import linked_water as lw
from aquatox.linked import block_spans, load_linked_study
from aquatox.scenario_writer import ScenarioWriteError


# -- the exact non-negative projection and the reconciliation (no file) -------

def test_project_nonneg_matches_the_closed_form_when_nothing_binds():
    A = np.array([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
    x0 = np.array([5.0, 4.0, 3.0])
    b = np.array([1.5, 0.5])
    x, ok, _ = lw.project_nonneg(A, b, x0)
    closed = x0 - A.T @ np.linalg.solve(A @ A.T, A @ x0 - b)
    assert ok and np.allclose(x, closed) and (closed > 0).all()


def test_project_nonneg_keeps_flows_non_negative_and_satisfies_kkt():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(3, 8))
    x_feasible = rng.uniform(0, 2, 8)
    b = A @ x_feasible
    x0 = rng.normal(size=8) * 3
    x, ok, _ = lw.project_nonneg(A, b, x0)
    assert ok
    assert (x >= 0).all() and np.allclose(A @ x, b, atol=1e-9)
    # KKT: x - x0 = A^T l + mu, mu >= 0, mu x = 0
    lam, *_ = np.linalg.lstsq(A[:, x > 1e-9].T, (x - x0)[x > 1e-9], rcond=None)
    mu = (x - x0) - A.T @ lam
    assert np.allclose(mu[x > 1e-9], 0, atol=1e-7)
    assert (mu[x <= 1e-9] >= -1e-7).all()


def test_reconcile_day_closes_every_segment_balance():
    segs = ["a", "b", "c"]
    links = [("a", "b"), ("b", "a"), ("b", "c"), ("c", "b")]
    q0 = [10.0, 1.0, 9.0, 2.0]
    # a receives 5 from outside and falls by 1; b by 1; c sends 7 out (targets sum to 0)
    target = {"a": -1.0 - 5.0, "b": -1.0, "c": -1.0 + 7.0 + 1.0}
    target["c"] = -(target["a"] + target["b"])
    q = lw.reconcile_day(segs, links, q0, target)
    A = lw.incidence(segs, links)
    assert np.allclose(A @ q, [target[s] for s in segs])
    assert (q >= 0).all()


def test_reconcile_day_refuses_targets_that_do_not_balance_the_lake():
    with pytest.raises(ValueError, match="do not balance"):
        lw.reconcile_day(["a", "b"], [("a", "b")], [1.0], {"a": -1.0, "b": 2.0})


# -- editing the real file ---------------------------------------------------


