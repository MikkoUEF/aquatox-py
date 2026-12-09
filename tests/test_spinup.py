"""Spin-up (aquatox.spinup): the period's own forcing run first, the run
started from its end state; the budget covers the run only."""
from datetime import datetime, timedelta

import pytest

from conftest import ROOT
from aquatox import budget as _bd
from aquatox import spinup as su
from aquatox.core import Simulation

FINNISH_STUDY = str(ROOT / "LakePyhajarviFinland.txt")


def test_passes_are_whole_periods_then_an_anniversary():
    first, last = datetime(2020, 10, 15), datetime(2022, 10, 15)
    assert su.spinup_passes(first, last, 0) == []
    assert su.spinup_passes(first, last, 1) == [datetime(2021, 10, 15)]
    assert su.spinup_passes(first, last, 2) == [last]
    assert su.spinup_passes(first, last, 5) == [last, last, datetime(2021, 10, 15)]
    # a short period repeats; the rest is a shorter pass from the first day
    short = su.spinup_passes(first, first + timedelta(days=100), 1)
    assert short == [first + timedelta(days=100)] * 3 + [first + timedelta(days=65)]


def test_days_and_bad_input():
    assert su.spinup_days(datetime(2020, 2, 29), 1) == 365
    assert su.spinup_days(datetime(2021, 1, 1), 0.5) == 183
    with pytest.raises(ValueError):
        su.spinup_days(datetime(2021, 1, 1), -1)
    with pytest.raises(ValueError):
        su.spinup_passes(datetime(2021, 1, 1), datetime(2021, 1, 1), 1)


def _integrated(svs):
    """The states the solver carries (not the forcings a day re-reads)."""
    return [sv for sv in svs if getattr(getattr(sv, "structure", None), "driver", None) is None]


def _short(days):
    sim = Simulation.load_scenario(FINNISH_STUDY).set_mode("corrected")
    sim.env.setup.last_day = sim.env.setup.first_day + timedelta(days=days)
    return sim


@pytest.mark.needs_file("LakePyhajarviFinland.txt")
def test_the_run_starts_from_the_spinup_end_state_and_the_budget_sees_the_run_only():
    days = 6
    plain = _short(days)
    plain.run()
    end_state = [sv.value for sv in plain.state_vars]

    sim = _short(days)
    audit = _bd.start()
    try:
        ends = su.spin_up(sim, days / 365.25)
        assert ends == [sim.env.setup.first_day + timedelta(days=days)]
        # the state carried is exactly the plain run's end state; no rows kept
        assert [sv.value for sv in sim.state_vars] == end_state
        assert sim.output_results() == [] and audit.days == []
        sim.run()
    finally:
        _bd.stop()
    first_row = sim.instantaneous_results()[0][1]
    last_plain = plain.instantaneous_results()[-1][1]
    for sv in _integrated(sim.state_vars):
        assert first_row[sv.name] == pytest.approx(last_plain[sv.name], rel=1e-12, abs=1e-15), sv.name
    assert len(audit.days) == days                 # the run's days, not the spin-up's
    assert len(sim.output_results()) == len(plain.output_results())
    # and the run did move on from there
    assert [sv.value for sv in sim.state_vars] != end_state


@pytest.mark.needs_file("LakePyhajarviFinland.txt")
def test_on_pass_sees_each_pass_before_its_rows_are_cleared():
    sim = _short(3)
    seen = []

    def on_pass(i, end, what):
        seen.append((i, what, len(sim.output_results())))

    su.spin_up(sim, 7 / 365.25, on_pass=on_pass)
    assert seen == [(0, "start", 0), (0, "end", 4), (1, "start", 0), (1, "end", 4),
                    (2, "start", 0), (2, "end", 2)]
    assert sim.output_results() == []


def test_main_rejects_negative_spinup(tmp_path):
    import main
    assert main.main(["-i", FINNISH_STUDY, "--spinup-years", "-1",
                      "--all-series-csv", str(tmp_path / "x.csv")]) == 2


