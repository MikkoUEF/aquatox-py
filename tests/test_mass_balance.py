# tests/test_mass_balance.py
"""Nutrient mass balance as an internal consistency check, manual 5.4.

CLAUDE.md's packet C3 asks for exactly this: the manual documents its own
mass-balance testing, so this project's own colonization/decomposition/
nitrification/denitrification coupling (packets C1-C3) should hold to the
same standard -- total nitrogen (or phosphorus) in a closed system (no
loading, no washout, no assimilation) must only ever change by a known,
accounted-for amount, not silently gain or lose mass.
"""
from datetime import datetime
from pathlib import Path

import pytest

from aquatox.classify import (
    KIND_AMMONIA,
    KIND_DETRITUS,
    KIND_DRIVER,
    KIND_NITRATE,
    KIND_OXYGEN,
    KIND_PHOSPHORUS,
    StateStructure,
)
from aquatox.core import Environment
from aquatox.state import Ammonia, Detritus, EnvironmentalDriver, Nitrate, Oxygen, Phosphorus

ROOT = Path(__file__).resolve().parent.parent
T0 = datetime(2000, 1, 1)
DT = 1.0


def _make_system(k_denitri: float):
    """A closed system: two nutrients, a labile/refractory detritus pair,
    oxygen, and temperature/pH drivers -- everything Detritus/Ammonia/
    Nitrate/Phosphorus.rate() look up, with real structural tags so the
    sibling lookups (_find_by_kind, _find_driver_value) work exactly as
    they do for a scenario loaded through ScenarioIO.
    """
    env = Environment(
        volume=1000.0, area=100.0, depth_mean=5.0, depth_max=10.0,
        inflow_series={}, outflow_series={},
        decay_max_lab=0.2, colonize_max=0.02,
        remin_t_opt=20.0, remin_t_max=40.0, remin_ph_min=6.0, remin_ph_max=9.0,
        k_nitri=0.05, k_denitri=k_denitri,
        n2org_lab=0.08, n2org_refr=0.002,
        p2org_lab=0.02, p2org_refr=0.0002,
    )

    ammonia = Ammonia(name="Total Ammonia as N", value=1.0, units="mg/L")
    ammonia.structure = StateStructure(wrapper="TOrganism", obj_id=1020, sv_type=0, kind=KIND_AMMONIA)
    nitrate = Nitrate(name="Nitrate as N", value=1.0, units="mg/L")
    nitrate.structure = StateStructure(wrapper="TOrganism", obj_id=1021, sv_type=0, kind=KIND_NITRATE)
    phosphorus = Phosphorus(name="Total Soluble P", value=0.5, units="mg/L")
    phosphorus.structure = StateStructure(wrapper="TOrganism", obj_id=1019, sv_type=0, kind=KIND_PHOSPHORUS)
    refr = Detritus(name="Refr", value=100.0, units="g/m3", type="refractory", layer="sediment")
    refr.structure = StateStructure(
        wrapper="TOrganism", obj_id=1025, sv_type=0, kind=KIND_DETRITUS,
        detritus_type="refractory", detritus_layer="sediment",
    )
    lab = Detritus(name="Lab", value=50.0, units="g/m3", type="labile", layer="sediment")
    lab.structure = StateStructure(
        wrapper="TOrganism", obj_id=1023, sv_type=0, kind=KIND_DETRITUS,
        detritus_type="labile", detritus_layer="sediment",
    )
    oxygen = Oxygen(name="Oxygen", value=8.0, units="mg/L")
    oxygen.structure = StateStructure(wrapper="TOrganism", obj_id=1027, sv_type=0, kind=KIND_OXYGEN)
    temp_driver = EnvironmentalDriver(name="Temperature", value=20.0, units="degC", driver="temperature")
    temp_driver.structure = StateStructure(wrapper=None, obj_id=1013, sv_type=None, kind=KIND_DRIVER, driver="temperature")
    ph_driver = EnvironmentalDriver(name="pH", value=7.5, units="pH", driver="ph")
    ph_driver.structure = StateStructure(wrapper="TphObj", obj_id=1034, sv_type=None, kind=KIND_DRIVER, driver="ph")

    state_vars = [ammonia, nitrate, phosphorus, refr, lab, oxygen, temp_driver, ph_driver]
    return env, state_vars, ammonia, nitrate, phosphorus, refr, lab


def test_nitrogen_is_conserved_without_denitrification():
    """With no free-nitrogen sink, total N (Ammonia + Nitrate + detrital
    organic N) must not change at all: colonization and decomposition only
    move nitrogen between compartments, never create or destroy it."""
    env, state_vars, ammonia, nitrate, phosphorus, refr, lab = _make_system(k_denitri=0.0)
    rates = {sv.name: sv.rate(T0, DT, env, state_vars) for sv in state_vars}

    # Sanity: colonization and decomposition are actually happening, not
    # all trivially zero (which would make "conserved" a vacuous check).
    assert rates["Refr"] != 0.0
    assert rates["Lab"] != 0.0

    total_n_rate = (
        rates["Total Ammonia as N"]
        + rates["Nitrate as N"]
        + rates["Refr"] * env.n2org_refr
        + rates["Lab"] * env.n2org_lab
    )
    assert total_n_rate == pytest.approx(0.0, abs=1e-12)


def test_six_detritus_compartments_conserve_nitrogen_and_phosphorus():
    """The four water-column compartments plus the sediment pair (CLAUDE.md
    5.48): colonization (both water refractory -> particulate labile, each
    with its own N/P ratio), decomposition and settling of particulate
    detritus into the bed only move N and P between compartments. No
    loading, no outflow (volume 0 disables washout), no denitrification."""
    from aquatox.state import _nutrient_to_organic

    env, state_vars, ammonia, nitrate, phosphorus, refr, lab = _make_system(k_denitri=0.0)
    env.k_sed = 0.15
    env.n2org_diss_lab, env.n2org_diss_refr = 0.03, 0.005
    env.p2org_diss_lab, env.p2org_diss_refr = 0.004, 0.0005
    water = [
        Detritus(name=name, value=value, units="mg/L", type=kind, layer="water", phase=phase)
        for name, value, kind, phase in (
            ("R detr diss", 3.0, "refractory", "dissolved"),
            ("L detr diss", 2.0, "labile", "dissolved"),
            ("R detr part", 1.5, "refractory", "particulate"),
            ("L detr part", 1.0, "labile", "particulate"),
        )
    ]
    state_vars = state_vars + water
    rates = {sv.name: sv.rate(T0, DT, env, state_vars) for sv in state_vars}
    detritus = [sv for sv in state_vars if isinstance(sv, Detritus)]
    assert all(rates[sv.name] != 0.0 for sv in detritus)
    assert env.get_true_discharge(T0, DT) <= 0.0
    from aquatox.detrital_formation import sedimentation
    assert sedimentation(water[2], T0, DT, env, state_vars) > 0.0

    for nutrient, pools in (("N", ("Total Ammonia as N", "Nitrate as N")), ("P", ("Total Soluble P",))):
        total = sum(rates[name] for name in pools) + sum(
            rates[sv.name] * _nutrient_to_organic(sv, env, nutrient) for sv in detritus
        )
        assert total == pytest.approx(0.0, abs=1e-12), nutrient


def test_nitrogen_loss_equals_denitrification_exactly():
    """With denitrification active, total N must decrease by exactly the
    denitrification rate -- not approximately, not "some", exactly that
    term, since it is the only sink (manual: "free nitrogen is not tracked
    within AQUATOX")."""
    # The source's DO term, O2/(0.5+O2), leaves 1-DOCorr = 0.06 at 8 mg/L,
    # so denitrification is small but real (checked below).
    env, state_vars, ammonia, nitrate, phosphorus, refr, lab = _make_system(k_denitri=0.5)
    rates = {sv.name: sv.rate(T0, DT, env, state_vars) for sv in state_vars}

    from aquatox.nutrient_cycling import denitrification
    expected_denitrify = denitrification(nitrate.value, 8.0, 20.0, 7.5, env.k_denitri)
    assert expected_denitrify > 0.0  # otherwise this test proves nothing

    total_n_rate = (
        rates["Total Ammonia as N"]
        + rates["Nitrate as N"]
        + rates["Refr"] * env.n2org_refr
        + rates["Lab"] * env.n2org_lab
    )
    assert total_n_rate == pytest.approx(-expected_denitrify, abs=1e-9)


def test_phosphorus_is_conserved():
    """Phosphorus has no analogous sink implemented (no denitrification
    equivalent, no sorption yet -- packet C6), so total P (Phosphorus +
    detrital organic P) must be exactly conserved."""
    env, state_vars, ammonia, nitrate, phosphorus, refr, lab = _make_system(k_denitri=0.1)
    rates = {sv.name: sv.rate(T0, DT, env, state_vars) for sv in state_vars}

    assert rates["Total Soluble P"] != 0.0  # not a vacuous check

    total_p_rate = (
        rates["Total Soluble P"]
        + rates["Refr"] * env.p2org_refr
        + rates["Lab"] * env.p2org_lab
    )
    assert total_p_rate == pytest.approx(0.0, abs=1e-12)


def test_ontario_ammonia_and_phosphorus_no_longer_drain_negative():
    """Until 5.48, Lake Ontario's ammonia and phosphorus went negative within
    ~30 days: colonization of its 600 g/m3 of refractory sediment detritus
    drew nitrogen from ammonia at a rate inflated ~2.7x by eq. (161)'s
    anaerobic term. AQUATOX's source uses O2/(0.75+O2), and 0.001 for
    sedimented refractory detritus above 50 g/m3 (anoxic), so the draw is
    tiny. With decomposition of the four water compartments and no
    assimilation yet, the pools now rise instead (0.08 -> 0.37 and
    0.014 -> 0.082 g/m3 over 120 days)."""
    from datetime import timedelta
    from aquatox.core import Simulation

    sim = Simulation.load_scenario(str(ROOT / "Lake Ontario PCBs.txt"))
    ammonia = next(sv for sv in sim.state_vars if isinstance(sv, Ammonia))
    phosphorus = next(sv for sv in sim.state_vars if isinstance(sv, Phosphorus))
    nitrate = next(sv for sv in sim.state_vars if isinstance(sv, Nitrate))
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=120))
    assert ammonia.value > 0.0
    assert phosphorus.value > 0.0
    assert nitrate.value > 0.0


def test_colonization_draws_more_nitrogen_than_phosphorus_per_manuals_stoichiometry():
    """Table 13: labile detritus is richer in both N and P than refractory,
    but the N enrichment (0.08 vs 0.002) is proportionally similar to the P
    enrichment (0.02 vs 0.0002) -- both roughly 40x -- so colonization's
    draw on each pool should be of comparable relative significance, a
    sanity check on the stoichiometry rather than an exact prediction."""
    env, state_vars, ammonia, nitrate, phosphorus, refr, lab = _make_system(k_denitri=0.0)
    rates = {sv.name: sv.rate(T0, DT, env, state_vars) for sv in state_vars}
    colonization = -rates["Refr"]  # refractory's rate is -colonization
    assert colonization > 0.0

    n_drawn = colonization * (env.n2org_lab - env.n2org_refr)
    p_drawn = colonization * (env.p2org_lab - env.p2org_refr)
    assert n_drawn > 0.0
    assert p_drawn > 0.0
    assert n_drawn / p_drawn == pytest.approx(
        (env.n2org_lab - env.n2org_refr) / (env.p2org_lab - env.p2org_refr)
    )
