"""Packet R1.6: the complete N and P budget (aquatox/budget.py)."""
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from aquatox import budget
from aquatox.core import Simulation
from aquatox.regression import run_model_on_simulation

ROOT = Path(__file__).resolve().parent.parent
PYH = "LakePyhajarviFinland.txt"
ONONDAGA = "Onondaga Lake NY Sed Diagenesis.txt"


def _run(rel, days, mode="aquatox", on=True):
    sim = Simulation.from_parsed(*Simulation.parse_scenario(str(ROOT / rel))).set_mode(mode)
    a = sim.env.setup.first_day
    b = budget.start() if on else None
    try:
        series = run_model_on_simulation(sim, start=a, end=a + timedelta(days=days))
    finally:
        if on:
            budget.stop()
    return series, (b.summary()["budget"] if b else None)


def _digest(series):
    import hashlib
    h = hashlib.sha256()
    for col in sorted(series.series):
        h.update(col.encode("utf-8") + b"\0")
        for d, v in sorted(series.series[col].items()):
            h.update(f"{d.isoformat()}={v!r};".encode("ascii"))
    return h.hexdigest()


# -- packet CAL2b B1: a buried detritus pool --------------------------------

GEORGE = "Lake George NY.txt"


def _buried_variant(tmp_path, sed_refr_ic=None):
    """the optional Finnish study + Lake George's buried pools (nState 57, 58; IC 0), the
    route CAL2a F4 spliced by hand."""
    from aquatox import scenario_writer as w
    text = w.add_state_variables((ROOT / PYH).read_bytes().decode("latin-1"),
                                 (ROOT / GEORGE).read_bytes().decode("latin-1"), {57: 0.0, 58: 0.0})
    if sed_refr_ic is not None:
        text = w.apply_changes(text, {"initial:Refrac. sed. detritus:initial_cond": sed_refr_ic})
    p = tmp_path / "pyh_buried.txt"
    p.write_bytes(text.encode("latin-1"))
    return p


def test_lake_george_with_its_buried_pools_is_unchanged():
    # nothing is buried there (bed at its IC): the burial term is 0, the
    # budget closes and the budget does not change a result
    on, b = _run(GEORGE, 60)
    off, _ = _run(GEORGE, 60, on=False)
    assert _digest(on) == _digest(off)
    for nutrient in ("N", "P"):
        x = b[nutrient]
        assert abs(x["residual_kg"]) < 1e-3 * x["load_kg"], (nutrient, x)   # as before CAL2b
        assert abs(x["terms_kg"].get("burial: Buried refrac. detritus", 0.0)) < 1e-9


def test_burial_into_a_buried_pool_is_a_loss_and_the_budget_closes(tmp_path):
    series, b = _run(_buried_variant(tmp_path), 60)
    for nutrient in ("N", "P"):
        x = b[nutrient]
        assert x["terms_kg"]["burial: Buried refrac. detritus"] < 0
        assert abs(x["residual_kg"]) < 1e-4 * x["load_kg"], (nutrient, x)


def test_the_burial_booked_is_the_mass_the_buried_pool_gains(tmp_path):
    # known mass: the bed starts 5 g/m2 above its IC (2 g/m2); what the budget
    # books as burial is what the buried pool (g/m2, x area) holds at the end
    # times the sedimented refractory P and N ratios
    from aquatox.core import Simulation
    p = _buried_variant(tmp_path, sed_refr_ic=2.0)
    sim = Simulation.from_parsed(*Simulation.parse_scenario(str(p))).set_mode("aquatox")
    bed = next(sv for sv in sim.state_vars if sv.name == "Refrac. sed. detritus")
    bed.value += 5.0 * sim.env.areal_to_volumetric()
    a = sim.env.setup.first_day
    b = budget.start()
    try:
        series = run_model_on_simulation(sim, start=a, end=a + timedelta(days=10))
    finally:
        budget.stop()
    s = b.summary()["budget"]
    buried = series.series["Buried refrac. detritus"]
    days = sorted(buried)
    gained_g = (buried[days[-1]] - buried[days[0]]) * sim.env.area
    assert gained_g > 4.0 * sim.env.area                     # most of the 5 g/m2 (colonization takes some)
    for nutrient, ratio in (("P", sim.env.p2org_refr), ("N", sim.env.n2org_refr)):
        booked = -s[nutrient]["terms_kg"]["burial: Buried refrac. detritus"]
        assert booked == pytest.approx(gained_g * ratio * 1e-3, rel=1e-3)
        assert abs(s[nutrient]["residual_kg"]) < 1e-4 * s[nutrient]["load_kg"]
