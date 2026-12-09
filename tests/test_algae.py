# tests/test_algae.py
"""Wiring D1+D2 into a real net growth rate for Plant.rate() -- manual eq.
(34)-(36). See aquatox/algae.py's module docstring for the architecture and
the deliberate simplifications, and CLAUDE.md 5.22 for the evidence behind
each."""
import math
from datetime import timedelta
from pathlib import Path

import pytest

from aquatox.core import Simulation
from aquatox.state import Plant
from aquatox import photosynthesis as ps

ROOT = Path(__file__).resolve().parent.parent
LAKE_SCENARIOS = [
    "LakePyhajarviFinland.txt",
    "Lake George NY.txt",
    "Lake Jesup FL.txt",
    "Lake Ontario PCBs.txt",
    "Onondaga Lake NY Sed Diagenesis.txt",
]


# ---------------------------------------------------------------------------
# PlantParams attachment
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stem", LAKE_SCENARIOS + ["Skensved Denmark TCE.txt"])
def test_every_plant_state_variable_gets_matched(stem):
    """No bundled scenario's Plant is left with params=None (which would
    silently fall back to the Stage-1 placeholder instead of the real
    growth/loss equations)."""
    sim = Simulation.load_scenario(str(ROOT / stem))
    plants = [sv for sv in sim.state_vars if isinstance(sv, Plant)]
    assert plants
    unmatched = [p.name for p in plants if p.params is None]
    assert unmatched == []


def test_macrophytes_route_to_macrophyte_net_rate_not_algae():
    """Macrophytes are packet D3 -- Plant.rate() must route them to
    aquatox.algae.macrophyte_net_rate, not plant_net_rate (algae's eq. 36
    against a macrophyte's very different eq. 86 structure would be wrong,
    even though many parameter names overlap)."""
    sim = Simulation.load_scenario(str(ROOT / "Skensved Denmark TCE.txt"))
    macrophyte = next(
        sv for sv in sim.state_vars
        if isinstance(sv, Plant) and sv.params is not None and sv.params.plant_type == "Macrophytes"
    )
    t0 = sim.env.setup.first_day
    rate = macrophyte.rate(t0, 1.0, sim.env, sim.state_vars)
    assert math.isfinite(rate)
    # Not the Stage-1 placeholder's exact 0.0 (max_growth=mortality_rate=0
    # for every classified Plant) -- a real computed rate.
    assert rate != 0.0


# ---------------------------------------------------------------------------
# Stability: every well-behaved (non-Skensved) scenario stays finite and
# non-negative over a real run. Not a Windows-reference accuracy check --
# packet D1/D2's own equations are already tested against the manual; this
# is the wiring's own contract (see the module docstring's simplifications).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stem", LAKE_SCENARIOS)
def test_phytoplankton_biomass_stays_finite_and_non_negative(stem):
    sim = Simulation.load_scenario(str(ROOT / stem))
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=60))
    plants = [sv for sv in sim.state_vars if isinstance(sv, Plant) and sv.params is not None]
    assert plants
    for p in plants:
        assert math.isfinite(p.value), f"{p.name} went non-finite"
        assert p.value >= 0.0, f"{p.name} went negative: {p.value}"


def test_skensved_plants_stay_finite_with_a_positive_manning_volume():
    """Skensved's volume used to go negative within the first day (the
    Dynamic method on a stream reach), driving a negative depth into eq.
    (39)'s light limitation and extreme biomass swings (CLAUDE.md 5.22,
    5.23). Packet H7 reads its ``Calc_Method`` 0, Manning's method, and the
    volume now follows Windows' (CLAUDE.md 5.59). A short window keeps the
    routine suite fast; the plants must stay finite and the volume
    positive."""
    sim = Simulation.load_scenario(str(ROOT / "Skensved Denmark TCE.txt"))
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=5))
    assert sim.env.volume > 0.0
    plants = [sv for sv in sim.state_vars if isinstance(sv, Plant) and sv.params is not None]
    for p in plants:
        assert math.isfinite(p.value), f"{p.name} went non-finite"


# ---------------------------------------------------------------------------
# The overflow this wiring found and fixed in nutrient_limit (CLAUDE.md 5.22)
# ---------------------------------------------------------------------------

def test_nutrient_limit_is_clamped_for_a_negative_available_nutrient():
    """Real Lake Jesup phosphorus goes slightly negative (CLAUDE.md 5.18's
    own documented finding); feeding that into the unclamped Michaelis-
    Menten formula crashed sinking_acceleration (eq. 71) with an
    OverflowError on a real 60-day run before this clamp existed."""
    assert ps.nutrient_limit(-0.0146, 0.02) == pytest.approx(0.0)
    # near the pole at concentration == -half_sat, the raw ratio swings to
    # a large *positive* value instead (both terms negative and nearly
    # equal) -- the upper clamp catches that side too.
    assert ps.nutrient_limit(-0.0201, 0.02) == pytest.approx(1.0)
    # ordinary, non-negative inputs are unaffected by the clamp
    assert ps.nutrient_limit(0.005, 0.005) == pytest.approx(0.5)


def test_full_jesup_run_no_longer_overflows():
    """Regression pin for the exact crash found wiring D1/D2 into
    Plant.rate(): a 60-day run on real Lake Jesup data raised
    OverflowError in aquatox.algae_losses.sinking_acceleration before
    nutrient_limit was clamped."""
    sim = Simulation.load_scenario(str(ROOT / "Lake Jesup FL.txt"))
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=60))  # must not raise
    assert len(sim.output_results()) == 61


def test_cyanobacteria_fix_nitrogen_by_the_setups_ratio_rule():
    """TPlant.IsFixingN with NFix_UseRatio: (NH4 + NO3)/PO4 < NtoPRatio, and
    never with PO4 at 0; NLimit is 1 while fixing (CLAUDE.md 5.91)."""
    from types import SimpleNamespace
    from aquatox.algae import nutrient_limits
    from aquatox import classify as _c
    from aquatox.state import Plant, PlantParams

    def nutrient(kind, value):
        return SimpleNamespace(name=kind, value=value, structure=SimpleNamespace(kind=kind))

    params = PlantParams(name="Syn", plant_type="Phytoplankton", kn=0.22, kp=0.003, taxonomic_type="BlueGreens")
    plant = Plant.__new__(Plant)
    plant.name, plant.params, plant.value = "Cyanobacteria2: [Syn]", params, 1.0
    env = SimpleNamespace(setup=SimpleNamespace(flags={"NFix_UseRatio": True}, numbers={"NtoPRatio": 7.0}))
    low_p = [nutrient(_c.KIND_AMMONIA, 0.0), nutrient(_c.KIND_NITRATE, 0.003), nutrient(_c.KIND_PHOSPHORUS, 0.0)]
    # PO4 0: not fixing, so N-limited by KN; the KN/2 rule alone would fix.
    assert nutrient_limits(plant, low_p, env)[0] == pytest.approx(0.003 / 0.223)
    assert nutrient_limits(plant, low_p)[0] == 1.0
    ratio_low = [nutrient(_c.KIND_AMMONIA, 0.0), nutrient(_c.KIND_NITRATE, 0.01), nutrient(_c.KIND_PHOSPHORUS, 0.01)]
    assert nutrient_limits(plant, ratio_low, env)[0] == 1.0
