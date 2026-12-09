"""Packet H13: Corrected mode's nutrient rules, one test per rule.

The "no draw from water" checks run on a toy two-compartment case (a
consumer and its food, a refractory and a labile detritus pool) built from
the bundled the optional Finnish study study, so every ratio is a real parameter."""
from pathlib import Path

import pytest

from aquatox import algae as _algae
from aquatox import classify as _classify
from aquatox import photosynthesis as _ps
from aquatox.core import Simulation
from aquatox.state import Plant

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = ROOT / "LakePyhajarviFinland.txt"


def _sim(mode=None):
    return Simulation.from_parsed(*Simulation.parse_scenario(str(FINNISH_STUDY))).set_mode(mode)


def _kind(sim, kind):
    return next(sv for sv in sim.state_vars if getattr(getattr(sv, "structure", None), "kind", None) == kind)


# ---- H13.5: no growth at zero nutrient -----------------------------------

def test_zero_nutrient_limits_fully_in_corrected_mode_only():
    assert _ps.nutrient_limit(0.0, 0.0) == 1.0                 # AQUATOX 3.2: (P + KPO4) = 0 -> 1
    assert _ps.nutrient_limit(0.0, 0.0, corrected=True) == 0.0
    assert _ps.nutrient_limit(0.0, 0.005, corrected=True) == 0.0
    assert _ps.nutrient_limit(0.01, 0.0, corrected=True) == 1.0
    assert _ps.nutrient_limit(0.01, 0.01, corrected=True) == _ps.nutrient_limit(0.01, 0.01)


@pytest.mark.parametrize("mode, expected", [("aquatox", 1.0), ("corrected", 0.0)])
def test_an_alga_with_kpo4_zero_does_not_grow_without_phosphate(mode, expected):
    sim = _sim(mode)
    _kind(sim, _classify.KIND_PHOSPHORUS).value = 0.0
    plant = next(sv for sv in sim.state_vars if isinstance(sv, Plant) and sv.params is not None
                 and sv.params.kp is not None)
    plant.params.kp = 0.0
    _, p_limit, _, _ = _algae.nutrient_limits(plant, sim.state_vars, sim.env)
    assert p_limit == expected


# ---- H13.2: consumers keep their composition; routing to poorer pools ----

from aquatox import corrected as _corrected  # noqa: E402
from aquatox import detrital_formation as _df  # noqa: E402
from aquatox import nutrient_cycling as _nc  # noqa: E402
from aquatox.solver import ODESolver  # noqa: E402
from aquatox.state import Animal  # noqa: E402

LAB = {"N": 0.079, "P": 0.018}
REFR = {"N": 0.002, "P": 0.0002}


def _balance(food, a, body, faeces, consumed=1.0):
    eaten = {n: consumed * food[n] for n in food}
    assim = {n: consumed * a * food[n] for n in food}
    return eaten, _corrected.consumer_balance(consumed, consumed * a, eaten, assim, body,
                                              faeces, LAB, REFR, 0.5)


@pytest.mark.parametrize("faeces", ["sediment", "diagenesis", "none"])
@pytest.mark.parametrize("food", [{"N": 0.002, "P": 0.0002}, {"N": 0.079, "P": 0.018},
                                  {"N": 0.12, "P": 0.03}, {"N": 0.079, "P": 0.0002}])
def test_a_consumer_never_draws_from_the_water(faeces, food):
    body = {"N": 0.1, "P": 0.014}
    eaten, (a1, egested, x, f) = _balance(food, 0.7, body, faeces)
    assert 0.0 <= a1 <= 0.7 and a1 + egested == pytest.approx(1.0)
    assert 0.0 <= x <= 0.5
    for n in ("N", "P"):
        released = eaten[n] - a1 * body[n] - f[n]
        assert released >= -1e-15, (n, released)
        assert f[n] >= 0.0


def test_a_consumer_of_rich_food_keeps_aquatox_assimilation_and_split():
    eaten, (a1, egested, x, f) = _balance({"N": 0.12, "P": 0.03}, 0.7, {"N": 0.1, "P": 0.014}, "sediment")
    assert (a1, x) == (0.7, 0.5)
    assert f["P"] == pytest.approx(0.3 * (0.5 * LAB["P"] + 0.5 * REFR["P"]))


def test_routing_moves_labile_shares_to_refractory_only_as_far_as_needed():
    pools = {k: k for k in _df.MORT_TO_DETR["animal"]}
    ratios = {_df.DISS_LAB: {"N": 0.08, "P": 0.02}, _df.DISS_REFR: {"N": 0.002, "P": 0.0002},
              _df.PART_LAB: {"N": 0.079, "P": 0.018}, _df.PART_REFR: {"N": 0.002, "P": 0.0002}}

    def ratio_of(pool, n):
        return ratios[pool][n]

    split = _df.MORT_TO_DETR["animal"]
    rich = _corrected.route(split, pools, {"N": 0.1, "P": 0.03}, ratio_of)
    assert rich == split
    poor = _corrected.route(split, pools, {"N": 0.1, "P": 0.01}, ratio_of)
    assert sum(poor.values()) == pytest.approx(1.0)
    held = sum(poor[k] * ratios[k]["P"] for k in poor)
    assert held == pytest.approx(0.01)                                # exactly the organism's P
    assert poor[_df.PART_LAB] / split[_df.PART_LAB] == pytest.approx(poor[_df.DISS_LAB] / split[_df.DISS_LAB])


def _evaluated(mode, phosphate=None):
    sim = _sim(mode)
    if phosphate is not None:
        _kind(sim, _classify.KIND_PHOSPHORUS).value = phosphate
    f = ODESolver._make_rate_fn(sim.state_vars, sim.env, 1.0, sim.env.setup.first_day)
    f(0.0, [sv.value for sv in sim.state_vars])
    p_terms, n_terms = {}, {}
    _nc.biota_rates(sim.state_vars, sim.env, p_terms, n_terms)
    return sim, p_terms, n_terms


def test_no_organism_term_draws_from_the_water_in_corrected_mode():
    """One evaluation of the optional Finnish study: Aquatox mode takes P from the water for
    consumption (Chironomid, Smelt; CLAUDE.md 5.102 H13.1), Corrected mode
    takes none for any organism process; only assimilation removes."""
    _, p_aq, _ = _evaluated("aquatox")
    assert min(v for k, v in p_aq.items() if "consumption" in k) < 0
    sim, p_terms, n_terms = _evaluated("corrected")
    animals = {sv.name for sv in sim.state_vars if isinstance(sv, Animal)}
    for terms in (p_terms, n_terms):
        for name in animals:
            pair = (terms.get(f"{name}: consumption (food vs own ratio)", 0.0)
                    + terms.get(f"{name}: defecation", 0.0))
            assert pair >= -1e-15, (name, pair)
        for key, value in terms.items():
            if key.endswith((": mortality", ": excretion", ": respiration", ": gamete", ": sinking")):
                assert value >= -1e-15, (key, value)


def test_detrital_formation_follows_the_routed_split():
    """Organic matter is conserved whatever the routing: what the organisms
    lose to mortality, excretion and sinking all arrives in detritus."""
    for mode in ("aquatox", "corrected"):
        sim, _, _ = _evaluated(mode)
        losses = sim.env.organism_losses
        formed = _df.formation_rates(sim.state_vars, sim.env)
        lost = sum(r["mortality"] + r["excretion"] + r.get("gamete", 0.0) + r["sink"]
                   + (r.get("respiration", 0.0) if r["group"] == "animal" else 0.0)
                   for r in losses.values())
        assert sum(formed.values()) == pytest.approx(lost, rel=1e-12)


# ---- H13.3: colonization limited by available nutrient --------------------

from aquatox.state import Detritus  # noqa: E402


def test_the_colonization_limit_is_the_manuals_for_n_and_monod_for_p():
    assert _corrected.colonization_limit(0.05, 0.05, 1.0) == 0.0          # N <= MinN (eq. 158)
    assert _corrected.colonization_limit(0.5, 0.5, 0.0) == 0.0            # no phosphate
    assert _corrected.colonization_limit(0.6, 0.5, 0.005) == pytest.approx(0.5)
    assert _corrected.colonization_limit(0.2, 0.05, 1.0) == pytest.approx(0.15 / 0.30)
    assert _corrected.colonization_limit(1.0, 0.0, None) == pytest.approx(0.9 / 1.05)


def test_colonization_stops_without_phosphate_in_corrected_mode_only():
    for mode in ("aquatox", "corrected"):
        sim = _sim(mode)
        refr = next(sv for sv in sim.state_vars if isinstance(sv, Detritus) and sv.type == "refractory"
                    and sv.layer == "water" and sv.value > 0)
        before = refr.colonization(sim.state_vars, sim.env)
        _kind(sim, _classify.KIND_PHOSPHORUS).value = 0.0
        after = refr.colonization(sim.state_vars, sim.env)
        assert before > 0
        if mode == "aquatox":
            assert after == before
        else:
            assert after == 0.0


# ---- H13.4: the availability guard -----------------------------------------

from aquatox import solver as _solver  # noqa: E402


def _rates_at(mode, phosphate, step):
    """One evaluation with phosphate at ``phosphate`` and every alga at 1000x
    its initial biomass with KPO4 = 0 (Cryptomonas' case, CLAUDE.md 5.66), so
    that uptake dominates the derivative."""
    sim = _sim(mode)
    po4 = _kind(sim, _classify.KIND_PHOSPHORUS)
    po4.value = phosphate
    for sv in sim.state_vars:
        if isinstance(sv, Plant):
            sv.value *= 1000.0
            if sv.params is not None and sv.params.kp is not None:
                sv.params.kp = 0.0
    f = ODESolver._make_rate_fn(sim.state_vars, sim.env, 1.0, sim.env.setup.first_day)
    _solver.CURRENT_STEP[0] = step
    y = [sv.value for sv in sim.state_vars]
    rates = f(0.0, y)
    return sim, dict(zip((sv.name for sv in sim.state_vars), rates)), po4


def test_the_guard_keeps_a_step_from_taking_more_phosphate_than_there_is():
    """Phosphate nearly gone: Aquatox mode's step would take it below zero
    (the deficit CheckZeroState then creates, CLAUDE.md 5.99); in Corrected
    mode uptake is scaled so S + h x dS/dt >= 0."""
    step = 0.5
    for phosphate in (1e-6, 1e-9):
        _, aq, po4 = _rates_at("aquatox", phosphate, step)
        assert phosphate + step * aq[po4.name] < 0
        _, co, po4 = _rates_at("corrected", phosphate, step)
        assert phosphate + step * co[po4.name] >= -1e-15


def test_the_guard_conserves_p_and_organic_matter():
    """What the guard takes back from the algae and from colonization it
    returns to phosphate and to the refractory pools: the P-weighted sum of
    the changes is zero, and so is the organic matter moved."""
    from aquatox import p_ledger as _pl

    sim = _sim("corrected")
    po4 = _kind(sim, _classify.KIND_PHOSPHORUS)
    po4.value = 1e-7
    for sv in sim.state_vars:
        if isinstance(sv, Plant):
            sv.value *= 1000.0
            if sv.params is not None and sv.params.kp is not None:
                sv.params.kp = 0.0
    f = ODESolver._make_rate_fn(sim.state_vars, sim.env, 1.0, sim.env.setup.first_day)
    f(0.0, [sv.value for sv in sim.state_vars])
    uptake = []
    _nc.biota_rates(sim.state_vars, sim.env, None, None, uptake)
    rates = [0.0] * len(sim.state_vars)
    rates[sim.state_vars.index(po4)] = -1.0          # a derivative that would empty the pool
    changes = _corrected.availability_guard(sim.state_vars, sim.env, rates, 0.5, uptake)
    assert changes and changes[po4.name] > 0
    p = sum(x * _pl.p_content_and_volume(sv, sim.env)[0] for sv in sim.state_vars
            if (x := changes.get(sv.name)) and _pl.p_content_and_volume(sv, sim.env) is not None)
    assert p == pytest.approx(0.0, abs=1e-12 * changes[po4.name])
    organic = sum(changes.get(sv.name, 0.0) for sv in sim.state_vars
                  if isinstance(sv, (Plant, Detritus)))
    plants_cut = -sum(changes.get(sv.name, 0.0) for sv in sim.state_vars if isinstance(sv, Plant))
    assert organic == pytest.approx(-plants_cut)      # detritus terms cancel among themselves


def test_the_guard_does_nothing_with_phosphate_to_spare():
    sim = _sim("corrected")
    f = ODESolver._make_rate_fn(sim.state_vars, sim.env, 1.0, sim.env.setup.first_day)
    f(0.0, [sv.value for sv in sim.state_vars])
    uptake = []
    _nc.biota_rates(sim.state_vars, sim.env, None, None, uptake)
    rates = [0.0] * len(sim.state_vars)
    assert _corrected.availability_guard(sim.state_vars, sim.env, rates, 0.5, uptake) == {}


def _guard_with_short_ammonia(nitrate_value):
    """Ammonia short of the algae's uptake (as colonization leaves it), nitrate
    at ``nitrate_value``; returns (sim, uptake, rates before, changes)."""
    sim = _sim("corrected")
    nh4 = _kind(sim, _classify.KIND_AMMONIA)
    no3 = _kind(sim, _classify.KIND_NITRATE)
    nh4.value, no3.value = 0.01, nitrate_value
    for sv in sim.state_vars:
        if isinstance(sv, Plant):
            sv.value *= 1000.0
    f = ODESolver._make_rate_fn(sim.state_vars, sim.env, 1.0, sim.env.setup.first_day)
    f(0.0, [sv.value for sv in sim.state_vars])
    uptake = []
    _nc.biota_rates(sim.state_vars, sim.env, None, None, uptake)
    rates = [0.0] * len(sim.state_vars)
    u_nh4 = sum(up.get("NH4", 0.0) for _, _, up in uptake)
    nh4.value = 0.2 * 0.5 * u_nh4                    # a fifth of one step's uptake is there
    rates[sim.state_vars.index(nh4)] = -u_nh4        # the algae's ammonia uptake would empty it
    rates[sim.state_vars.index(no3)] = -sum(up.get("NO3", 0.0) for _, _, up in uptake)
    before = list(rates)
    changes = _corrected.availability_guard(sim.state_vars, sim.env, rates, 0.5, uptake)
    return sim, uptake, before, rates, changes


def test_short_ammonia_is_made_up_from_nitrate_and_does_not_stop_photosynthesis():
    """Packet K7A: an alga that draws a trace of ammonia was cut by the
    ammonia factor (the smallest factor) although nitrate was plentiful. Now
    the ammonia it cannot get comes from nitrate: no photosynthesis is cut,
    nitrate pays, ammonia is spared, and N is conserved."""
    sim, uptake, before, rates, changes = _guard_with_short_ammonia(0.5)
    nh4 = _kind(sim, _classify.KIND_AMMONIA)
    no3 = _kind(sim, _classify.KIND_NITRATE)
    assert any(up.get("NH4", 0.0) > 0 for _, _, up in uptake)
    assert not any(changes.get(p.name, 0.0) for p, _, _ in uptake)      # no plant cut
    assert changes[nh4.name] > 0 and changes[no3.name] < 0
    assert changes[nh4.name] == pytest.approx(-changes[no3.name])
    assert nh4.value + 0.5 * rates[sim.state_vars.index(nh4)] >= -1e-15


def test_without_nitrate_short_ammonia_still_cuts_photosynthesis():
    sim, uptake, before, rates, changes = _guard_with_short_ammonia(0.0)
    nh4 = _kind(sim, _classify.KIND_AMMONIA)
    assert any(changes.get(p.name, 0.0) < 0 for p, _, _ in uptake)
    assert nh4.value + 0.5 * rates[sim.state_vars.index(nh4)] >= -1e-15
