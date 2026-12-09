"""Phase J, J1: the calibration evaluator (aquatox.evaluator)."""
from datetime import datetime
from pathlib import Path

import pytest

from aquatox import evaluator as ev
from aquatox import parameter_vector as pv
from aquatox.core import Simulation
from aquatox.regression import run_model_on_simulation
from aquatox.solver import ODESolver
from aquatox.state import Animal, Plant

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = ROOT / "LakePyhajarviFinland.txt"
ONONDAGA = ROOT / "Onondaga Lake NY Sed Diagenesis.txt"
WINDOW = (datetime(1992, 1, 1), datetime(1992, 1, 11))


def _fresh_sims(path=FINNISH_STUDY):
    env, svs = Simulation.parse_scenario(str(path))
    return Simulation.from_parsed(env, svs)


# ---- The vector ---------------------------------------------------------

def test_the_five_classes_are_told_apart_by_the_key():
    assert ev.entry_class("plant:Cyclotella nana:p_max") == ev.SHARED
    assert ev.entry_class("animal:Daphnia:c_max") == ev.SHARED
    assert ev.entry_class("site:water_extinction") == ev.SITE
    assert ev.entry_class("site:7/k_nitri") == ev.SITE
    assert ev.entry_class("diagenesis:kpop1") == ev.SITE
    assert ev.entry_class("group:phytoplankton.diatoms:p_max") == ev.GROUP
    assert ev.entry_class("init:fish") == ev.INITIAL
    assert ev.entry_class("structural:fishing:Smelt") == ev.STRUCTURAL
    with pytest.raises(ev.VectorError):
        ev.entry_class("nonsense:x:y")


def test_structural_entries_are_not_for_the_optimizer_by_default():
    assert not ev.Entry("structural:switch:NFix_UseRatio", 1.0).for_optimizer
    assert ev.Entry("structural:fishing:Smelt", 0.1, optimize=True).for_optimizer
    assert ev.Entry("group:fish.game_fish:c_max", 1.0).for_optimizer


def test_groups_come_from_the_file_records():
    sim = _fresh_sims()
    g = ev.groups(sim.state_vars)
    assert sorted(sv.params.name for sv in g["phytoplankton.other_algae"]) == ["Cryptomonad", "Dinoflagellate"]
    assert sorted(sv.params.name for sv in g["plankton_invert.susp_feeder"]) == [
        "Cladoceran", "Daphnia", "Rotifer, Keratella"]
    assert len(g["fish.game_fish"]) == 5
    assert all(isinstance(sv, Plant) for sv in g["phytoplankton.diatoms"])


def test_canonical_vector_is_exact_and_order_independent():
    a = ev.Vector({"group:fish.game_fish:c_max": 1.1, "init:fish": 0.9})
    b = ev.Vector({"init:fish": 0.9, "group:fish.game_fish:c_max": 1.1})
    assert a.canonical() == b.canonical()
    c = ev.Vector({"init:fish": 0.9000000000000001, "group:fish.game_fish:c_max": 1.1})
    assert c.canonical() != a.canonical()


# ---- (c) a grouped multiplier ---------------------------------------------

def _all_fields(sim):
    out = {}
    for sv in sim.state_vars:
        if isinstance(sv, (Plant, Animal)) and sv.params is not None:
            names = pv._PLANT_FIELDS if isinstance(sv, Plant) else pv._ANIMAL_FIELDS
            for f in names:
                out[(sv.params.name, f)] = getattr(sv.params, f)
    return out


def test_group_multiplier_of_one_is_a_no_op_and_two_changes_only_that_group():
    base = _all_fields(_fresh_sims())
    one = _fresh_sims()
    ev.apply_vector({None: one}, ev.Vector({"group:phytoplankton.other_algae:p_max": 1.0}))
    assert _all_fields(one) == base

    two = _fresh_sims()
    ev.apply_vector({None: two}, ev.Vector({"group:phytoplankton.other_algae:p_max": 2.0}))
    after = _all_fields(two)
    changed = {k for k in base if after[k] != base[k]}
    assert changed == {("Cryptomonad", "p_max"), ("Dinoflagellate", "p_max")}
    for k in changed:
        assert after[k] == 2.0 * base[k]


def test_initial_value_multipliers():
    sim = _fresh_sims()
    fish = {sv.name: sv.value for sv in sim.state_vars
            if isinstance(sv, Animal) and sv.params is not None and sv.params.animal_type == "Fish"}
    other = {sv.name: sv.value for sv in sim.state_vars if sv.name not in fish}
    ev.apply_vector({None: sim}, ev.Vector({"init:fish": 1.5}))
    for sv in sim.state_vars:
        if sv.name in fish:
            assert sv.value == 1.5 * fish[sv.name]
        else:
            assert sv.value == other[sv.name]
    with pytest.raises(ev.VectorError, match="sediment_p"):
        ev.apply_vector({None: _fresh_sims()}, ev.Vector({"init:sediment_p": 2.0}))


def test_the_sediment_p_store_is_every_diagenesis_p_compartment():
    sim = _fresh_sims(ONONDAGA)
    names = sorted(sv.name for sv in ev.initial_members(sim.state_vars, "sediment_p"))
    assert names == ["L1 PO4", "L2 PO4", "L2 POP_G1", "L2 POP_G2", "L2 POP_G3"]


def test_diagenesis_parameters_are_addressable():
    sim = _fresh_sims(ONONDAGA)
    old = sim.env.diagenesis.params["kpop1"]
    ev.apply_vector({None: sim}, ev.Vector({"diagenesis:kpop1": 2 * old}))
    assert sim.env.diagenesis.params["kpop1"] == 2 * old
    with pytest.raises(ev.VectorError):
        ev.apply_vector({None: _fresh_sims()}, ev.Vector({"diagenesis:kpop1": 1.0}))


def test_site_and_structural_entries():
    sim = _fresh_sims()
    ev.apply_vector({None: sim}, ev.Vector({
        "site:water_extinction": 0.3, "structural:fishing:Smelt": 0.01,
        "structural:switch:NFix_UseRatio": 1.0,
    }))
    assert sim.env.water_extinction == 0.3
    assert pv.get_values(sim, ["animal:Smelt:fishing_frac"]) == [0.01]
    assert sim.env.setup.flags["NFix_UseRatio"] is True
    with pytest.raises(ev.VectorError, match="not a site field"):
        ev.apply_vector({None: _fresh_sims()}, ev.Vector({"site:volume": 1.0}))


# ---- (a) the default vector reproduces the unmodified run -----------------

def test_default_vector_reproduces_the_unmodified_run_bit_for_bit():
    vector = ev.default_vector(FINNISH_STUDY)
    kinds = {e.kind for e in vector}
    assert kinds == set(ev.ENTRY_CLASSES)
    result = ev.evaluate(FINNISH_STUDY, vector, window=WINDOW)
    assert result.ok, result.reason
    assert result.forced_fixed_step and result.fix_step_size == 0.1

    sim = _fresh_sims()
    sim.env.setup.use_fix_step_size = True
    sim.solver = ODESolver.from_setup(sim.env.setup)
    sim.run(time_start=WINDOW[0], time_end=WINDOW[1])
    model = run_model_on_simulation(sim, already_run=True)
    for name in ev.TARGETS:
        assert result.output.series[name] == model.series[name], name


# ---- (b) parallel equals serial -----------------------------------------

def test_eight_parallel_evaluations_equal_the_same_eight_serially():
    vectors = [{"group:phytoplankton.diatoms:p_max": 0.8 + 0.05 * i,
                "init:fish": 1.0 + 0.1 * i} for i in range(8)]
    serial = ev.evaluate_many(FINNISH_STUDY, vectors, max_workers=1, window=WINDOW)
    parallel = ev.evaluate_many(FINNISH_STUDY, vectors, max_workers=8, window=WINDOW)
    assert all(r.ok for r in serial + parallel)
    for s, p in zip(serial, parallel):
        assert s.vector == p.vector
        assert s.output.series == p.output.series
    # and the vectors did differ
    assert serial[0].output.series != serial[7].output.series


# ---- failure is a result ------------------------------------------------

def test_a_bad_entry_is_a_failed_result_not_an_exception():
    result = ev.evaluate(FINNISH_STUDY, {"plant:No Such Alga:p_max": 1.0}, window=WINDOW)
    assert result.status == "failed" and "No Such Alga" in result.reason
    assert result.segments == {}


def test_a_wall_clock_limit_is_a_failed_result():
    result = ev.evaluate(FINNISH_STUDY, {}, window=(datetime(1992, 1, 1), datetime(1993, 1, 1)),
                         time_limit=1.0)
    assert result.status == "failed" and result.reason.startswith("stalled")


def test_a_non_finite_vector_value_is_refused():
    """max(0, nan) is 0 in Python: a NaN extinction coefficient would run to
    a finite, wrong answer, so the vector itself is checked."""
    result = ev.evaluate(FINNISH_STUDY, {"site:water_extinction": float("nan")}, window=WINDOW)
    assert result.status == "failed" and "not finite" in result.reason


def test_non_finite_state_is_a_failed_result(monkeypatch):
    """A NaN in a state that is not among the kept outputs fails the run too."""
    real = ev.apply_vector

    def poison(sims, vector):
        real(sims, vector)
        for sim in sims.values():
            for sv in sim.state_vars:
                if isinstance(sv, Animal) and sv.params is not None and sv.params.animal_type == "Fish":
                    sv.value = float("nan")

    monkeypatch.setattr(ev, "apply_vector", poison)
    result = ev.evaluate(FINNISH_STUDY, {}, window=WINDOW)
    assert result.status == "failed" and "non-finite" in result.reason and "nan" in result.reason


def test_the_wall_clock_limit_holds_in_worker_processes():
    results = ev.evaluate_many(FINNISH_STUDY, [{}, {"init:fish": 1.0}], max_workers=2,
                               window=WINDOW, time_limit=0.001)
    assert [r.status for r in results] == ["failed", "failed"]


# ---- the cache ----------------------------------------------------------

@pytest.mark.needs_file("LakePyhajarviFinland.txt")
def test_the_cache_returns_the_same_result(tmp_path):
    vec = {"group:phytoplankton.diatoms:p_max": 1.2}
    first = ev.evaluate(FINNISH_STUDY, vec, window=WINDOW, cache=tmp_path)
    second = ev.evaluate(FINNISH_STUDY, vec, window=WINDOW, cache=tmp_path)
    assert first.ok and not first.cache_hit and second.cache_hit
    assert first.output.series == second.output.series
    other = ev.evaluate(FINNISH_STUDY, {"group:phytoplankton.diatoms:p_max": 1.2 + 1e-12},
                        window=WINDOW, cache=tmp_path)
    assert not other.cache_hit


def test_a_timeout_is_not_cached(tmp_path):
    w = (datetime(1992, 1, 1), datetime(1993, 1, 1))
    assert ev.evaluate(FINNISH_STUDY, {}, window=w, time_limit=1.0, cache=tmp_path).status == "failed"
    assert not list(tmp_path.rglob("*.pkl"))


def test_the_cache_key_names_study_vector_window_and_code():
    st = ev.load_study(FINNISH_STUDY)
    v = ev.Vector({"init:fish": 1.0})
    k = ev.cache_key(st, v, WINDOW, ev.TARGETS, None)
    assert k != ev.cache_key(st, v, (WINDOW[0], datetime(1992, 1, 12)), ev.TARGETS, None)
    assert k != ev.cache_key(st, ev.Vector({"init:fish": 1.1}), WINDOW, ev.TARGETS, None)
    assert ev.code_version()


# ---- (d) a linked study -------------------------------------------------


# ---- J4b: the step mode ----------------------------------------------------

@pytest.mark.needs_file("LakePyhajarviFinland.txt")
def test_step_file_keeps_the_studys_own_setting_and_is_recorded(tmp_path):
    fixed = ev.evaluate(FINNISH_STUDY, {}, window=WINDOW)
    own = ev.evaluate(FINNISH_STUDY, {}, window=WINDOW, step="file", cache=tmp_path)
    assert (fixed.step, fixed.used_fix_step, fixed.forced_fixed_step) == ("fixed", True, True)
    assert (own.step, own.used_fix_step, own.forced_fixed_step) == ("file", False, False)
    assert own.output.series != fixed.output.series
    st = ev.load_study(FINNISH_STUDY)
    v = ev.Vector({})
    assert ev.cache_key(st, v, WINDOW, ev.TARGETS, None, step="file") != \
        ev.cache_key(st, v, WINDOW, ev.TARGETS, None, step="fixed")
    with pytest.raises(ValueError):
        ev.evaluate(FINNISH_STUDY, {}, step="adaptive")


@pytest.mark.needs_file("LakePyhajarviFinland.txt")
def test_an_extra_is_cached_under_its_name(tmp_path):
    from aquatox.screening import budget_extra
    first = ev.evaluate(FINNISH_STUDY, {}, window=WINDOW, extra=budget_extra, cache=tmp_path)
    again = ev.evaluate(FINNISH_STUDY, {}, window=WINDOW, extra=budget_extra, cache=tmp_path)
    plain = ev.evaluate(FINNISH_STUDY, {}, window=WINDOW, cache=tmp_path)
    assert again.cache_hit and not plain.cache_hit
    assert again.output.extras.keys() == first.output.extras.keys() and not plain.output.extras


def test_progress_is_called_per_completed_run():
    seen = []
    ev.evaluate_many(FINNISH_STUDY, [{}, {"init:fish": 1.1}], max_workers=2, window=WINDOW,
                     progress=lambda i, r: seen.append((i, r.status)))
    assert sorted(seen) == [(0, "ok"), (1, "ok")]
