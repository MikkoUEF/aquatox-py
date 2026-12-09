# tests/test_toxicant_wiring.py
"""The toxicant chain in Windows' units and structure (aquatox/toxicant.py,
CLAUDE.md 5.81), its parsers (aquatox/io_utils.py), and the Lake Ontario
PCB reference it reproduces."""
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from aquatox.core import Simulation
from aquatox.io_utils import ScenarioIO
from aquatox.state import Toxicant
from aquatox import toxicant as _tox

ROOT = Path(__file__).resolve().parent.parent
SKENSVED = str(ROOT / "Skensved Denmark TCE.txt")
ONTARIO = str(ROOT / "Lake Ontario PCBs.txt")
ONTARIO_REF = ROOT / "tests" / "references" / "Lake Ontario PCBs.txt"


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def test_chemical_params_parses_tces_real_chapter_8_constants():
    env, _ = ScenarioIO.load_initial_conditions(SKENSVED)
    chem = env.chemicals[0]
    assert chem.name == "TCE"
    params = chem.params
    assert params is not None
    assert params.pka == 0.0
    assert params.chem_is_base is False
    assert params.en == pytest.approx(18000.0)
    assert params.km_degr_anaerobic == pytest.approx(5e-4)
    assert params.calc_kp_sed is True
    assert params.k_p_sed == pytest.approx(60.7)
    assert params.k1_detritus == pytest.approx(1.39)


def test_animal_and_plant_tox_records_parse_tces_real_values():
    text = Path(SKENSVED).read_text(encoding="utf-8", errors="ignore")
    animal_records = ScenarioIO.parse_animal_tox_records(text)
    plant_records = ScenarioIO.parse_plant_tox_records(text)
    assert len(animal_records) == 7
    assert len(plant_records) == 4
    daphnia = next(r for r in animal_records if r.animal_name == "Daphnia")
    assert daphnia.entered_k2 == pytest.approx(179.110720473518)
    macrophytes = next(r for r in plant_records if r.plant_name == "Macrophytes")
    assert macrophytes.k2 == pytest.approx(0.631334892443266)


def test_tox_records_pair_by_the_organisms_toxicity_record():
    """Windows pairs an organism with the record its ToxicityRecord names
    (TAnimal/TPlant.ChangeData), not by its own name: Ontario's Alewife and
    Sculpin use "Minnow", Mysid "Stonefly", Cryptomonas "Greens"."""
    _, state_vars = ScenarioIO.load_initial_conditions(ONTARIO)
    record = {sv.name: sv.tox_record for sv in state_vars
              if isinstance(sv, Toxicant) and sv.chemical_index == 1 and not sv.is_dissolved}
    assert record["T1Alewife"].animal_name == "Minnow"
    assert record["T1Sculpin"].animal_name == "Minnow"
    assert record["T1Mysid"].animal_name == "Stonefly"
    assert record["T1Smelt"].animal_name == "Bluegill"
    assert record["T1Cryptomonas"].plant_name == "Greens"


def test_a_toxicant_does_not_rename_its_carriers_prey():
    """A toxicant shares its carrier's nState and is written "Undisplayed";
    it used to overwrite the prey index, so no animal of a toxicant study
    ate at all (CLAUDE.md 5.81)."""
    sim = Simulation.load_scenario(ONTARIO)
    prey = {i.prey for i in sim.env.food_web.interactions if "Alewife" in i.predator}
    assert prey == {"SuspFeeder5: [Cladoceran]", "DepFeeder1: [Amphipod]", "PredInvt1: [Mysid]"}


# ---------------------------------------------------------------------------
# Representation: ug/L in the carrier, ppb derived
# ---------------------------------------------------------------------------

def test_initial_ppb_becomes_ug_per_litre_of_water():
    """Convert_Initial_Condition_Units: State = IC x Wet2Dry / 1e6 x Carrier,
    Wet2Dry 1 for detritus (the carrier already in g/m3)."""
    sim = Simulation.load_scenario(ONTARIO)
    by_name = {sv.name: sv for sv in sim.state_vars}
    tox = by_name["T1R detr sed"]
    carrier = by_name[tox.carrier_name]
    assert tox.value == pytest.approx(159.0 / 1e6 * carrier.value)
    assert _tox.output_ppb(tox, carrier) == pytest.approx(159.0)


def test_output_ppb_is_wet_weight_for_organisms_and_dry_for_detritus():
    from aquatox.state import Detritus
    fish = _animal("fish", wet2dry=5.0)
    detr = Detritus(name="d", value=2.0, units="g/m3", type="labile", layer="water", phase="particulate")
    tox = Toxicant(name="t", value=1e-6, units="ug/L")
    assert _tox.output_ppb(tox, fish) == pytest.approx(1e-6 / 2.0 * 1e6 / 5.0)
    assert _tox.output_ppb(tox, detr) == pytest.approx(1e-6 / 2.0 * 1e6)
    assert _tox.ppb(1e-20, 2.0) == 0.0   # below Tiny


# ---------------------------------------------------------------------------
# The Windows functions, one by one
# ---------------------------------------------------------------------------

def _animal(name, **params):
    from aquatox.state import Animal, AnimalParams
    return Animal(name=name, value=2.0, units="g/m3", biomass=2.0, max_growth=0.0, mortality_rate=0.0,
                  feeding_prefs={}, consumption_rate=0.0, params=AnimalParams(name=name, **params))


def _chem(log_kow=6.0, base=False, calc_kp_sed=True):
    params = SimpleNamespace(chem_is_base=base, pka=0.0, calc_kp_sed=calc_kp_sed, k_p_sed=100.0,
                             k1_detritus=1.39)
    return SimpleNamespace(params=params, log_kow=log_kow)


def test_kom_follows_calculate_kom_by_compartment():
    chem = _chem()
    state = _tox._chemical_state(chem, 7.0)
    kow = 1e6
    assert _tox._kom_by("refractory", "dissolved", chem, state) == pytest.approx(2.88 * kow ** 0.67 * 0.526)
    assert _tox._kom_by("labile", "dissolved", chem, state) == pytest.approx(0.88 * kow * 0.526)
    assert _tox._kom_by("labile", "particulate", chem, state) == pytest.approx(23.44 * kow ** 0.61 * 0.526)
    assert _tox._kom_by("labile", "sediment", chem, state) == pytest.approx(23.44 * kow ** 0.61 * 0.526)
    assert _tox._kom_by("refractory", "particulate", chem, state) == pytest.approx(1.38 * kow ** 0.82)
    user = _chem(calc_kp_sed=False)
    assert _tox._kom_by("refractory", "sediment", user, _tox._chemical_state(user, 7.0)) == pytest.approx(52.6)


def test_sorption_is_limited_by_the_partition_and_desorption_is_first_order():
    # Half way to the partition: half the uptake.
    full = _tox.sorption(1.39, 1000.0, 0.01, 0.0, 2.0)
    assert full == pytest.approx(1.39 * 0.01 * 2.0 * 1e-6)
    assert _tox.sorption(1.39, 1000.0, 0.01, 5.0, 2.0) == pytest.approx(full / 2)
    assert _tox.sorption(1.39, 1000.0, 0.01, 20.0, 2.0) == 0.0
    assert _tox.desorption(1.39, 1000.0, 3.0) == pytest.approx(1.39 / 1000.0 * 3.0)


def test_weff_and_gut_efficiency():
    assert _tox.weff_tox(1.0, 1.0) == 0.1
    assert _tox.weff_tox(5.0, 1.0) == pytest.approx(0.55)
    assert _tox.weff_tox(7.0, 1.0) == pytest.approx(0.1 + 0.45 - 0.23)
    invert = _animal("SuspFeeder1: [x]", animal_type="Pelagic Invert")
    trout = _animal("LgGameFish1: [t]", animal_type="Fish")
    smelt = _animal("SmGameFish1: [s]", animal_type="Fish")
    assert _tox.gut_eff_org_tox(invert) == 0.35
    assert _tox.gut_eff_org_tox(trout) == 0.92
    assert _tox.gut_eff_org_tox(smelt) == 0.62


def test_plant_uptake_scales_k1_above_k2_96():
    plant = SimpleNamespace(value=2.0, params=SimpleNamespace(plant_type="Phytoplankton"))
    state = {"kow": 1e5, "nondissoc": 1.0}
    k1 = 1.0 / (1.8e-6 + 1.0 / 1e5)
    assert _tox.plant_uptake(plant, state, 1e-4, 50.0, 0.0) == pytest.approx(k1 * 1e-4 * 2.0 * 1e-6)
    assert _tox.plant_uptake(plant, state, 1e-4, 192.0, 0.0) == pytest.approx(k1 * 0.5 * 1e-4 * 2.0 * 1e-6)


def test_the_toxicant_derivative_is_supplied_by_the_coupled_pass():
    assert _tox.toxicant_net_rate(None, None, 1.0, None, []) == 0.0


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def test_skensved_carriers_stay_finite_and_plausible():
    """A 10 ug/L TCE pulse (LogKow 2.42) through Skensved's stream: every
    carrier stays finite and far below a BCF of 1e5."""
    import math
    sim = Simulation.load_scenario(SKENSVED)
    tox = [sv for sv in sim.state_vars if isinstance(sv, Toxicant)]
    dissolved = next(t for t in tox if t.is_dissolved)
    dissolved.value = 10.0
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=5))
    by_name = {sv.name: sv for sv in sim.state_vars}
    carried = [t for t in tox if not t.is_dissolved and t.carrier_name in by_name]
    assert any(t.value > 0 for t in carried)
    for t in carried:
        assert math.isfinite(t.value) and t.value >= 0.0
        assert _tox.output_ppb(t, by_name[t.carrier_name]) < 10.0 * 1e5


@pytest.mark.needs_file("tests/references/Lake Ontario PCBs.txt")
def test_ontario_pcb_ppb_reproduce_windows_over_two_weeks():
    """Lake Ontario, dissolved PCBs held constant (KeepDissToxConst): every
    carrier's ppb of PCB 180 (T10) and PCB 203+196 (T16) -- plants,
    zooplankton, zoobenthos fed by the pore water, fish, detritus in water
    and bed -- within 3 % of Windows after two weeks."""
    from aquatox.regression import load_reference
    ref = load_reference(ONTARIO_REF).series
    sim = Simulation.load_scenario(ONTARIO)
    end = datetime(1972, 4, 15)
    sim.run(time_end=end)
    row = dict(sim.output_results())[end]
    checked = 0
    for chem in ("T10", "T16"):
        for carrier in ("Cyclotella nana", "Greens", "Cladoceran", "Amphipod", "Mysid", "Alewife",
                        "Sculpin", "Smelt", "Lake Trout", "L detr sed", "R detr sed",
                        "L detr part", "R detr part", "L detr diss", "R detr diss"):
            name = f"{chem}{carrier}(ppb)"
            windows = ref[name][end]
            assert row[name] == pytest.approx(windows, rel=0.03), name
            checked += 1
    assert checked == 30
    for chem in ("L1 T10", "L1 T16"):
        name = f"{chem}Pore Water"
        assert row[name] == pytest.approx(ref[name][end], rel=0.03), name


def test_skensved_point_source_loads_twenty_grams_a_day():
    """TToxics.CalculateLoad: Skensved's TCE point source, 20 g/d, enters
    as 20 x 1e3 / SegVol ug/L/d -- 0.02 kg/d, Windows' "T1 Tot Load"
    step (CLAUDE.md 5.83)."""
    sim = Simulation.load_scenario(SKENSVED)
    env = sim.env
    env.volume_sv = sim._find_water_volume()
    dissolved = next(t for t in sim.state_vars if isinstance(t, Toxicant) and t.is_dissolved)
    load = _tox.water_loading(dissolved, env, env.setup.first_day)
    assert load * env.seg_volume() * 1e3 * 1e-9 == pytest.approx(0.02)
