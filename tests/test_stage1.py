# tests/test_stage1.py
import math
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aquatox.core import Simulation, ODESolver, Environment
from aquatox.state import (
    StateVariable, Nutrient, Biota, Animal,
    Ammonia, Nitrate, Phosphorus, Oxygen, CarbonDioxide, EnvironmentalDriver,
    Toxicant, WaterVolume,
)
from aquatox.io_utils import ScenarioIO
from aquatox.loadings import (
    SLOT_ORDER,
    water_volume_discharge,
    water_volume_inflow,
    water_volume_known_values,
)
from aquatox.setup_record import parse_setup_record
from aquatox.solver import cash_karp_step, adaptive_step

# The primary regression scenario, as exported by the Windows AQUATOX GUI.
_ROOT = Path(__file__).resolve().parent.parent
SCENARIO = _ROOT / "LakePyhajarviFinland.txt"
JESUP = _ROOT / "Lake Jesup FL.txt"
GEORGE = _ROOT / "Lake George NY.txt"
ONTARIO = _ROOT / "Lake Ontario PCBs.txt"
ONONDAGA = _ROOT / "Onondaga Lake NY Sed Diagenesis.txt"
SKENSVED = _ROOT / "Skensved Denmark TCE.txt"

# ---- Helpers ----
class ConstantRateVar(StateVariable):
    def rate(self, t, dt, env, state_vars):
        return self._c

    def __init__(self, name, value, units, c):
        super().__init__(name=name, value=value, units=units)
        self._c = c

def _mk_env_with_flows(v0=1000.0, inflow=10.0, outflow=5.0, days=2):
    t0 = datetime(1992,1,1)
    inflow_series = {t0 + timedelta(days=i): inflow for i in range(days+1)}
    outflow_series = {t0 + timedelta(days=i): outflow for i in range(days+1)}
    return Environment(
        volume=v0, area=1000.0, depth_mean=5.4, depth_max=25.0,
        inflow_series=inflow_series, outflow_series=outflow_series
    ), t0

# ---- Tests ----
def test_euler_integrator_constant_rate_step():
    env, t0 = _mk_env_with_flows()
    x = ConstantRateVar(name="X", value=0.0, units="arb", c=5.0)  # dX/dt = 5
    sim = Simulation(env=env, state_vars=[x], solver=ODESolver(method="Euler"))
    sim.solver.integrate(sim.state_vars, env, t0, dt_days=1.0)
    assert x.value == pytest.approx(5.0)

def test_environment_water_balance_updates_volume():
    env, t0 = _mk_env_with_flows(v0=1000.0, inflow=10.0, outflow=5.0, days=1)
    x = ConstantRateVar(name="X", value=0.0, units="arb", c=0.0)
    sim = Simulation(env=env, state_vars=[x], solver=ODESolver(method="Euler"))
    sim.run(time_end=t0 + timedelta(days=1), dt_days=1.0)
    # Volume = 1000 + (10-5)*1day = 1005
    assert sim.env.volume == pytest.approx(1005.0)

def test_scenarioio_minimal_load_and_run_stable():
    """A real scenario loads and runs without any interactive input.

    This previously called load_scenario("dummy-path"), which fell through to
    prompting and so could not run non-interactively at all. The scenario file
    supplies the forcing modes and the run control, so nothing is asked.
    """
    sim = Simulation.load_scenario(str(SCENARIO))
    end = sim.env.setup.first_day + timedelta(days=2)
    sim.run(time_end=end, time_start=sim.env.setup.first_day)
    out = sim.output_results()
    assert len(out) >= 2
    # Nitrate is no longer inert: it rises slightly in winter, from its
    # loading and nitrification (CLAUDE.md 5.50).
    # The first row is the bare initial condition (CLAUDE.md 5.19): the
    # file's 0.4 is Total N (TN_IC), so dissolved nitrate starts at 0.4
    # minus the organic N, exactly Windows' day 1 (CLAUDE.md 5.50).
    nitrates = [frame["Nitrate as N"] for _, frame in out]
    assert nitrates[0] == pytest.approx(0.395879098833388, rel=1e-9)
    assert all(v > nitrates[0] for v in nitrates[1:])
    assert all(v == pytest.approx(0.4, abs=1e-2) for v in nitrates)


def test_setup_record_drives_the_run():
    """Period, reporting interval and solver settings come from the file."""
    setup = parse_setup_record(SCENARIO.read_text(encoding="utf-8", errors="ignore"))
    assert setup.first_day == datetime(1992, 1, 1)
    assert setup.last_day == datetime(1993, 12, 30)
    assert setup.store_step_size == pytest.approx(1.0)
    assert setup.relative_error == pytest.approx(0.001)
    assert setup.use_fix_step_size is False
    # The solver configures itself from it: error-controlled, not fixed-step.
    solver = ODESolver.from_setup(setup)
    assert solver.method == "RK45"
    assert solver.relative_error == pytest.approx(0.001)


def test_cash_karp_matches_analytic_solution():
    """The RK45 step reproduces exponential decay to fifth-order accuracy."""
    decay = 0.7
    f = lambda t, y: [-decay * y[0]]
    y_out, err = cash_karp_step(f, 0.0, [1.0], 1.0)
    assert y_out[0] == pytest.approx(math.exp(-decay), abs=1e-5)
    # Halving the step must cut the error by far more than a 1st-order method
    coarse = abs(cash_karp_step(f, 0.0, [1.0], 0.4)[0][0] - math.exp(-decay * 0.4))
    fine = abs(cash_karp_step(f, 0.0, [1.0], 0.2)[0][0] - math.exp(-decay * 0.2))
    assert coarse / fine > 16.0
    assert err[0] != 0.0


def test_adaptive_step_shrinks_on_rapid_change():
    """Rapid change forces a smaller step, as section 2.1 describes."""
    f = lambda t, y: [-50.0 * y[0]]
    result = adaptive_step(f, 0.0, [1.0], 1.0, rel_error=1e-3, min_step=1e-10)
    assert result.step_used < 1.0
    assert result.attempts > 1


def test_state_variables_classified_structurally():
    """Types come from ObjID/wrapper, not from the display name.

    "Total Soluble P" and "Carbon dioxide" contain neither "po4" nor "co2",
    so the old name-matching left them as untyped state variables, and
    variables the GUI wrote as "Undisplayed" were never typed at all.
    """
    _, state_vars = ScenarioIO.load_initial_conditions(str(SCENARIO))
    by_name = {sv.name: sv for sv in state_vars}
    assert isinstance(by_name["Total Soluble P"], Phosphorus)
    assert isinstance(by_name["Carbon dioxide"], CarbonDioxide)
    assert isinstance(by_name["Oxygen"], Oxygen)
    assert isinstance(by_name["Total Ammonia as N"], Ammonia)
    assert isinstance(by_name["Nitrate as N"], Nitrate)
    # Drivers are identified structurally, so the run loop need not match names
    assert isinstance(by_name["Temperature"], EnvironmentalDriver)
    assert by_name["Temperature"].structure.driver == "temperature"
    # The water volume is identified as not belonging to the ODE system
    assert by_name["Water Volume"].structure.is_integrated is False
    # Unnamed animals are still typed as animals
    unnamed = [sv for sv in state_vars if sv.name == "Undisplayed"]
    assert sum(isinstance(sv, Animal) for sv in unnamed) == 2
    # Nothing is dropped: every block in the file becomes a state variable
    assert len(state_vars) == 35


def test_no_prompt_without_interactive(monkeypatch):
    """Loading a scenario must never read stdin unless asked to."""
    def explode(*args, **kwargs):
        raise AssertionError("input() called during a non-interactive load")

    monkeypatch.setattr("builtins.input", explode)
    env, state_vars = ScenarioIO.load_initial_conditions(str(SCENARIO))
    assert state_vars and env.setup is not None

def test_biota_growth_minus_mortality():
    env, t0 = _mk_env_with_flows()
    b = Biota(name="TestBiota", value=1.0, units="mg/L", biomass=1.0, max_growth=0.2, mortality_rate=0.1)
    sim = Simulation(env=env, state_vars=[b], solver=ODESolver(method="Euler"))
    sim.solver.integrate(sim.state_vars, env, t0, dt_days=1.0)
    # Net rate = (0.2 - 0.1)*1.0 = 0.1 -> value should be 1.1
    assert b.value == pytest.approx(1.1, rel=1e-6)


# ---------------------------------------------------------------------------
# Step 1: loadings
# ---------------------------------------------------------------------------
def test_loading_record_carries_the_four_sources():
    """Every state variable's four loading slots are read, not just its series.

    Manual section 1.1, Table 1 lists the boundary conditions as water inflow,
    point sources, nonpoint sources and direct precipitation; the file writes
    exactly those four per variable, each a constant or a time series.
    """
    _, state_vars = ScenarioIO.load_initial_conditions(str(SCENARIO))
    nitrate = {sv.name: sv for sv in state_vars}["Nitrate as N"]
    record = nitrate.loadings
    assert record is not None
    assert [slot.slot for slot in record.slots()] == list(SLOT_ORDER)
    assert record.units == "mg/L"
    # Inflow is a 391-point series; the other three are constants.
    assert record.inflow.declared_count == 391
    assert record.inflow.has_series
    assert record.inflow.use_constant is False
    assert record.point_source.is_constant()
    assert record.point_source.const_load == pytest.approx(0.0)
    assert record.direct_precip.const_load == pytest.approx(0.0)
    assert record.nonpoint_source.const_load == pytest.approx(140000.0)
    assert record.nonpoint_source.use_constant is True


def test_every_declared_series_length_is_the_parsed_length():
    """``n=X`` is what the parser must produce, for every slot of every variable."""
    for scenario in (SCENARIO, GEORGE, SKENSVED):
        _, state_vars = ScenarioIO.load_initial_conditions(str(scenario))
        checked = 0
        for sv in state_vars:
            if sv.loadings is None:
                continue
            for slot in sv.loadings.slots():
                assert len(slot.series) == slot.declared_count, (
                    scenario.name, sv.name, slot.slot
                )
                checked += 1
        assert checked > 0


def test_water_volume_slots_are_volume_inflow_and_discharge():
    """Manual section 3.1, Table 3: KnownVals, InflowLoad, DischargeLoad.

    the optional Finnish study settles the reading on its own: the base slot's constant is
    its initial volume to the digit, and its LoadNotes call the Point Source
    and Direct Precip constants the 1992 mean inflow and discharge.
    """
    _, state_vars = ScenarioIO.load_initial_conditions(str(SCENARIO))
    volume = {sv.name: sv for sv in state_vars}["Water Volume"]
    record = volume.loadings
    assert water_volume_known_values(record).const_load == pytest.approx(8.316e8)
    assert volume.value == pytest.approx(8.316e8)   # the same number, as InitialCond
    assert water_volume_inflow(record).declared_count == 3653
    assert water_volume_discharge(record).declared_count == 153
    assert water_volume_known_values(record).declared_count == 0


def test_finnish_study_direct_precip_is_real_but_partial_so_falls_to_constant():
    """Packet G2 found the symptom: 153 real, non-zero Direct Precip points
    exist (previous test), spanning only 01.05-30.09.1992, yet the real
    Windows reference holds this lake's volume exactly constant the whole
    run (inflow equals discharge on all 730 dates). Packet H7 found the
    cause: the file says ``"Calc_Method": 1`` (KeepConst), and
    TVolume.Derivative reads the Direct Precip slot only for Dynamic and
    Manning -- the slot's data is simply unused (CLAUDE.md 5.59)."""
    env, state_vars = ScenarioIO.load_initial_conditions(str(SCENARIO))
    assert env.volume_method == "constant"
    # Constant derives Discharge = InflowLoad - Evap, so it always equals
    # inflow here (the optional Finnish study's evaporation is 0) -- not the sparse,
    # partial-year Direct Precip series.
    assert env.outflow_series.keys() == env.inflow_series.keys()
    day = datetime(1992, 1, 1)
    assert env.outflow_series[day] == pytest.approx(env.inflow_series[day])


@pytest.mark.parametrize("text,site_type,expected", [
    ('"Calc_Method": 0', 1, "manning"),
    ('"Calc_Method": 0', 3, "constant"),   # Manning only at a stream
    ('"Calc_Method": 1', 3, "constant"),
    ('"Calc_Method": 2', 3, "dynamic"),
    ('"Calc_Method": 3', 3, "known_values"),
    ('', 3, "constant"),                   # absent: TVolume.Init's KeepConst
])
def test_volume_method_reads_calc_method(text, site_type, expected):
    """Packet H7: the method is the file's own ``Calc_Method``
    (VolumeMethType, aquaobj.pas), no longer inferred from which loading
    slots carry data (CLAUDE.md 5.59)."""
    assert ScenarioIO._volume_method(text, site_type) == expected


def test_mult_ldg_scales_the_loading():
    """Lake Jesup multiplies its inflow by 1.8; the loading must carry that.

    The previous parser read the series and dropped the multiplier, so the
    scenario ran on 5/9 of the inflow the file specifies.
    """
    env, state_vars = ScenarioIO.load_initial_conditions(str(JESUP))
    volume = {sv.name: sv for sv in state_vars}["Water Volume"]
    inflow = water_volume_inflow(volume.loadings)
    assert inflow.multiplier == pytest.approx(1.8)
    day = datetime(1996, 3, 13)
    assert env.inflow_series[day] == pytest.approx(inflow.series[day] * 1.8)
    # Jesup's base slot carries a real KnownVals series (~5.6e7 m3, the
    # lake's own volume, not a flow), so this is Table 3's "Known values"
    # method: discharge is derived at run time from InflowLoad and the
    # target volume, not read from the Direct Precip slot. See CLAUDE.md
    # 5.11 and aquatox.io_utils.ScenarioIO._parse_water_volume.
    assert env.volume_method == "known_values"
    assert env.outflow_series == {}
    assert env.known_volume_series[day] == pytest.approx(
        water_volume_known_values(volume.loadings).series[day]
    )


def test_total_nutrient_flags_follow_section_5_4():
    """TN_/TP_ flags and FracAvail sit after the block and are read from there."""
    _, state_vars = ScenarioIO.load_initial_conditions(str(SCENARIO))
    by_name = {sv.name: sv for sv in state_vars}

    nitrogen = by_name["Nitrate as N"].nutrient_flags
    assert nitrogen is not None
    assert (nitrogen.initial_condition, nitrogen.inflow) == (True, True)
    assert (nitrogen.point_source, nitrogen.nonpoint_source) == (False, True)

    phosphorus = by_name["Total Soluble P"]
    flags = phosphorus.nutrient_flags
    assert flags is not None
    assert (flags.initial_condition, flags.inflow) == (True, True)
    assert (flags.point_source, flags.nonpoint_source) == (False, True)
    # FracAvail of equation 186, one per slot in the file's slot order.
    assert flags.frac_avail == pytest.approx(0.8)
    assert flags.alt_frac_avail == pytest.approx((1.0, 0.8, 0.8))
    assert phosphorus.frac_avail == pytest.approx(0.8)
    assert phosphorus.use_total_p is True
    # A variable with no such flags gets None, not a fabricated default.
    assert by_name["Water Volume"].nutrient_flags is None


# ---------------------------------------------------------------------------
# Step 2: constant inflow
# ---------------------------------------------------------------------------
def test_constant_inflow_is_read_for_lake_george():
    """n=0 on every series means the flows are constants, not missing data.

    This scenario used to stop with MissingScenarioData("inflow start date").
    """
    env, state_vars = ScenarioIO.load_initial_conditions(str(GEORGE))
    volume = {sv.name: sv for sv in state_vars}["Water Volume"]
    inflow = water_volume_inflow(volume.loadings)
    assert inflow.declared_count == 0
    assert inflow.use_constant is True
    assert inflow.const_load == pytest.approx(1.64e5)
    # A constant becomes a one-entry series, which Environment reads for any date.
    assert len(env.inflow_series) == 1
    assert env.get_inflow(datetime(1999, 7, 4)) == pytest.approx(1.64e5)
    # The discharge slot is the empty-slot zero, so Table 3's constant-volume
    # method applies: discharge = InflowLoad - Evap (manual eq. 4), so the
    # volume never changes.
    assert water_volume_discharge(volume.loadings).const_load == pytest.approx(0.0)
    assert env.volume_method == "constant"
    assert env.evap_m3_per_day > 0.0
    assert env.get_outflow(datetime(1999, 7, 4)) == pytest.approx(
        1.64e5 - env.evap_m3_per_day
    )


def test_lake_george_runs_end_to_end():
    sim = Simulation.load_scenario(str(GEORGE))
    sim.run()
    assert len(sim.state_vars) == 32
    # FirstDay..LastDay inclusive, one row per day (CLAUDE.md 5.19): 1096
    # days apart is 1097 rows, not 1096.
    assert len(sim.output_results()) == 1097
    # Constant-volume method: discharge = InflowLoad - Evap, so the two
    # Evap terms in eq. (3) cancel and volume holds at its initial condition
    # regardless of Evap's actual size.
    assert sim.env.volume == pytest.approx(3.47e8)


def test_constant_inflow_is_read_for_lake_ontario():
    env, state_vars = ScenarioIO.load_initial_conditions(str(ONTARIO))
    volume = {sv.name: sv for sv in state_vars}["Water Volume"]
    assert water_volume_inflow(volume.loadings).const_load == pytest.approx(6.05e8)
    assert env.get_inflow(datetime(1978, 5, 1)) == pytest.approx(6.05e8)
    # No discharge is given either, so this is also Table 3's constant-volume
    # method: discharge = InflowLoad - Evap.
    assert env.volume_method == "constant"
    assert env.get_outflow(datetime(1978, 5, 1)) == pytest.approx(
        6.05e8 - env.evap_m3_per_day
    )
    assert len(state_vars) == 451

    # A window rather than the whole run: 451 state variables over 730
    # reporting steps is slow for a unit test. StoreStepSize is 2 days here.
    setup = env.setup
    assert setup.store_step_size == pytest.approx(2.0)
    sim = Simulation.load_scenario(str(ONTARIO))
    sim.run(time_start=setup.first_day, time_end=setup.first_day + timedelta(days=30))
    # 30 days at a 2-day store step, FirstDay..LastDay inclusive: 16 rows,
    # not 15 (CLAUDE.md 5.19).
    assert len(sim.output_results()) == 16
    assert sim.env.volume == pytest.approx(1.657e13)


def test_finnish_study_water_balance_reference_figure():
    """Canary for the optional Finnish study's water balance over its first 30 days.

    History of this figure, each step a real, separately-verified
    correction, not drift (CLAUDE.md rule 5):

    1. **827445107.9661978** -- a single Euler step per reporting day, using
       only the day's starting inflow/discharge.
    2. **827212094.5892962** -- folding the Dynamic-method volume into the
       adaptive solver: the trapezoidal average of the day's start and end
       values, which Cash-Karp RK4(5) integrates exactly because the
       linearly-interpolated flows make dVolume/dt exactly linear in time
       within a day. See the WaterVolume docstring in aquatox/state.py.
       (Then widened from an abs=1e-6 to an abs=1e-3 tolerance once packets
       D1-D5 gave the adaptive solver real, nonzero biota rates alongside
       Volume, moving this specific figure by a further ~2e-15 relative,
       827212094.5892981 -- CLAUDE.md 5.24.)
    3. **831600000.0, exactly the initial condition** (packet G2) -- both
       of the above were still integrating the *wrong method*. the optional Finnish study's
       Direct Precip slot genuinely carries real, non-zero data (which is
       why it read as Dynamic), but only for 01.05-30.09.1992 -- one
       open-water season, 21% of the scenario's own 1992-1993 span. The
       real Windows reference instead holds the optional Finnish study at its exact initial
       volume for the whole run, inflow equalling discharge on every one
       of 730 dates: Table 3's Constant method, derived rather than read.
       Packet H7 found the file itself says so (``"Calc_Method": 1``,
       CLAUDE.md 5.59); the Direct Precip slot is unused under it. This 30-day
       window sits entirely in January, before the partial series even
       starts, so under Constant (with this scenario's zero evaporation)
       nothing moves the volume at all: the figure is exact, not just
       tightly toleranced, though the tolerance is left in place in case a
       future change reintroduces a small numerical drift worth catching.
    """
    sim = Simulation.load_scenario(str(SCENARIO))
    sim.run(time_start=datetime(1992, 1, 1), time_end=datetime(1992, 1, 31))
    # 01.01..31.01 inclusive, one row per day (CLAUDE.md 5.19): 31 rows over
    # 30 integration steps, not 30 rows.
    assert len(sim.output_results()) == 31
    assert sim.env.volume == pytest.approx(831600000.0, abs=1e-3)


# ---------------------------------------------------------------------------
# Phase B, packet B1: volume calculation methods (manual 3.1, Table 3)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scenario,expected_method", [
    (SCENARIO, "constant"),     # Calc_Method 1, Direct Precip data unused
    (GEORGE, "constant"),       # Calc_Method 1
    (JESUP, "known_values"),    # Calc_Method 3
    (ONTARIO, "constant"),      # Calc_Method 1
    (ONONDAGA, "constant"),     # Calc_Method 1
    (SKENSVED, "manning"),      # Calc_Method 0 at a stream (SiteType 1)
])
def test_volume_method_is_classified_per_table_3(scenario, expected_method):
    """Every bundled scenario does write the method, as ``Calc_Method``
    (packet H7 corrects CLAUDE.md 5.11, which believed none did)."""
    env, _ = ScenarioIO.load_initial_conditions(str(scenario))
    assert env.volume_method == expected_method


def test_skensved_initial_volume_is_read_from_the_state_variable():
    """The SiteRecord's StaticVolume is 0 for this scenario; the Water
    Volume state variable's own InitialCond (38.5 m3) is correct.

    Previously the water balance started at 0 and went negative -- see
    CLAUDE.md 5.11.
    """
    env, _ = ScenarioIO.load_initial_conditions(str(SKENSVED))
    assert env.volume == pytest.approx(38.5)


def test_lake_jesup_no_longer_ends_with_negative_volume():
    """CLAUDE.md 5.5 recorded Lake Jesup ending at -167e6 m3; with the Known
    values method it holds a physically sensible volume over the full run."""
    sim = Simulation.load_scenario(str(JESUP))
    sim.run()
    assert sim.env.volume > 0.0


@pytest.mark.needs_file("tests/references/Skensved Denmark TCE.txt")
def test_skensved_manning_volume_follows_windows():
    """Packet H7 (CLAUDE.md 5.59): Skensved's ``Calc_Method`` is 0, Manning's
    stream method, and the channel geometry it needs is in the file
    (SiteLength, Channel_Slope, StreamType). This replaces a test that
    pinned the old Dynamic-method result, which went negative by day 10.

    05.01-10.01 against the real Windows reference: within 2% (measured
    0.6-1.7%). The first days differ more (02.01: 93.7 vs 70.6 m3) because
    the volume relaxes toward the Manning volume within about a day and
    the port's forcings lead Windows' by one reporting day (CLAUDE.md
    5.59); over all of 2008 the median ratio is 0.996."""
    from aquatox.regression import load_reference

    reference = load_reference(str(_ROOT / "tests" / "references" / SKENSVED.name)).series["Water Vol"]
    sim = Simulation.load_scenario(str(SKENSVED))
    assert sim.env.volume_method == "manning"
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=10))
    results = {date: row["volume_m3"] for date, row in sim.output_results()}
    for day in range(4, 10):
        date = t0 + timedelta(days=day)
        assert results[date] == pytest.approx(reference[date], rel=0.02)


def test_lake_jesup_known_values_tracks_the_target_series():
    """Table 3's "Known values" method makes the state relax toward
    KnownVals rather than snapping to it -- see CLAUDE.md 5.11 and 5.19.
    Real Windows Jesup output relaxes gradually (52,072,670 -> 54,766,287 ->
    58,379,896 on its first three reporting dates), not instantly, so this
    only checks the run stays within the target series' own range. The
    closed-form relaxation fraction is pinned separately, against a constant
    target, in test_water_volume_known_values_relaxation_matches_exp_minus_one
    below -- Jesup's own target moves within a step, which confounds a clean
    numeric pin against it (CLAUDE.md 5.19)."""
    sim = Simulation.load_scenario(str(JESUP))
    sim.run()
    known_values = sim.env.known_volume_series.values()
    assert min(known_values) <= sim.env.volume <= max(known_values)


def test_lake_jesup_known_values_relaxes_rather_than_snaps():
    """The old discrete formula made volume equal KnownVals exactly after
    one reporting step; the continuous relaxation ODE does not, on Jesup's
    own (rising) target series."""
    sim = Simulation.load_scenario(str(JESUP))
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=1))
    known0 = Environment._get_series_value(sim.env.known_volume_series, t0)
    assert sim.env.volume != pytest.approx(known0)


def test_water_volume_known_values_relaxation_matches_exp_minus_one():
    """Against a *constant* target (isolating the ODE from Jesup's own
    moving target, which confounds a clean analytic check -- see CLAUDE.md
    5.19), one reporting step of the continuous relaxation
    dV/dt = -(V - K) / tau with tau = dt has the closed-form solution
    V(dt) = K + (V0 - K) * exp(-1). The adaptive solver should reproduce it
    to its own tolerance."""
    t0 = datetime(1992, 1, 1)
    dt = 1.0
    v0 = 1_000_000.0
    k = 1_500_000.0
    env = Environment(
        volume=v0, area=1000.0, depth_mean=5.4, depth_max=25.0,
        inflow_series={}, outflow_series={},
        volume_method="known_values",
        known_volume_series={t0: k, t0 + timedelta(days=dt): k},
    )
    volume_sv = WaterVolume(name="Water Vol", value=v0, units="m3")
    sim = Simulation(env=env, state_vars=[volume_sv], solver=ODESolver())
    sim.solver.integrate(sim.state_vars, env, t0, dt_days=dt)
    expected = k + (v0 - k) * math.exp(-1.0)
    assert volume_sv.value == pytest.approx(expected, rel=1e-4)


def test_dynamic_volume_is_folded_into_the_adaptive_solver():
    """The Water Volume state variable is a real, rated state variable for
    the "dynamic" method, not a value the run loop only pokes into Environment.

    Its rate is Inflow(t) - Discharge(t) - Evap, exactly linear in time
    within a reporting day because both flows are linearly interpolated
    between daily points, so Cash-Karp RK4(5) integrates it exactly in one
    step: the trapezoidal average of the day's start and end rates, not the
    single starting value a plain Euler step per day would have used.
    """
    sim = Simulation.load_scenario(str(SCENARIO))
    volume_sv = next(sv for sv in sim.state_vars if isinstance(sv, WaterVolume))
    t0 = sim.env.setup.first_day
    sim.run(time_start=t0, time_end=t0 + timedelta(days=1))

    rate_start = (
        sim.env.get_inflow(t0) - sim.env.get_outflow(t0) - sim.env.evap_m3_per_day
    )
    t1 = t0 + timedelta(days=1)
    rate_end = (
        sim.env.get_inflow(t1) - sim.env.get_outflow(t1) - sim.env.evap_m3_per_day
    )
    expected = 8.316e8 + 0.5 * (rate_start + rate_end) * 1.0
    assert sim.env.volume == pytest.approx(expected, rel=1e-9)
    # Environment.volume and the state variable's own value stay in sync.
    assert volume_sv.value == sim.env.volume


def test_constant_volume_rate_is_identically_zero():
    """Table 3's Constant method derives Discharge := Inflow - Evap, so its
    rate is 0.0 by construction -- folding it into the solver (CLAUDE.md
    5.11, 5.19) changes nothing, unlike Known values (below)."""
    env, state_vars = ScenarioIO.load_initial_conditions(str(GEORGE))
    volume_sv = next(sv for sv in state_vars if isinstance(sv, WaterVolume))
    assert volume_sv.rate(datetime(1999, 7, 4), 1.0, env, state_vars) == 0.0


def test_known_values_rate_is_the_relaxation_formula():
    """-(V - K(t)) / dt, folded into the adaptive solver as a genuine rate
    law -- see the WaterVolume docstring and CLAUDE.md 5.11, 5.19."""
    env, state_vars = ScenarioIO.load_initial_conditions(str(JESUP))
    volume_sv = next(sv for sv in state_vars if isinstance(sv, WaterVolume))
    t0 = env.setup.first_day
    known0 = Environment._get_series_value(env.known_volume_series, t0)
    expected = -(env.volume - known0) / 1.0
    assert volume_sv.rate(t0, 1.0, env, state_vars) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Step 3: chemicals and chemical states
# ---------------------------------------------------------------------------
def test_chemicals_are_parsed_with_their_properties():
    chemicals = ScenarioIO.parse_chemicals(
        SKENSVED.read_text(encoding="utf-8", errors="ignore")
    )
    assert len(chemicals) == 1
    tce = chemicals[0]
    assert (tce.index, tce.name, tce.cas_number) == (1, "TCE", "79-01-6")
    assert tce.mol_weight == pytest.approx(131.39)
    assert tce.log_kow == pytest.approx(2.42)
    assert tce.active is True

    pcbs = ScenarioIO.parse_chemicals(
        ONTARIO.read_text(encoding="utf-8", errors="ignore")
    )
    assert len(pcbs) == 16
    assert [c.name for c in pcbs[:3]] == ["PCB 18", "PCB 28+31", "PCB 66"]
    assert all(c.active for c in pcbs)
    assert pcbs[13].name == "PCB 153"


def test_chemical_states_one_toxicant_skensved():
    tox = ScenarioIO.parse_chemical_states(
        SKENSVED.read_text(encoding="utf-8", errors="ignore")
    )
    assert len(tox) == 27
    assert all(isinstance(t, Toxicant) for t in tox)

    dissolved = [t for t in tox if t.is_dissolved]
    assert len(dissolved) == 1
    assert dissolved[0].chemical_slot == 0            # SVType 0 marks dissolved
    assert dissolved[0].chemical_index == 1
    assert dissolved[0].chemical_name == "TCE"
    assert dissolved[0].units == "ug/L"
    assert dissolved[0].ppb == 0.0                    # ug/L is not converted

    carriers = [t for t in tox if not t.is_dissolved]
    assert {t.chemical_slot for t in carriers} == {2}  # one chemical -> slot 2
    assert all(t.chemical_name == "TCE" for t in carriers)
    # Only the dissolved variable is named in the file; the carriers are
    # identified from the state variable sharing their nState, and named as
    # Windows reports them (CLAUDE.md 5.62).
    assert all(t.name.startswith("T1") for t in carriers)
    assert "T1Brown Trout, Lg" in {t.name for t in carriers}
    assert len({t.name for t in tox}) == len(tox)
    resolved = {t.carrier_name for t in carriers if t.carrier_name}
    assert "Diatoms1: [Peri Low-Nut Diatom]" in resolved
    assert "SmGameFish1: [Brown Trout, Lg]" in resolved
    assert len(resolved) == 26
    # nState 54, 55 and 56 are the water detritus compartments DissLab,
    # SuspRefr and SuspLab (CLAUDE.md 5.48), resolved since they are named.
    assert "L detr part" in resolved
    assert all(t.carrier_name is not None for t in carriers)
    # ppb is filled from the file's own ug/kg unit.
    in_ppb = [t for t in carriers if t.units.startswith("ug/kg")]
    assert len(in_ppb) == 26
    assert all(t.ppb == t.value for t in in_ppb)


def test_chemical_states_sixteen_toxicants_lake_ontario():
    tox = ScenarioIO.parse_chemical_states(
        ONTARIO.read_text(encoding="utf-8", errors="ignore")
    )
    assert len(tox) == 416
    dissolved = [t for t in tox if t.is_dissolved]
    carriers = [t for t in tox if not t.is_dissolved]
    assert len(dissolved) == 16
    assert len(carriers) == 400

    # 16 chemicals occupy SVType 2..17, 25 carrier compartments each.
    assert sorted({t.chemical_slot for t in carriers}) == list(range(2, 18))
    assert set(Counter(t.chemical_slot for t in carriers).values()) == {25}
    assert [t.chemical_name for t in dissolved][:2] == ["PCB 18", "PCB 28+31"]

    # The GUI names the first chemical's carriers only; the rest are
    # resolved from the carrier's nState, so a later slot still knows what
    # it is sitting in. All take Windows' output names (CLAUDE.md 5.62).
    assert len({t.name for t in tox}) == len(tox)
    assert "T15Lake Trout" in {t.name for t in carriers}
    slot_15 = [t for t in carriers if t.chemical_slot == 15]
    assert {t.chemical_name for t in slot_15} == {"PCB 153"}
    assert any(t.carrier_name == "Diatoms1: [Cyclotella nana]" for t in slot_15)
    assert any(t.carrier_name == "LgGameFish1: [Lake Trout]" for t in slot_15)
    # Every carrier resolves: 54-56 since the water detritus got names
    # (CLAUDE.md 5.48), the layer-1 pore water and its DOM (25-27) since the
    # sediment layer states did (5.62).
    assert all(t.carrier_name is not None for t in carriers)
    assert {t.carrier_name for t in carriers if t.carrier_index == 25} == {"L1 Pore Water"}


def test_toxicant_rate_is_still_zero():
    """Chapter 8 kinetics are not implemented; parsing must not pretend they are."""
    env, state_vars = ScenarioIO.load_initial_conditions(str(SKENSVED))
    toxicants = [sv for sv in state_vars if isinstance(sv, Toxicant)]
    assert toxicants
    assert all(
        t.rate(datetime(2008, 1, 1), 1.0, env, state_vars) == 0.0 for t in toxicants
    )
