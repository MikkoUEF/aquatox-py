# tests/test_photosynthesis.py
"""Algal growth limitation, manual 4.1 (packet D1)."""
import math
from pathlib import Path

import pytest

from aquatox.io_utils import ScenarioIO
from aquatox import photosynthesis as ps

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = [
    "LakePyhajarviFinland.txt",
    "Lake George NY.txt",
    "Lake Jesup FL.txt",
    "Lake Ontario PCBs.txt",
    "Onondaga Lake NY Sed Diagenesis.txt",
    "Skensved Denmark TCE.txt",
]


# ---------------------------------------------------------------------------
# PlantParams parsing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stem", SCENARIOS)
def test_every_scenario_yields_real_plant_params(stem):
    """Every bundled scenario's PlantRecord carries real, non-placeholder
    Q10/TOpt/TMax/TRef/PMax -- unlike ReminRecord's Q10_NotUsed/TRef_NotUsed
    that blocked eq. 58-63 for nitrification (CLAUDE.md 5.17, 5.20)."""
    text = (ROOT / stem).read_text(encoding="utf-8", errors="ignore")
    plants = ScenarioIO.parse_plant_params(text)
    assert plants
    for p in plants:
        assert p.name
        assert p.plant_type in ("Phytoplankton", "Periphyton", "Macrophytes")
        assert p.q10 is not None and p.q10 > 0
        assert p.t_opt is not None
        assert p.t_max is not None and p.t_max > p.t_opt
        assert p.p_max is not None and p.p_max > 0


def test_plant_names_match_the_scenarios_own_state_variable_names():
    """PlantName is the join key back to the classified Plant state variable
    -- no separate ObjID lookup needed -- but the state variable's own name
    wraps it as ``"<Guild>: [<PlantName>]"`` (e.g. "Diatoms1: [Cyclotella
    nana]"), not a bare match (CLAUDE.md 5.20)."""
    from aquatox.state import Plant

    text = (ROOT / "LakePyhajarviFinland.txt").read_text(encoding="utf-8", errors="ignore")
    plants = ScenarioIO.parse_plant_params(text)
    _, state_vars = ScenarioIO.load_initial_conditions(str(ROOT / "LakePyhajarviFinland.txt"))
    plant_sv_names = [sv.name for sv in state_vars if isinstance(sv, Plant)]
    assert len(plant_sv_names) == len(plants)
    for p in plants:
        assert any(f"[{p.name}]" in name for name in plant_sv_names)


def test_skensved_has_all_three_plant_types():
    """The only bundled scenario exercising periphyton's VLimit and
    macrophytes' habitat term (Table 5)."""
    text = (ROOT / "Skensved Denmark TCE.txt").read_text(encoding="utf-8", errors="ignore")
    plants = ScenarioIO.parse_plant_params(text)
    types = {p.plant_type for p in plants}
    assert types == {"Phytoplankton", "Periphyton", "Macrophytes"}


# ---------------------------------------------------------------------------
# Light extinction, eq. (41)-(43), (48)
# ---------------------------------------------------------------------------

def test_total_light_extinction_sums_additive_terms():
    extinct = ps.total_light_extinction(
        water_extinction=0.02, dom=10.0, ecoeff_dom=0.03,
        part_detr=5.0, ecoeff_pom=0.12, inorg_sed=2.0, ecoeff_sed=0.17,
        phyto_extinction=0.14 * 1.5,
    )
    assert extinct == pytest.approx(0.02 + 0.3 + 0.6 + 0.34 + 0.21)


def test_extinction_is_clamped_to_the_documented_range():
    assert ps.total_light_extinction(0, 0, 0, 0, 0, 0, 0) == pytest.approx(ps.EXTINCT_MIN)
    assert ps.total_light_extinction(100, 0, 0, 0, 0, 0, 0) == pytest.approx(ps.EXTINCT_MAX)


def test_phyto_self_shading_is_additive_over_algae():
    assert ps.phyto_self_shading([(0.14, 2.0), (0.099, 1.0)]) == pytest.approx(0.14 * 2.0 + 0.099 * 1.0)


def test_periphyton_extinction_is_multiplicative_not_additive():
    """PeriPhytExt (eq. 43) is exp(-sum(...)), unlike PhytoExtinction (eq.
    42)'s plain sum -- periphyton's extinction pertains to a growing surface,
    not a depth-integrated water column (manual 4.1)."""
    additive_equivalent = math.exp(-(0.14 * 2.0))
    assert ps.periphyton_extinction([(0.14, 2.0)]) == pytest.approx(additive_equivalent)
    # more biomass -> more extinction -> the multiplier shrinks toward 0
    assert ps.periphyton_extinction([(0.14, 20.0)]) < ps.periphyton_extinction([(0.14, 2.0)])


def test_secchi_depth_matches_the_defining_relationship():
    """Secchi = 1.2/Extinct (eq. 48); Straskraba and Gnauck, 1985."""
    assert ps.secchi_depth(0.02) == pytest.approx(60.0)
    assert ps.secchi_depth(1.2) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Light limitation, eq. (39)-(47) -- including the nested-exponential trap
# ---------------------------------------------------------------------------

def test_light_at_top_and_at_depth_are_nested_not_summed_exponentials():
    """LtAtDepth/LtAtTop (eq. 44, 46) put the Beer-Lambert depth attenuation
    *inside* the outer Steele light-response exponential -- reading it as
    exp(a)*exp(b) (summed in one exponent) is a different, wrong function
    that cannot reproduce photoinhibition (see the next test). This pins the
    correct nested form directly against hand-expanded algebra."""
    light, light_sat, extinct_epi, depth_top = 300.0, 250.0, 0.3, 1.0
    expected = math.exp(-(light / light_sat) * math.exp(-extinct_epi * depth_top))
    assert ps.light_at_top_hypolimnion(light, light_sat, extinct_epi, depth_top) == pytest.approx(expected)
    wrong_summed_form = math.exp(-light / light_sat) * math.exp(-extinct_epi * depth_top)
    assert ps.light_at_top_hypolimnion(light, light_sat, extinct_epi, depth_top) != pytest.approx(wrong_summed_form)


def test_light_limitation_shows_photoinhibition_at_high_light():
    """Manual 4.1, Figure 52: the light-limitation function represents both
    suboptimal-light limitation *and* photoinhibition at high intensity, so
    it must rise then fall, not approach 1.0 monotonically. Verified with
    representative (not the figure's own undocumented) light-saturation and
    extinction values -- the qualitative shape is the point, not exact
    figures the manual does not give numerically."""
    depth_bottom = 0.5
    light_sat = 300.0
    extinct = 1.0
    values = [
        (light, ps.light_limitation_hourly(light, light_sat, extinct, 0.0, depth_bottom))
        for light in range(100, 900, 20)
    ]
    peak_light, peak_value = max(values, key=lambda pair: pair[1])
    tail_value = values[-1][1]
    assert 200 <= peak_light <= 600
    assert tail_value < peak_value


def test_light_limitation_daily_applies_the_085_correction_not_hourly():
    """The 0.85 factor and Photoperiod are eq. (39)'s own daily-timestep
    correction (Kremer and Nixon, 1978); eq. (40)'s hourly form has neither."""
    args = dict(light_timestep=300.0, light_sat=300.0, extinct=0.5, depth_top=0.0, depth_bottom=1.0)
    daily_full_daylight = ps.light_limitation_daily(photoperiod=1.0, **args)
    hourly = ps.light_limitation_hourly(**args)
    assert daily_full_daylight == pytest.approx(0.85 * hourly)


def test_light_limitation_is_zero_with_zero_photoperiod():
    value = ps.light_limitation_daily(
        light_timestep=300.0, photoperiod=0.0, light_sat=300.0,
        extinct=0.5, depth_top=0.0, depth_bottom=1.0,
    )
    assert value == pytest.approx(0.0)


def test_par_from_solar_is_half_of_incident_solar():
    """Eq. (47): ~half of incident solar radiation is photosynthetically
    active (Edmondson, 1956)."""
    assert ps.par_from_solar(400.0) == pytest.approx(200.0)


# ---------------------------------------------------------------------------
# Adaptive light, eq. (49)-(51)
# ---------------------------------------------------------------------------

def test_z_opt_and_light_hist_round_trip():
    """ZOpt (eq. 51) is defined so that PAR attenuated down to that depth
    equals LightSat exactly, when MaxDailyLight is itself used as PAR."""
    light_sat, max_daily_light, extinct = 250.0, 500.0, 0.4
    depth = ps.z_opt(light_sat, max_daily_light, extinct)
    assert ps.light_hist(max_daily_light, extinct, depth) == pytest.approx(light_sat)


def test_light_sat_calc_is_the_weighted_three_day_average_clamped():
    value = ps.light_sat_calc(100.0, 200.0, 300.0)
    assert value == pytest.approx(0.7 * 100 + 0.2 * 200 + 0.1 * 300)
    assert ps.light_sat_calc(1000.0, 1000.0, 1000.0, max_light_sat=400.0) == pytest.approx(400.0)
    assert ps.light_sat_calc(10.0, 10.0, 10.0, min_light_sat=50.0) == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# Nutrient limitation, eq. (52)-(56), (55b)-(55g)
# ---------------------------------------------------------------------------

def test_nutrient_limit_is_half_at_the_half_saturation_point():
    """Manual Figure 57 marks PLimit = 0.5 exactly at Phosphate = KP."""
    assert ps.nutrient_limit(0.005, 0.005) == pytest.approx(0.5)
    assert ps.nutrient_limit(0.0, 0.005) == pytest.approx(0.0)
    assert ps.nutrient_limit(1000.0, 0.005) == pytest.approx(1.0, abs=1e-3)


def test_carbon_from_co2_uses_the_manuals_conversion_factor():
    assert ps.carbon_from_co2(10.0) == pytest.approx(2.7)


def test_overall_nutrient_limit_is_the_minimum_not_the_product():
    assert ps.overall_nutrient_limit(0.9, 0.3, 0.99) == pytest.approx(0.3)


def test_nitrogen_fixation_triggers_below_half_kn():
    assert ps.nitrogen_fixation_applies(nitrogen=0.001, kn=0.011) is True
    assert ps.nitrogen_fixation_applies(nitrogen=0.02, kn=0.011) is False


def test_nutrient_limit_internal_is_one_minus_min_ratio_fraction():
    assert ps.nutrient_limit_internal(min_ratio=0.02, ratio=0.08) == pytest.approx(0.75)
    # at the minimum ratio, growth ceases entirely
    assert ps.nutrient_limit_internal(min_ratio=0.02, ratio=0.02) == pytest.approx(0.0)


def test_phyto_up_n_switches_to_maximum_rate_when_fixing():
    fixing = ps.phyto_up_n(1.0, 2.0, 0.0, 0.0, 0.01, 0.01, 0.03, 0.02, fixing=True)
    assert fixing == pytest.approx(1.0 * 2.0 * 1e3)
    not_fixing = ps.phyto_up_n(1.0, 2.0, 0.01, 0.02, 0.01, 0.01, 0.03, 0.02, fixing=False)
    assert 0.0 < not_fixing < fixing


# ---------------------------------------------------------------------------
# Current limitation, eq. (57)
# ---------------------------------------------------------------------------

def test_current_limitation_matches_figure_58s_endpoints():
    """Figure 58: RedStillWater at zero velocity (cm/s -- see the function
    docstring for why not m/s), rising asymptotically toward (but never
    exceeding) 1.0 -- never an enhancement above PMax."""
    still_water_value = ps.current_limitation(0.0, red_still_water=0.2)
    assert still_water_value == pytest.approx(0.2)
    fast_flow = ps.current_limitation(80.0, red_still_water=0.2)
    assert 0.9 < fast_flow <= 1.0
    never_exceeds_one = ps.current_limitation(1000.0, red_still_water=1.0)
    assert never_exceeds_one == pytest.approx(1.0)


def test_current_limitation_is_monotonic_in_velocity():
    values = [ps.current_limitation(float(v), red_still_water=0.2) for v in range(0, 200, 10)]
    assert values == sorted(values)


# ---------------------------------------------------------------------------
# Suboptimal-temperature adjustment ("TCorr"), eq. (58)-(63)
# ---------------------------------------------------------------------------

def test_tcorr_peaks_near_one_and_vanishes_beyond_tmax():
    """Real the optional Finnish study diatom parameters (Cyclotella nana): Q10=1.8,
    TOpt=20, TMax=35, TRef=2.0 (CLAUDE.md 5.20) -- not invented values."""
    q10, t_opt, t_max, t_ref = 1.8, 20.0, 35.0, 2.0
    values = [
        (t, ps.temp_correction(t, t_opt, t_max, q10, t_ref))
        for t in range(0, 40)
    ]
    peak_t, peak_value = max(values, key=lambda pair: pair[1])
    assert peak_value == pytest.approx(1.0, abs=0.05)
    # acclimation shifts the effective optimum above TOpt itself when the
    # ambient temperature sits well above TRef -- see eq. (59).
    assert peak_t >= t_opt
    assert ps.temp_correction(t_max + 10.0, t_opt, t_max, q10, t_ref) == 0.0


def test_tcorr_is_zero_above_tmax_plus_acclimation_not_negative():
    value = ps.temp_correction(temperature=100.0, t_opt=20.0, t_max=35.0, q10=1.8, t_ref=2.0)
    assert value == 0.0


def test_acclimation_sign_follows_temperature_relative_to_tref():
    assert ps.acclimation(20.0, t_ref=2.0) > 0
    assert ps.acclimation(-5.0, t_ref=2.0) < 0
    assert ps.acclimation(2.0, t_ref=2.0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Composite PProdLimit, eq. (37)-(38)
# ---------------------------------------------------------------------------

def test_production_limitation_phytoplankton_has_no_current_or_substrate_term():
    """Eq. (37): phytoplankton PProdLimit is just LtLimit*NutrLimit*TCorr --
    VLimit and the substrate term are periphyton-only (eq. 38)."""
    value = ps.production_limitation(lt_limit=0.8, nutr_limit=0.5, t_corr=0.9)
    assert value == pytest.approx(0.8 * 0.5 * 0.9)


def test_production_limitation_periphyton_includes_current_and_substrate():
    """Eq. (38): periphyton multiplies in VLimit and the littoral/macrophyte
    substrate term."""
    value = ps.production_limitation(
        lt_limit=0.8, nutr_limit=0.5, t_corr=0.9, v_limit=0.6,
        frac_littoral=0.3, surf_area_conv=0.12, biomass_macro=50.0,
    )
    expected = 0.8 * 0.5 * 0.6 * 0.9 * (0.3 + 0.12 * 50.0)
    assert value == pytest.approx(expected)
