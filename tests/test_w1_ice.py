# tests/test_w1_ice.py
"""Packet W1 (CLAUDE.md 5.117): one ice signal for every ice gate, the
dates and daily-series sources, the Corrected-mode under-ice options, the
coverage warning and the appended output columns."""
import csv
import subprocess
import sys
import warnings
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from aquatox import algae, ice, oxygen, toxicant
from aquatox import detrital_formation as df
from aquatox.core import Simulation

ROOT = Path(__file__).resolve().parent.parent
FINNISH_STUDY = str(ROOT / "LakePyhajarviFinland.txt")


def _env(**kw):
    base = dict(depth_max=25.0, depth_mean=5.4, use_bathymetry=True, is_stratified=False, max_zmix=12.56,
                pct_riffle=0.0, pct_pool=0.0, split=False, segment="epi", use_covar=False,
                entered_k_reaer=1.5, ice=None, ice_today=None, ice_light_today=None)
    base.update(kw)
    env = SimpleNamespace(**base)
    env.get_depth = lambda: env.depth_mean
    return env


def _phyto():
    return SimpleNamespace(params=SimpleNamespace(plant_type="Phytoplankton", surface_floating=False))


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


# -- the temperature rule is Windows' -------------------------------------

def test_temperature_rule_is_windows_strict_and_inclusive():
    env = _env()
    assert ice.is_ice(env, 2.99) and not ice.is_ice(env, 3.0)
    assert ice.is_ice(env, 3.0, inclusive=True)          # plant.inc:961's "<="
    assert not ice.is_ice(env, None)
    assert ice.is_ice(_env(pct_riffle=50.0), -0.1) and not ice.is_ice(_env(pct_riffle=50.0), 1.0)
    assert ice.light_transmission(env) == 0.15
    assert ice.algal_depth(env) == 2.0
    assert ice.IceSettings().is_windows


def test_aquatox_mode_refuses_anything_but_windows_rule():
    sim = Simulation.load_scenario(FINNISH_STUDY)
    with pytest.raises(ValueError, match="Corrected mode only"):
        ice.set_ice(sim, ice.IceSettings(light_transmission=0.05))
    ice.set_ice(sim, ice.IceSettings())          # Windows' own rule is fine


# -- each gate follows the dates source --------------------------------------

@pytest.mark.parametrize("today,temp,expected", [(True, 10.0, True), (False, 0.5, False), (None, 0.5, True)])
def test_reaeration_gate(today, temp, expected):
    k = oxygen.site_k_reaer(_env(ice_today=today), temp, 3.0)
    assert (k == 0.0) is expected


@pytest.mark.parametrize("today,temp,expected", [(True, 10.0, 2.0), (False, 0.5, 5.4), (None, 3.0, 2.0)])
def test_algal_layer_gate(today, temp, expected):
    env = _env(ice_today=today, use_bathymetry=False)
    assert algae.depth_bottom(_phyto(), env, temp, 1.0, 1.0, 0.3) == expected


def test_algal_layer_depth_and_no_confinement():
    env = _env(ice_today=True, use_bathymetry=False, ice=ice.IceSettings(algal_depth_m=4.0))
    assert algae.depth_bottom(_phyto(), env, 1.0, 1.0, 1.0, 0.3) == 4.0
    env.ice = ice.IceSettings(algal_depth_m=None)
    assert algae.depth_bottom(_phyto(), env, 1.0, 1.0, 1.0, 0.3) == 5.4
    env.ice = ice.IceSettings(algal_depth_m=6.0)          # deeper than the lake: no confinement
    assert algae.depth_bottom(_phyto(), env, 1.0, 1.0, 1.0, 0.3) == 5.4


@pytest.mark.parametrize("today,temp,factor", [(True, 10.0, 2.0), (False, 0.5, 1.0), (None, 0.5, 2.0)])
def test_sedimentation_gate(today, temp, factor):
    det = SimpleNamespace(layer="water", phase="particulate", value=1.0, type="refractory", name="R detr part")
    drivers = [SimpleNamespace(structure=SimpleNamespace(driver="temperature"), value=temp, name="Temperature"),
               SimpleNamespace(structure=SimpleNamespace(driver="wind"), value=0.0, name="Wind")]
    env = _env(ice_today=today, sed_layers=None, k_sed=0.1, mean_discharge=0.0, segment="epi")
    env.mean_thickness = lambda: 5.0
    env.get_true_discharge = lambda t, dt: 0.0
    base = 0.1 / 5.0 * 1.0
    got = df.sedimentation(det, datetime(2000, 1, 1), 1.0, env, drivers)
    assert got == pytest.approx(base * factor)


@pytest.mark.parametrize("today,temp,off", [(True, 10.0, True), (False, 0.5, False), (None, 0.5, False)])
def test_volatilisation_gate_only_with_dates_or_series(today, temp, off):
    # On the temperature rule (today None) the port keeps its old behaviour
    # (no gate; CLAUDE.md 5.117), so neither mode's default moves.
    assert toxicant.volatilization_off_under_ice(_env(ice_today=today), temp) is off


def test_light_and_wind_follow_the_dates_in_a_run(tmp_path):
    """the optional Finnish study's January 1992 is 0.9 deg C: ice by temperature. Dates that
    say open water switch the light and wind gates off together; dates
    that say ice switch them on, with the Corrected light fraction."""
    def run(text, **kw):
        sim = Simulation.load_scenario(FINNISH_STUDY).set_mode("corrected")
        ice.set_ice(sim, ice.IceSettings(source=ice.DATES, dates=ice.read_ice_dates(
            _write(tmp_path, "d.csv", text)), **kw))
        sim.run(time_start=datetime(1992, 1, 1), time_end=datetime(1992, 1, 3), dt_days=1.0)
        return sim
    open_water = run("ice_on;ice_off\n01.02.1992;02.02.1992\n")
    covered = run("ice_on;ice_off\n01.12.1991;01.05.1992\n", light_transmission=0.05)
    for sim, factor, wind in ((open_water, 1.0, 3.0), (covered, 0.05, 0.0)):
        light = next(sv for sv in sim.state_vars if getattr(getattr(sv, "structure", None), "driver", None) == "light")
        wind_sv = next(sv for sv in sim.state_vars if getattr(getattr(sv, "structure", None), "driver", None) == "wind")
        assert wind_sv.value == wind
        assert light.value == pytest.approx(sim.env.get_light(datetime(1992, 1, 3)) * factor)


# -- dates and series --------------------------------------------------------


@pytest.mark.parametrize("text,match", [
    ("ice_on;ice_off\n01.04.2015;01.01.2015\n", "not after"),
    ("ice_on;ice_off\n01.12.2014;01.04.2015\n01.01.2015;02.01.2015\n", "more than one winter"),
    ("ice_on;ice_off\n31.13.2014;01.04.2015\n", "not a date"),
])
def test_bad_dates_are_refused(tmp_path, text, match):
    with pytest.raises(ice.IceInputError, match=match):
        ice.read_ice_dates(_write(tmp_path, "d.csv", text))


def test_series_from_dates_equals_dates_in_a_run(tmp_path):
    """W1.5 run G in small: a series derived from the dates gives the same
    result as the dates source."""
    dates_p = _write(tmp_path, "d.csv", "ice_on;ice_off\n20.12.1991;10.01.1992\n")
    series = ice.series_from_dates(ice.read_ice_dates(dates_p), date(1992, 1, 1), date(1992, 1, 20))
    series_p = tmp_path / "s.csv"
    ice.write_ice_series(series, series_p)

    def run(settings):
        sim = Simulation.load_scenario(FINNISH_STUDY).set_mode("corrected")
        ice.set_ice(sim, settings)
        sim.run(time_start=datetime(1992, 1, 1), time_end=datetime(1992, 1, 20), dt_days=1.0)
        return sim._outputs
    a = run(ice.build(ice_dates=str(dates_p)))
    b = run(ice.build(ice_series=str(series_p)))
    assert a == b


# -- output columns -----------------------------------------------------------

OLD_COLUMNS = ["time", "volume_m3", "inflow_m3_per_day", "outflow_m3_per_day", "temp_epi_degC", "temp_hypo_degC",
               "wind_m_s", "light_ly_d", "ph", "tss_mg_l", "nitrogen_total_mg_l", "phosphorus_total_mg_l",
               "oxygen_mg_l", "chlorophyll_a_ug_l"]


def _main(tmp_path, name, *extra):
    out = tmp_path / name
    r = subprocess.run([sys.executable, str(ROOT / "main.py"), "-i", FINNISH_STUDY, "--start", "01.01.1992",
                        "--end", "05.01.1992", "--all-series-csv", str(out), *extra],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = [ln for ln in out.read_text().splitlines() if not ln.startswith("#")]
    rows = list(csv.reader(lines, delimiter=";"))
    return rows[0], rows[1:], r


def test_output_columns_appended_and_old_unchanged(tmp_path):
    from main import W1_COLUMNS
    head, rows, _ = _main(tmp_path, "a.csv")
    assert head == OLD_COLUMNS + list(W1_COLUMNS)
    ix = head.index("ice")
    assert {r[ix] for r in rows} == {"1"}                  # 0.9 deg C: ice by temperature
    assert all(r[head.index("secchi_m")] for r in rows)
    # mixed in January: the hypolimnion columns are empty
    assert all(r[head.index("hypo_oxygen_mg_l")] == "" for r in rows)


def test_main_ice_options(tmp_path):
    d = _write(tmp_path, "d.csv", "ice_on;ice_off\n01.02.1992;01.03.1992\n")
    head, rows, r = _main(tmp_path, "b.csv", "--mode", "corrected", "--ice-dates", str(d),
                          "--ice-light-transmission", "0.05", "--under-ice-algal-depth", "none")
    assert {row[head.index("ice")] for row in rows} == {"0"}
    out = tmp_path / "c.csv"
    bad = subprocess.run([sys.executable, str(ROOT / "main.py"), "-i", FINNISH_STUDY, "--start", "01.01.1992",
                          "--end", "02.01.1992", "--all-series-csv", str(out), "--ice-dates", str(d)],
                         cwd=ROOT, capture_output=True, text=True)
    assert bad.returncode != 0 and "Corrected mode only" in (bad.stderr + bad.stdout)


def test_scenario_toml_ice_keys(tmp_path):
    from aquatox import scenarios as sc
    d = _write(tmp_path, "d.csv", "ice_on;ice_off\n01.12.1991;01.04.1992\n")
    base = {"study": FINNISH_STUDY, "mode": "corrected", "ice_dates": str(d), "under_ice_algal_depth_m": "none"}
    s = sc.parse(base, tmp_path / "x.toml")
    assert s.ice.source == "dates" and s.ice.algal_depth_m is None
    with pytest.raises(sc.ScenarioError, match="Corrected mode only"):
        sc.parse(dict(base, mode="aquatox"), tmp_path / "x.toml")
    with pytest.raises(sc.ScenarioError, match="calendar days"):
        sc.parse(dict(base, forcing={"method": "resample_years"}), tmp_path / "x.toml")
