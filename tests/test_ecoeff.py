# tests/test_ecoeff.py
"""Eq. (41)'s extinction coefficients come from the study's own site record
(ECoeffWater, ECoeffSED, ECoeffDOM, ECoeffPOM), not Table 7's defaults --
CLAUDE.md 5.46, correcting 5.22's reading that no study writes them."""
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from aquatox import algae
from aquatox.core import Simulation

ROOT = Path(__file__).resolve().parent.parent

# ECoeffWater as written in each bundled study (grep of the files).
WATER_EXTINCTION = {
    "Lake George NY.txt": 0.02,
    "Lake Jesup FL.txt": 0.02,
    "Skensved Denmark TCE.txt": 0.05,
    "Onondaga Lake NY Sed Diagenesis.txt": 0.1,
    "Lake Ontario PCBs.txt": 0.2,
    "LakePyhajarviFinland.txt": 0.2,
}


@pytest.mark.parametrize("filename,expected", sorted(WATER_EXTINCTION.items()))
def test_every_study_carries_its_own_extinction_coefficients(filename, expected):
    env, _ = Simulation.parse_scenario(str(ROOT / filename))
    assert env.water_extinction == pytest.approx(expected)
    for name in ("ecoeff_sed", "ecoeff_dom", "ecoeff_pom"):
        assert getattr(env, name) is not None, name


def test_missing_coefficients_fall_back_to_table_7():
    coeffs = algae._extinction_coefficients(SimpleNamespace())
    assert coeffs == {
        "water_extinction": algae.WATER_EXTINCTION_DEFAULT,
        "ecoeff_dom": algae.ECOEFF_DOM_DEFAULT,
        "ecoeff_pom": algae.ECOEFF_POM_DEFAULT,
        "ecoeff_sed": algae.ECOEFF_SED_DEFAULT,
    }


def test_site_water_extinction_lowers_light_limitation():
    """the optional Finnish study's ECoeffWater (0.2) is ten times Table 7's 0.02: the same
    alga on the same day is more light-limited (lower Lt_LIM)."""
    env, state_vars = Simulation.parse_scenario(str(ROOT / "LakePyhajarviFinland.txt"))
    sim = Simulation.from_parsed(env, state_vars)
    plant = next(sv for sv in sim.state_vars if sv.name == "Diatoms1: [Cyclotella nana]")
    t = datetime(1992, 6, 1)

    site = {}
    algae.plant_net_rate(plant, t, 1.0, sim.env, sim.state_vars, diagnostics=site)
    sim.env.water_extinction = algae.WATER_EXTINCTION_DEFAULT
    default = {}
    algae.plant_net_rate(plant, t, 1.0, sim.env, sim.state_vars, diagnostics=default)

    assert site["Lt_LIM"] < default["Lt_LIM"]
