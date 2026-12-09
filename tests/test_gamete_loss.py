"""Invertebrate GameteLoss (TAnimal.GameteLoss, animal.inc :2140-2160;
CLAUDE.md 5.74) and where it goes (TDetritus.DetritalFormation ->
SuspLabDetr, TRemineralize.NutrRelGamLoss)."""
from types import SimpleNamespace

import pytest

from aquatox.animals import invertebrate_gamete_loss
from aquatox import detrital_formation as _df


def _params(**kw):
    base = dict(animal_type="Plankton Invert", k_cap=2.0, pct_gamete=0.1, g_mort=0.9)
    base.update(kw)
    return SimpleNamespace(**base)


ENV = SimpleNamespace(kcap_depth=lambda: 4.0)


def test_below_capacity_the_adult_fraction_is_state_over_kcap():
    loss = invertebrate_gamete_loss(0.5, _params(), ENV)
    assert loss == pytest.approx(0.9 * (0.5 / 2.0) * 0.1 * 0.5)


def test_above_capacity_all_are_adults():
    assert invertebrate_gamete_loss(3.0, _params(), ENV) == pytest.approx(0.9 * 0.1 * 3.0)


def test_benthic_kcap_is_converted_to_g_m3():
    """KCAP_in_g_m3: KCap (g/m2) / depth for zoobenthos."""
    loss = invertebrate_gamete_loss(0.1, _params(animal_type="Benthic Invert.", k_cap=2.0), ENV)
    assert loss == pytest.approx(0.9 * (0.1 / 0.5) * 0.1 * 0.1)


def test_no_gametes_without_pct_gamete_or_kcap():
    assert invertebrate_gamete_loss(1.0, _params(pct_gamete=0.0), ENV) == 0.0
    assert invertebrate_gamete_loss(1.0, _params(k_cap=0.0), ENV) == 0.0


def test_gametes_become_particulate_labile_detritus():
    from aquatox.state import Detritus
    lab = Detritus(name="L detr part", value=1.0, units="mg/L", type="labile", layer="water", phase="particulate")
    env = SimpleNamespace(organism_losses={})
    _df.record_losses(env, SimpleNamespace(name="Daphnia"), "animal", gamete=0.01)
    rates = _df.formation_rates([lab], env)
    assert rates[lab.name] == pytest.approx(0.01)
