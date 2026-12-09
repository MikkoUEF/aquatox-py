"""CLAUDE.md 5.73: UseConstant decides between a loading's constant and its
series (TStateVariable.GetInflowLoad, loading.inc ReturnAltLoad), and
Perform_Dilute_or_Concentrate (AQSTUDY.inc :3940-3960) after each step."""
from datetime import datetime
from pathlib import Path

import pytest

from aquatox.core import Simulation
from aquatox.loadings import LoadingSlot
from aquatox.solver import dilute_or_concentrate
from aquatox.state import dilutes_with_volume

ROOT = Path(__file__).resolve().parent.parent
SERIES = "n=2; 08/01/1992,  3.0E+0000; 14/01/1992,  2.0E+0000"


def test_a_true_use_constant_hides_the_series():
    slot = LoadingSlot(slot="inflow", use_constant=True, const_load=0.55, declared_count=2, raw_series=SERIES)
    assert not slot.has_series and slot.is_constant()
    assert slot.scaled_constant() == pytest.approx(0.55)


def test_a_false_use_constant_reads_the_series():
    slot = LoadingSlot(slot="inflow", use_constant=False, const_load=0.55, declared_count=2, raw_series=SERIES)
    assert slot.has_series and not slot.is_constant()


def test_dilute_divides_by_the_volume_change():
    y_prev = [100.0, 2.0, 5.0]
    y = [200.0, 4.0, 5.0]
    assert dilute_or_concentrate(y_prev, y, 0, [1]) == [200.0, 2.0, 5.0]
    assert dilute_or_concentrate(y_prev, [100.0, 4.0, 5.0], 0, [1]) == [100.0, 4.0, 5.0]


