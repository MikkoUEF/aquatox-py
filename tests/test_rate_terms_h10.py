# tests/test_rate_terms_h10.py
"""Packet H10: the reference reader's results span and the phytoplankton
rate terms in Windows' units (percent of biomass per day; CLAUDE.md 5.96)."""
from datetime import datetime
from pathlib import Path

import pytest

from aquatox.algae import plant_net_rate, windows_rate_percent
from aquatox.core import Simulation
from aquatox.regression import load_reference
from aquatox.state import Plant

ROOT = Path(__file__).resolve().parent.parent
CRYPTO = "OtherAlg2: [Cryptomonas]"
TERMS = ("Load", "Photosyn", "Respir", "Excret", "Other Mort", "Predation", "Washout",
         "NetBoundary", "Sediment", "TurbDiff", "SinkToHypo", "SinkFromEpi")


def test_windows_rate_percent_divides_by_state_and_zeroes_below_tiny():
    assert windows_rate_percent(2.0, {"Washout": 0.1}) == {"Washout": pytest.approx(5.0)}
    assert windows_rate_percent(1e-20, {"Washout": 0.1}) == {"Washout": 0.0}


