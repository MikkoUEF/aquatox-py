"""Packet R3.8: Windows' one Diagenesis_Rec for both layers of a stratified
segment (``diagenesis.share_mixing``). Aquatox mode reproduces Windows'
layer-2 P gain with the steady layer 1 (the addendum of 3.11.2026, pools
from Windows' saved run of the corrected lake A file); Corrected mode
keeps each layer's own W12 and KL12 and conserves P and N."""
import copy
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from aquatox import diagenesis as D
from aquatox import modes

ROOT = Path(__file__).resolve().parent.parent


def _env(mode, kl12, w12):
    return SimpleNamespace(model_mode=mode, diagenesis=SimpleNamespace(kl12=kl12, w12=w12))


def test_aquatox_mode_reads_the_hypolimnions_coefficients_corrected_mode_its_own():
    epi, hypo = _env(modes.AQUATOX, 0.02, 1e-4), _env(modes.AQUATOX, 0.007, 3e-5)
    D.share_mixing(epi, hypo)
    assert (epi.diagenesis.kl12, epi.diagenesis.w12) == (0.007, 3e-5)
    epi, hypo = _env(modes.CORRECTED, 0.02, 1e-4), _env(modes.CORRECTED, 0.007, 3e-5)
    D.share_mixing(epi, hypo)
    assert (epi.diagenesis.kl12, epi.diagenesis.w12) == (0.02, 1e-4)
    D.share_mixing(_env(modes.AQUATOX, 0.02, 1e-4), SimpleNamespace(diagenesis=None))   # no bed: nothing


def _bed_p_kg(sim):
    """Sediment layer 2's P (PO4 + POP), kg, over the bed of every segment
    -- Windows' "P Mass Bottom Sed."."""
    out = 0.0
    for env, vars_ in ((sim.env, sim.state_vars), (sim.hypo_env, sim.hypo_vars)):
        if env is None or env.diagenesis is None:
            continue
        st = D._states(vars_, env)
        layer2 = st.get(D.PHOSPHATE, 2) + sum(st.get(n, 2) for n in D.POP)
        out += layer2 * D.diagenesis_volume(env, env.diagenesis, 2) * 1e-3
    return out


