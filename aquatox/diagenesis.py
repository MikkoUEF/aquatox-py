# aquatox/diagenesis.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: animal.inc, Diagenesis.pas, Diagenesis_Calcs.pas, global.pas, Numerical.inc, reminerl.inc, State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""The sediment diagenesis model wired into the run (manual chapter 7,
packet H6, CLAUDE.md 5.61), ported from AQUATOX's own source:
Diagenesis_Calcs.pas (the 21 state variables' derivatives), State.inc
(TStates.CalculateSOD, MassTransfer, CalcDeposition, DiagenesisVol,
Diagenesis_Detr) and reminerl.inc (the water-column fluxes).

A study carries the model when its file holds the ObjID 1062-1070 state
variables (written "Undisplayed"; ``aquatox.classify``). Units follow the
source: sediment states in g/m3 of their own layer, H1/H2 the layer
thicknesses (m), SOD in g O2/m2/d.

Couplings to the water column:

- deposition: algal sinking, particulate detritus sedimentation and all
  animal defecation (``CalcDeposition``) feed POC/PON/POP G1-G3 and
  biogenic silica; without sedimented detritus compartments nothing else
  receives them;
- fluxes: layer-1 ammonia, nitrate and phosphate exchange with the water
  (``Flux2Water``), oxygen loses SOD;
- deposit feeders eat ``Diagenesis_Detr`` in place of sedimented detritus,
  taken from POC/PON/POP G1 (labile) or G2 (refractory).

``calculate_sod`` runs once per integration step before its first
derivative (Numerical.inc: ``If Step=1 then CalculateSOD``); with
``Diagenesis_Steady_State`` it also sets the layer-1 ammonia, nitrate,
sulfide and phosphate to their steady state.

Not ported: the toxicant terms (no study has a toxicant with diagenesis),
the stratified epilimnion/hypolimnion split of the bed at stratification
and overturn (State.inc Initiate_Stratification/Overturn; the port runs one
segment, and the bed volume uses the epilimnion's benthic fraction while
stratified, as DiagenesisVol does), and the mass-balance tracking arrays.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .core import Environment
    from .state import StateVariable

# AllVariables (global.pas).
AMMONIA, NITRATE, PHOSPHATE = 20, 21, 22
SILICA, AVAIL_SILICA, METHANE, SULFIDE = 32, 33, 36, 37
POC = (38, 39, 40)
PON = (41, 42, 43)
POP = (44, 45, 46)
SEDM_REFR_DETR, SEDM_LAB_DETR = 51, 52

#: TNH4_Sediment..TSilica_Sediment ObjectIDs (Diagenesis_Calcs.pas).
OBJ_IDS = frozenset(range(1062, 1071))

DETR_OM_2_OC = 1.90       # global.pas
DEF2_SED_LAB_DETR = 0.5   # global.pas
PLANT_SINK_LABILE = 0.92  # CalcDeposition.SumSed
TINY = 5e-19              # global.pas
MAX_S = 1.0               # MassTransfer, m/d

_STATE_TEXT = {
    AMMONIA: "Ammonia", NITRATE: "NO3", PHOSPHATE: "PO4", SILICA: "Silica",
    AVAIL_SILICA: "Biogenic_Silica", METHANE: "Methane", SULFIDE: "Sulfide",
    POC[0]: "POC_G1", POC[1]: "POC_G2", POC[2]: "POC_G3",
    PON[0]: "PON_G1", PON[1]: "PON_G2", PON[2]: "PON_G3",
    POP[0]: "POP_G1", POP[1]: "POP_G2", POP[2]: "POP_G3",
}

#: The names deposit feeders' sedimented-detritus prey take, as the port
#: names those compartments elsewhere.
PREY_NAMES = {SEDM_LAB_DETR: "Labile sed. detritus", SEDM_REFR_DETR: "Refrac. sed. detritus"}


def state_name(n_state: int, layer: int) -> str:
    """The Windows output name, e.g. ``L2 POC_G1`` (StateText with the
    layer prefix)."""
    return f"L{layer} {_STATE_TEXT.get(n_state, str(n_state))}"


@dataclass
class DenitrL1Total:
    """Layer-1 denitrification, kg N, time-integrated over accepted steps."""

    kg: float = 0.0


#: The diagnostic output column (not a Windows column).
DENITR_L1_COLUMN = "N Denitr. Sed. L1 (not in Windows MB)"


@dataclass
class DiagenesisModel:
    """The sediment bed's parameters and the per-step SOD state
    (``TStates.SOD``, ``W12``, ``KL12``)."""

    params: Dict[str, float]
    steady_state: bool = False
    sod: float = -1.0
    w12: float = 0.0
    kl12: float = 0.0
    #: Diag_Track-style diagnostics of the last evaluation, per m2 of bed.
    last: Dict[str, float] = field(default_factory=dict)
    #: Layer-1 denitrification of the last CalculateSOD (g N/m2/d) and the
    #: bed area it applies to (m2), and its running total (kg, a
    #: ``DenitrL1Total`` shared by the epilimnion's and hypolimnion's copies).
    #: Windows leaves it out of the N mass balance in steady state
    #: (Diagenesis_Calcs.pas:465, "don't track denitrification MB in
    #: steady-state layer as irrelevant"); it is a real loss (Phase J, J4b).
    denitr_l1_rate: float = 0.0
    denitr_l1_area: float = 0.0
    denitr_l1: "DenitrL1Total" = None
    #: Packet R4: how the dynamic (unsteady) layer 1 is integrated,
    #: "explicit" (with everything else by the Runge-Kutta step, as Windows)
    #: or "exponential" (``freeze_layer1``/``layer1_means``). No effect on a
    #: steady layer 1.
    layer1_solver: str = "explicit"
    #: The exponential method's step-start coefficients and states
    #: (``freeze_layer1``); None when the method is off.
    l1_frozen: Optional[dict] = None
    #: The exponential method's layer-1 denitrification of the last
    #: evaluation, g N/d over the bed (read by the budget).
    l1_denitr_g_d: Optional[float] = None

    def __post_init__(self):
        if self.denitr_l1 is None:
            self.denitr_l1 = DenitrL1Total()

    def p(self, key: str) -> float:
        return self.params[key]


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------

class _States:
    """The diagenesis and water-column state values of one evaluation."""

    def __init__(self, state_vars: List["StateVariable"]):
        Animal = _state.Animal

        self.sed: Dict[tuple, "StateVariable"] = {}
        self.water: Dict[str, "StateVariable"] = {}
        self.animals = []
        for sv in state_vars:
            st = getattr(sv, "structure", None)
            if st is not None and st.kind == _classify.KIND_DIAGENESIS:
                self.sed[(st.n_state, st.layer)] = sv
            elif st is not None and st.kind in (
                _classify.KIND_AMMONIA, _classify.KIND_NITRATE, _classify.KIND_PHOSPHORUS,
                _classify.KIND_OXYGEN,
            ):
                self.water[st.kind] = sv
            if isinstance(sv, Animal):
                self.animals.append(sv)
            if st is not None and st.kind == _classify.KIND_DRIVER and st.driver == "temperature":
                self.temperature = sv.value

    def get(self, n_state: int, layer: int) -> float:
        sv = self.sed.get((n_state, layer))
        return sv.value if sv is not None else 0.0

    def water_value(self, kind: str) -> float:
        sv = self.water.get(kind)
        return sv.value if sv is not None else 0.0


def _states(state_vars: List["StateVariable"], env: "Environment") -> _States:
    """``_States`` of this rate evaluation, built once for all its callers
    (``Environment.eval_cache``, packet P1.2); a fresh one outside."""
    cache = getattr(env, "eval_cache", None)
    if cache is None:
        return _States(state_vars)
    key = ("diagenesis_states", id(state_vars))
    st = cache.get(key)
    if st is None:
        st = cache[key] = _States(state_vars)
    return st


def is_included(state_vars: List["StateVariable"]) -> bool:
    """TStates.Diagenesis_Included: POC_G1 in layer 2 exists."""
    return any(
        getattr(getattr(sv, "structure", None), "n_state", None) == POC[0]
        and getattr(sv.structure, "layer", None) == 2
        and sv.structure.kind == "diagenesis"
        for sv in state_vars
    )


def diagenesis_volume(env: "Environment", model: DiagenesisModel, layer: int) -> float:
    """TStates.DiagenesisVol: SurfArea x H, times the epilimnion's benthic
    fraction ``AreaFrac(MeanThick[Epi], ZMax)`` while stratified."""
    h = model.p("H1") if layer == 1 else model.p("H2")
    volume = env.area * h
    if getattr(env, "linked_pair", False):
        # Stratified in a linked pair too (State.inc :874-879): EpiFrac =
        # AreaFrac(MeanThick[Epi], ZMax), MeanThick[Epi] the epilimnion
        # segment's volume over its area, ZMax and P_Shape this segment's.
        epi = env if getattr(env, "link_vseg", None) == "epi" else env.link_partner
        frac = env.area_fraction(epi.volume / epi.area) if epi.area else 1.0
        return volume * (frac if getattr(env, "link_vseg", None) == "epi" else 1.0 - frac)
    if env.split:
        frac = env.epi_benthic_fraction()
        volume *= frac if env.segment == "epi" else 1.0 - frac
    elif env.is_stratified:
        volume *= env.area_fraction(env.mean_thickness())
    return volume


def segment_volume(env: "Environment") -> float:
    """SegVolum[VSeg]: the epilimnion's while stratified."""
    if env.split:
        return env.seg_volume()
    return env.epilimnion_volume() if env.is_stratified else env.current_volume()


def _temperature(env: "Environment", states: _States) -> float:
    return getattr(states, "temperature", 20.0)


def mass_transfer(model: DiagenesisModel, oxygen: float) -> float:
    """TStates.MassTransfer: s = SOD / O2, m/d, within [Tiny, 1]."""
    s = MAX_S if oxygen < TINY else model.sod / oxygen
    return min(max(s, TINY), MAX_S)


# ---------------------------------------------------------------------------
# Rate helpers (Diagenesis_Calcs.pas)
# ---------------------------------------------------------------------------

def nitr_rate(model: DiagenesisModel, nh4_1: float, oxygen: float, temp: float) -> float:
    """TNH4_Sediment.Nitr_Rate, m2/d2 (EFDC eq. 5-19); freshwater KappaNH3."""
    kappa = model.p("KappaNH3f")
    return (kappa ** 2 * model.p("ThtaNH3") ** (temp - 20.0) * model.p("KM_NH3")
            / (model.p("KM_NH3") + nh4_1) * oxygen / (2.0 * model.p("KM_O2_NH3") + oxygen))


def denit_rate(model: DiagenesisModel, layer: int, temp: float) -> float:
    """TNO3_Sediment.Denit_Rate: m2/d2 in layer 1, m/d in layer 2."""
    if layer == 1:
        return model.p("KappaNO3_1f") ** 2 * model.p("ThtaNO3") ** (temp - 20.0)
    return model.p("KappaNO3_2") * model.p("ThtaNO3") ** (temp - 20.0)


def _mineralization(model: DiagenesisModel, n_state: int, value: float, temp: float) -> float:
    """TPOC/TPON/TPOP_Sediment.Mineralization, g/m3 sed/d."""
    for group, key in ((POC, "poc"), (PON, "pon"), (POP, "pop")):
        if n_state in group:
            g = group.index(n_state) + 1
            return (model.p(f"k{key}{g}") * model.p(f"Thta{key.upper()}{g}") ** (temp - 20.0)
                    * value)
    return 0.0


def fdp1(model: DiagenesisModel, oxygen: float) -> float:
    """TPO4_Sediment.fdp1: dissolved phosphate fraction in layer 1."""
    dkd = model.p("dKDPO41f")
    if oxygen > model.p("O2critPO4"):
        kd1 = model.p("KdPO42") * dkd
    else:
        kd1 = model.p("KdPO42") * dkd ** (oxygen / model.p("O2critPO4"))
    return 1.0 / (1.0 + model.p("m1") * kd1)


def _linear_system(a11, a12, a21, a22, b1, b2):
    det = a11 * a22 - a12 * a21
    return (a22 * b1 - a12 * b2) / det, (a11 * b2 - a21 * b1) / det


# ---------------------------------------------------------------------------
# CalculateSOD
# ---------------------------------------------------------------------------


def share_mixing(epi_env, hypo_env) -> None:
    """Packet R3.8: Windows' one ``Diagenesis_Rec`` for both layers of a
    stratified segment. ``W12`` and ``KL12`` are fields of that record
    (Diagenesis.pas:98), the hypolimnion gets the same pointer
    (State.inc:8300) and its ``CalculateSOD`` runs after the epilimnion's
    (Numerical.inc:30-48), so every derivative of the step -- the
    epilimnion bed's included -- reads the hypolimnion's W12 and KL12,
    while the epilimnion's steady layer 1 was solved with its own. With a
    steady layer 1 that mismatch creates P, N and Si in the epilimnion
    bed's layer 2 (CLAUDE.md 5.114). Aquatox mode reproduces it; Corrected
    mode keeps each layer's own coefficients, which conserve mass."""
    epi, hypo = getattr(epi_env, "diagenesis", None), getattr(hypo_env, "diagenesis", None)
    if epi is None or hypo is None or _modes.is_corrected(epi_env):
        return
    epi.kl12, epi.w12 = hypo.kl12, hypo.w12


def calculate_sod(model: DiagenesisModel, state_vars: List["StateVariable"],
                  env: "Environment", relative_error: float = 0.001) -> None:
    """TStates.CalculateSOD: the iterative SOD, w12 and KL12, and (steady
    state) the layer-1 states, written into the state variables."""
    st = _States(state_vars)
    o2 = st.water_value("oxygen")
    temp = _temperature(env, st)
    h2 = model.p("H2")
    w2 = model.p("w2")

    jc = sum(_mineralization(model, n, st.get(n, 2), temp) for n in POC) * h2 * 32.0 / 12.0
    jn = sum(_mineralization(model, n, st.get(n, 2), temp) for n in PON) * h2
    jp = sum(_mineralization(model, n, st.get(n, 2), temp) for n in POP) * h2
    sod_test = jc + jn * 4.57 if model.sod < 0 else model.sod

    benthic = 0.0
    volume = env.current_volume()
    for animal in st.animals:
        if _is_benthic_invert(animal) and env.area:
            benthic += animal.value * volume / env.area
    benthic = max(benthic, 0.001)
    model.w12 = 10 ** (math.log10(benthic) - 2.778151) * 0.0001 / h2
    model.kl12 = model.p("Dd") * model.p("ThtaDd") ** (temp - 20.0) / h2
    kl12, w12 = model.kl12, model.w12

    m1, m2 = model.p("m1"), model.p("m2")
    fda1 = 1.0 / (1.0 + m1 * model.p("KdNH3"))
    fpa1 = 1.0 - fda1
    fda2 = 1.0 / (1.0 + m2 * model.p("KdNH3"))
    fpa2 = 1.0 - fda2
    relax = h2 / (1.0 / 500.0)

    nh3_0 = st.water_value("ammonia")
    no3_0 = st.water_value("nitrate")
    po4_0 = st.water_value("phosphorus")
    nh4_1, nh4_2 = st.get(AMMONIA, 1), st.get(AMMONIA, 2)
    no3_1, no3_2 = st.get(NITRATE, 1), st.get(NITRATE, 2)
    po4_2 = st.get(PHOSPHATE, 2)
    s = TINY
    iterations = 0
    while True:
        # The source re-reads the unchanged states each pass.
        nh4_1, nh4_2 = st.get(AMMONIA, 1), st.get(AMMONIA, 2)
        no3_1, no3_2 = st.get(NITRATE, 1), st.get(NITRATE, 2)
        s = 1e6 if o2 < TINY else sod_test / o2
        s = max(s, TINY)

        k2nh4 = 0.0 if nh4_1 < TINY else nitr_rate(model, nh4_1, o2, temp)
        a11 = -fda1 * kl12 - fpa1 * w12 - k2nh4 / s - fda1 * s - w2
        a12 = fda2 * kl12 + fpa2 * w12
        b1 = -s * nh3_0
        a21 = fda1 * kl12 + fpa1 * w12 + w2
        a22 = -fda2 * kl12 - fpa2 * w12 - w2 - relax
        b2 = -jn - relax * nh4_2
        nh4_1, nh4_2 = _linear_system(a11, a12, a21, a22, b1, b2)
        nsod = 4.57 * k2nh4 / s * nh4_1

        k2denit_1 = denit_rate(model, 1, temp)
        kdenit_2 = denit_rate(model, 2, temp)
        a11 = -kl12 - k2denit_1 / s - w2 - s
        a12 = kl12
        b1 = -s * no3_0 - k2nh4 / s * nh4_1
        a21 = kl12 + w2
        a22 = -kl12 - kdenit_2 - w2 - relax
        b2 = -relax * no3_2
        no3_1, no3_2 = _linear_system(a11, a12, a21, a22, b1, b2)

        jo2no3 = 2.86 * (k2denit_1 / s * no3_1 + kdenit_2 * no3_2)
        model.denitr_l1_rate = k2denit_1 / s * no3_1
        jc_o2 = max(jc - jo2no3, 0.0)
        # Freshwater: methane (salinity 0 < SaltSW).
        ch4sat = 100.0 * (1.0 + env.get_depth() / 10.0) * 1.024 ** (20.0 - temp)
        csod_max = min(math.sqrt(2.0 * kl12 * ch4sat * jc_o2), jc_o2)
        sech_arg = model.p("KappaCH4") * model.p("ThtaCH4") ** (temp - 20.0) / s
        if sech_arg < 400:
            csod = csod_max * (1.0 - 2.0 / (math.exp(sech_arg) + math.exp(-sech_arg)))
        else:
            csod = csod_max

        model.sod = (sod_test + csod + nsod) / 2.0
        if model.sod == 0:
            ok = True
        else:
            ok = abs((model.sod - sod_test) / model.sod) <= relative_error
        iterations += 1
        if iterations > 5000:
            ok = True
        sod_test = model.sod
        if ok:
            break

    model.denitr_l1_area = diagenesis_volume(env, model, 1) / model.p("H1")
    if model.steady_state:
        _set(st, AMMONIA, 1, nh4_1)
        _set(st, NITRATE, 1, no3_1)
        # SetL1State(Sulfide, HST1) writes an unassigned local in
        # freshwater (Windows reports 5.3e-315); the port leaves it alone.
        fd1 = fdp1(model, o2)
        fp1 = 1.0 - fd1
        fd2 = 1.0 / (1.0 + m2 * model.p("KdPO42"))
        fp2 = 1.0 - fd2
        a11 = -fd1 * kl12 - fp1 * w12 - fd1 * s - w2
        a12 = fd2 * kl12 + fp2 * w12
        b1 = -s * po4_0
        a21 = fd1 * kl12 + fp1 * w12 + w2
        a22 = -fd2 * kl12 - fp2 * w12 - w2 - relax
        b2 = -jp - relax * po4_2
        po4_1, _ = _linear_system(a11, a12, a21, a22, b1, b2)
        if getattr(env, "p_ledger", None) is not None:
            from . import p_ledger as _p_ledger
            old = st.get(PHOSPHATE, 1)
            _p_ledger.record_l1_po4(env, old, po4_1, diagenesis_volume(env, model, 1))
        _set(st, PHOSPHATE, 1, po4_1)


# ---------------------------------------------------------------------------
# Packet R4: exponential integration of the dynamic layer 1
# ---------------------------------------------------------------------------

#: The layer-1 methods (``DiagenesisModel.layer1_solver``).
LAYER1_SOLVERS = ("explicit", "exponential")

#: The length (d) of the Runge-Kutta attempt being evaluated, set by the
#: solver (``cash_karp_step``, and ``adaptive_step`` for its error-scale
#: derivative). Read only by the exponential layer-1 method.
L1_STEP = [0.0]


def _phi(x: float) -> float:
    """(1 - e^-x)/x, the step-mean factor; its series near 0."""
    if x < 1e-6:
        return 1.0 - x / 2.0 + x * x / 6.0
    return -math.expm1(-x) / x


def _step_mean(c_start: float, source: float, lam: float, h: float) -> float:
    """The mean over [0, h] of the solution of dC/dt = source - lam*C:
    C* + (C(0) - C*)(1 - e^(-lam h))/(lam h), C* = source/lam. As lam h
    grows it tends to the quasi-steady C* (the steady layer 1's balance for
    the same inputs); lam = 0 is linear growth."""
    if lam <= 0.0:
        return c_start + source * h / 2.0
    c_star = source / lam
    return c_star + (c_start - c_star) * _phi(lam * h)


def freeze_layer1(model: DiagenesisModel, state_vars: List["StateVariable"],
                  env: "Environment") -> None:
    """At a step start, after CalculateSOD (and R3.8's sharing of W12/KL12):
    keep the coefficients and states every layer-1 flux needs, for the
    exponential method. Through the step's Runge-Kutta stages each layer-1
    equation is then dC1/dt = P - lam*C1 with constant P and lam, which it
    solves exactly; every flux that involves C1 is evaluated with the
    step-mean C1bar (``layer1_means``) and these coefficients, so the
    fluxes are the same in all stages: the RK update of C1 is the exact
    exponential solution, the water column and layer 2 receive exactly
    what layer 1 loses (mass conserved), and layer 1's error estimate is
    zero (it no longer limits the step). Off (None) for the explicit
    method and a steady layer 1."""
    if model.layer1_solver != "exponential" or model.steady_state:
        model.l1_frozen = None
        return
    st = _States(state_vars)
    o2 = st.water_value("oxygen")
    temp = _temperature(env, st)
    m1, m2 = model.p("m1"), model.p("m2")
    fda1 = 1.0 / (1.0 + m1 * model.p("KdNH3"))
    fda2 = 1.0 / (1.0 + m2 * model.p("KdNH3"))
    fd1 = fdp1(model, o2)
    fd2 = 1.0 / (1.0 + m2 * model.p("KdPO42"))
    o2crit = model.p("O2critSi")
    kdsi1 = model.p("KDSi2") * (model.p("DKDSi1") if o2 > o2crit
                                  else model.p("DKDSi1") ** (o2 / o2crit))
    fdsi1 = 1.0 / (1.0 + m1 * kdsi1)
    fdsi2 = 1.0 / (1.0 + m2 * model.p("KDSi2"))
    model.l1_frozen = {
        "o2": o2, "temp": temp, "s": mass_transfer(model, o2),
        "fda1": fda1, "fpa1": 1.0 - fda1, "fda2": fda2, "fpa2": 1.0 - fda2,
        "fd1": fd1, "fp1": 1.0 - fd1, "fd2": fd2, "fp2": 1.0 - fd2,
        "fdsi1": fdsi1, "fpsi1": 1.0 - fdsi1, "fdsi2": fdsi2, "fpsi2": 1.0 - fdsi2,
        "k2denit1": denit_rate(model, 1, temp),
        "nh4_1": st.get(AMMONIA, 1), "no3_1": st.get(NITRATE, 1),
        "po4_1": st.get(PHOSPHATE, 1), "si_1": st.get(SILICA, 1),
        "nh4_2": st.get(AMMONIA, 2), "no3_2": st.get(NITRATE, 2),
        "po4_2": st.get(PHOSPHATE, 2), "si_2": st.get(SILICA, 2),
        "nh3_0": st.water_value("ammonia"), "no3_0": st.water_value("nitrate"),
        "po4_0": st.water_value("phosphorus"),
        "h": None, "means": None,
    }


def layer1_means(model: DiagenesisModel, h: Optional[float] = None) -> Dict[str, float]:
    """The step-mean layer-1 concentrations (g/m3) over the attempt of length
    ``h`` (default ``L1_STEP``) from ``model.l1_frozen``, and ``knit``, the
    nitrification coefficient k2NH4/s/H1 (1/d) they were solved with.

    lam and P of each equation (coupled_rates' layer-1 terms with C1 alone):
      NH4: lam = knit + (w2 + fda1(s + KL12) + fpa1 W12)/H1,
           P = (s NH3_0 + (fda2 KL12 + fpa2 W12) NH4_2)/H1
      NO3: lam = (k2denit1/s + w2 + s + KL12)/H1,
           P = (s NO3_0 + KL12 NO3_2)/H1 + knit NH4bar
      PO4: lam = (w2 + fd1(s + KL12) + fp1 W12)/H1,
           P = (s PO4_0 + (fd2 KL12 + fp2 W12) PO4_2)/H1
      Si:  lam = (w2 + fdsi1(s + KL12) + fpsi1 W12)/H1,
           P = (fdsi2 KL12 + fpsi2 W12) Si_2/H1
    Nitrification is Michaelis-Menten in NH4_1: knit is taken at the
    step-start NH4_1, then once more at NH4bar (one Picard correction).
    Nitrate's source uses the step-mean nitrification, so the NH4 lost and
    the NO3 gained are the same."""
    f = model.l1_frozen
    if h is None:
        h = L1_STEP[0]
    if f["h"] == h and f["means"] is not None:
        return f["means"]
    h1, w2 = model.p("H1"), model.p("w2")
    s, kl12, w12 = f["s"], model.kl12, model.w12
    lam_nh4 = (w2 + f["fda1"] * (s + kl12) + f["fpa1"] * w12) / h1
    src_nh4 = (s * f["nh3_0"] + (f["fda2"] * kl12 + f["fpa2"] * w12) * f["nh4_2"]) / h1
    knit = nitr_rate(model, f["nh4_1"], f["o2"], f["temp"]) / s / h1
    nh4 = _step_mean(f["nh4_1"], src_nh4, lam_nh4 + knit, h)
    knit = nitr_rate(model, nh4, f["o2"], f["temp"]) / s / h1
    nh4 = _step_mean(f["nh4_1"], src_nh4, lam_nh4 + knit, h)
    no3 = _step_mean(f["no3_1"], (s * f["no3_0"] + kl12 * f["no3_2"]) / h1 + knit * nh4,
                     (f["k2denit1"] / s + w2 + s + kl12) / h1, h)
    po4 = _step_mean(f["po4_1"], (s * f["po4_0"] + (f["fd2"] * kl12 + f["fp2"] * w12) * f["po4_2"]) / h1,
                     (w2 + f["fd1"] * (s + kl12) + f["fp1"] * w12) / h1, h)
    si = _step_mean(f["si_1"], (f["fdsi2"] * kl12 + f["fpsi2"] * w12) * f["si_2"] / h1,
                    (w2 + f["fdsi1"] * (s + kl12) + f["fpsi1"] * w12) / h1, h)
    f["h"], f["means"] = h, {"nh4": nh4, "no3": no3, "po4": po4, "si": si, "knit": knit}
    return f["means"]


def _set(st: _States, n_state: int, layer: int, value: float) -> None:
    sv = st.sed.get((n_state, layer))
    if sv is not None:
        sv.value = value


def _is_benthic_invert(animal) -> bool:
    params = getattr(animal, "params", None)
    kind = (getattr(params, "animal_type", None) or "").strip()
    return kind in ("Benthic Invert.", "Benthic Insect")


# ---------------------------------------------------------------------------
# Deposition (CalcDeposition) and deposit feeding (Diagenesis_Detr)
# ---------------------------------------------------------------------------

def _deposition_inputs(state_vars: List["StateVariable"], env: "Environment"):
    """The parts of CalcDeposition that are the same for every class: each
    animal's defecation, each sinking alga, and each particulate water
    detritus's sedimentation net of what sinks to the hypolimnion. Once
    per rate evaluation (packet P1.2); each class then weights them in the
    same order as before."""
    cache = getattr(env, "eval_cache", None)
    key = ("deposition_inputs", id(state_vars))
    if cache is not None and key in cache:
        return cache[key]
    Animal = _state.Animal
    Detritus = _state.Detritus
    Plant = _state.Plant

    food_web = getattr(env, "food_web", None)
    animals = [sv for sv in state_vars if isinstance(sv, Animal)] if food_web is not None else []
    defecation = [food_web.last_defecation.get(sv.name, 0.0) for sv in animals]
    # Corrected mode: the N and P each animal's faeces carry (packet H13.2)
    faeces = ([food_web.last_faeces.get(sv.name) for sv in animals]
              if _modes.is_corrected(env) else None)
    algae = []
    for rec in (getattr(env, "organism_losses", None) or {}).values():
        org = rec.get("organism")
        if not isinstance(org, Plant) or rec["group"] != "alga" or not rec["sink"]:
            continue
        algae.append((rec["sink"], org))
    detritus = []
    for sv in state_vars:
        if not (isinstance(sv, Detritus) and sv.layer == "water" and sv.phase == "particulate"):
            continue
        sedimented = _df.sedimentation(sv, env._diag_t, env._diag_dt, env, state_vars)
        detritus.append((sv.type == "labile", sedimented - _df.sink_to_hypo(sedimented, env)))
    out = (food_web is not None, defecation, algae, detritus, faeces)
    if cache is not None:
        cache[key] = out
    return out


def deposition(model: DiagenesisModel, n_state: int, state_vars: List["StateVariable"],
               env: "Environment") -> float:
    """TStates.CalcDeposition for one carbon, nutrient or silica class,
    g/m2/d of bed: algal sinking, particulate detritus sedimentation and
    defecation, from the water column's own terms of this evaluation."""
    sed = 0.0
    defe = 0.0
    has_food_web, defecation, algae, detritus, faeces = _deposition_inputs(state_vars, env)
    remin = _remin_ratios(env)

    # Defecation: all of it goes to the bed (SumDef).
    if n_state != AVAIL_SILICA and has_food_web:
        if n_state in (PON[0], POP[0], POC[0]):
            frac = DEF2_SED_LAB_DETR
        elif n_state in (PON[1], POP[1], POC[1]):
            frac = 1.0 - DEF2_SED_LAB_DETR
        else:
            frac = 0.0
        if n_state in PON:
            nfrac = remin["n_lab"]
        elif n_state in POP:
            nfrac = remin["p_lab"]
        else:
            nfrac = 1.0 / DETR_OM_2_OC
        if frac and faeces is not None and n_state in PON + POP:
            # Corrected mode: the faeces' own N and P (corrected.consumer_balance),
            # split between the classes like their carbon.
            key = "N" if n_state in PON else "P"
            for d, fc in zip(defecation, faeces):
                defe += frac * (fc[key] if fc is not None else d * nfrac)
        elif frac:
            for d in defecation:
                defe += frac * d * nfrac

    # Algal sinking (SumSed, IsAlgae).
    for sink, org in algae:
        if n_state == AVAIL_SILICA:
            frac = 1.0
            nfrac = model.p("Si_Diatom") if _is_diatom(org) else 0.0
        else:
            if n_state in (PON[0], POP[0], POC[0]):
                frac = PLANT_SINK_LABILE
            elif n_state in (PON[1], POP[1], POC[1]):
                frac = 1.0 - PLANT_SINK_LABILE
            else:
                frac = 0.0
            if n_state in PON:
                nfrac = _nc.organism_ratio(org, env, "N") or 0.0
            elif n_state in POP:
                nfrac = _nc.organism_ratio(org, env, "P") or 0.0
            else:
                nfrac = 1.0 / DETR_OM_2_OC
        sed += sink * frac * nfrac

    # Particulate detritus sedimentation.
    for labile, net in detritus:
        if labile and n_state in (PON[0], POP[0], POC[0]):
            nfrac = {PON[0]: remin["n_lab"], POP[0]: remin["p_lab"]}.get(n_state, 1.0 / DETR_OM_2_OC)
        elif not labile and n_state in (PON[1], POP[1], POC[1], POC[2]):
            lignin = model.p("LigninDetr")
            nfrac = {
                PON[1]: remin["n_refr"], POP[1]: remin["p_refr"],
                POC[2]: lignin / DETR_OM_2_OC, POC[1]: (1.0 - lignin) / DETR_OM_2_OC,
            }[n_state]
        else:
            continue
        sed += net * nfrac

    return (sed + defe) * segment_volume(env) / diagenesis_volume(env, model, 2) * model.p("H2")


def _is_diatom(plant) -> bool:
    return plant.name.lower().startswith("diatoms")


def _remin_ratios(env: "Environment") -> Dict[str, float]:
    return {
        "n_lab": env.n2org_lab or 0.0, "n_refr": env.n2org_refr or 0.0,
        "p_lab": env.p2org_lab or 0.0, "p_refr": env.p2org_refr or 0.0,
    }


def diagenesis_detritus(model: DiagenesisModel, labile: bool, state_vars: List["StateVariable"],
                        env: "Environment") -> float:
    """TStates.Diagenesis_Detr: sedimented detritus in the bed as organic
    matter, mg/L of water -- the least of what its C, N and P support."""
    st = _states(state_vars, env)
    remin = _remin_ratios(env)
    g = 0 if labile else 1
    n_ratio = remin["n_lab"] if labile else remin["n_refr"]
    p_ratio = remin["p_lab"] if labile else remin["p_refr"]
    candidates = [st.get(POC[g], 2) * DETR_OM_2_OC]
    if n_ratio:
        candidates.append(st.get(PON[g], 2) / n_ratio)
    if p_ratio:
        candidates.append(st.get(POP[g], 2) / p_ratio)
    om = min(candidates)
    return om * diagenesis_volume(env, model, 2) / segment_volume(env)


def prey_proxies(model: DiagenesisModel, state_vars: List["StateVariable"], env: "Environment"):
    """Sedimented detritus as deposit feeders see it: one Detritus per
    class holding ``Diagenesis_Detr`` (animal.inc CalculateSumPrey)."""
    Detritus = _state.Detritus

    proxies = {}
    for n_state, name in PREY_NAMES.items():
        labile = n_state == SEDM_LAB_DETR
        proxies[name] = Detritus(
            name=name, value=diagenesis_detritus(model, labile, state_vars, env), units="mg/L",
            type="labile" if labile else "refractory", layer="sediment",
        )
    return proxies


# ---------------------------------------------------------------------------
# Derivatives
# ---------------------------------------------------------------------------

def coupled_rates(model: DiagenesisModel, state_vars: List["StateVariable"],
                  env: "Environment") -> Dict[str, float]:
    """The derivative of every diagenesis state variable and the
    diagenesis terms of water-column ammonia, nitrate, phosphate and
    oxygen, keyed by state name."""
    st = _states(state_vars, env)
    rates: Dict[str, float] = {}
    o2 = st.water_value("oxygen")
    temp = _temperature(env, st)
    s = mass_transfer(model, o2)
    h1, h2, w2 = model.p("H1"), model.p("H2"), model.p("w2")
    m1, m2 = model.p("m1"), model.p("m2")
    kl12, w12 = model.kl12, model.w12
    steady = model.steady_state
    vol1 = diagenesis_volume(env, model, 1)
    vol2 = diagenesis_volume(env, model, 2)
    seg = segment_volume(env)
    remin = _remin_ratios(env)
    track: Dict[str, float] = {}
    # Packet R4: with the exponential layer-1 method every flux that
    # involves a layer-1 state uses its step-mean value and the step-start
    # coefficients (``freeze_layer1``), the same in every RK stage.
    exp = not steady and model.l1_frozen is not None and model.layer1_solver == "exponential"
    frz = model.l1_frozen if exp else None
    l1m = layer1_means(model) if exp else None
    s1 = frz["s"] if exp else s

    def put(n_state: int, layer: int, value: float) -> None:
        sv = st.sed.get((n_state, layer))
        if sv is not None:
            rates[sv.name] = rates.get(sv.name, 0.0) + value

    def put_water(kind: str, value: float) -> None:
        sv = st.water.get(kind)
        if sv is not None:
            rates[sv.name] = rates.get(sv.name, 0.0) + value

    def flux_to_anaerobic(fd1, fp1, fd2, fp2, c1, c2, layer):
        f = -(w12 * (fp2 * c2 - fp1 * c1) + kl12 * (fd2 * c2 - fd1 * c1))
        return f / (h1 if layer == 1 else h2)

    # Predation on the bed (TPOC/TPON/TPOP_Sediment.Predn), from the food
    # web's consumption of the sedimented-detritus proxies.
    eaten = getattr(getattr(env, "food_web", None), "last_diagenesis_predation", {}) or {}
    pred_om = {0: eaten.get(PREY_NAMES[SEDM_LAB_DETR], 0.0),
               1: eaten.get(PREY_NAMES[SEDM_REFR_DETR], 0.0)}

    # POC, PON, POP.
    for group, key in ((POC, "C"), (PON, "N"), (POP, "P")):
        for g, n_state in enumerate(group):
            if (n_state, 2) not in st.sed:
                continue
            dep = deposition(model, n_state, state_vars, env) / h2
            minrl = _mineralization(model, n_state, st.get(n_state, 2), temp)
            burial = w2 / h2 * st.get(n_state, 2)
            pred = 0.0
            if g < 2:
                om = pred_om[g]
                if key == "C":
                    pred = om / DETR_OM_2_OC
                elif key == "N":
                    pred = om * (remin["n_lab"] if g == 0 else remin["n_refr"])
                else:
                    pred = om * (remin["p_lab"] if g == 0 else remin["p_refr"])
                pred *= seg / vol2
            put(n_state, 2, dep - minrl - burial - pred)
            track[f"{key}_dep"] = track.get(f"{key}_dep", 0.0) + dep * h2 * 1e3

    def min_sum(group):
        return sum(_mineralization(model, n, st.get(n, 2), temp) for n in group)

    # Ammonia.
    nh4_1, nh4_2 = st.get(AMMONIA, 1), st.get(AMMONIA, 2)
    fda1 = 1.0 / (1.0 + m1 * model.p("KdNH3"))
    fda2 = 1.0 / (1.0 + m2 * model.p("KdNH3"))
    fpa1, fpa2 = 1.0 - fda1, 1.0 - fda2
    if exp:
        c1, c2x, c0 = l1m["nh4"], frz["nh4_2"], frz["nh3_0"]
    else:
        c1, c2x, c0 = nh4_1, nh4_2, st.water_value("ammonia")
    nh3_flux = s1 * (fda1 * c1 - c0) / h1
    if exp:
        nitr = l1m["knit"] * c1
    else:
        k2nh4 = nitr_rate(model, nh4_1, o2, temp)
        nitr = k2nh4 / s * nh4_1 / h1
    if not steady:
        put(AMMONIA, 1, -nitr - w2 / h1 * c1 - nh3_flux
            - flux_to_anaerobic(fda1, fpa1, fda2, fpa2, c1, c2x, 1))
    f2a = flux_to_anaerobic(fda1, fpa1, fda2, fpa2, c1, c2x, 2) + w2 * c1 / h2
    put(AMMONIA, 2, min_sum(PON) - w2 * nh4_2 / h2 + f2a)
    put_water("ammonia", nh3_flux * vol1 / seg)
    track["NH3_flux"] = nh3_flux * h1 * 1e3

    # Nitrate.
    no3_1, no3_2 = st.get(NITRATE, 1), st.get(NITRATE, 2)
    if exp:
        c1, c2x, c0 = l1m["no3"], frz["no3_2"], frz["no3_0"]
    else:
        c1, c2x, c0 = no3_1, no3_2, st.water_value("nitrate")
    no3_flux = s1 * (c1 - c0) / h1
    f_anaer = -kl12 * (c2x - c1)
    if not steady:
        denitr1 = (frz["k2denit1"] if exp else denit_rate(model, 1, temp)) / s1 * c1 / h1
        put(NITRATE, 1, nitr - denitr1 - w2 / h1 * c1 - no3_flux - f_anaer / h1)
        if exp:
            model.l1_denitr_g_d = denitr1 * vol1
    denitr2 = denit_rate(model, 2, temp) * no3_2 / h2
    put(NITRATE, 2, -denitr2 - w2 * no3_2 / h2 + f_anaer / h2 + w2 * c1 / h2)
    put_water("nitrate", no3_flux * vol1 / seg)
    track["NO3_flux"] = no3_flux * h1 * 1e3

    # Phosphate.
    po4_1, po4_2 = st.get(PHOSPHATE, 1), st.get(PHOSPHATE, 2)
    fd1 = frz["fd1"] if exp else fdp1(model, o2)
    fd2 = 1.0 / (1.0 + m2 * model.p("KdPO42"))
    fp1, fp2 = 1.0 - fd1, 1.0 - fd2
    if exp:
        c1, c2x, c0 = l1m["po4"], frz["po4_2"], frz["po4_0"]
    else:
        c1, c2x, c0 = po4_1, po4_2, st.water_value("phosphorus")
    po4_flux = s1 * (fd1 * c1 - c0) / h1
    if not steady:
        put(PHOSPHATE, 1, -w2 / h1 * c1 - po4_flux
            - flux_to_anaerobic(fd1, fp1, fd2, fp2, c1, c2x, 1))
    f2a = flux_to_anaerobic(fd1, fp1, fd2, fp2, c1, c2x, 2) + w2 * c1 / h2
    put(PHOSPHATE, 2, min_sum(POP) - w2 * po4_2 / h2 + f2a)
    put_water("phosphorus", po4_flux * vol1 / seg)
    track["PO4_flux"] = po4_flux * h1 * 1e3

    # Methane: TMethane.Derivative sets Flux2Wat := Dia_Flux - CSOD and
    # Oxid := CSOD, so its db = (Dia_Flux - Flux2Wat - Oxid)/H2 is 0 and
    # the state stays at its initial value (Onondaga's L2 Methane is 0.1 all
    # run). Sulfide is inactive in freshwater (TSulfide_Sediment exits).

    # Silica.
    o2crit = model.p("O2critSi")
    kdsi1 = model.p("KDSi2") * (model.p("DKDSi1") if o2 > o2crit
                                  else model.p("DKDSi1") ** (o2 / o2crit))
    fdsi1 = frz["fdsi1"] if exp else 1.0 / (1.0 + m1 * kdsi1)
    fdsi2 = 1.0 / (1.0 + m2 * model.p("KDSi2"))
    fpsi1, fpsi2 = 1.0 - fdsi1, 1.0 - fdsi2
    si_1, si_2 = st.get(SILICA, 1), st.get(SILICA, 2)
    psi = st.get(AVAIL_SILICA, 2)
    diss = (model.p("ksi") * model.p("ThtaSi") ** (temp - 20.0) * psi / (psi + model.p("KMPSi"))
            * (model.p("SiSat") - fdsi2 * si_2)) if psi + model.p("KMPSi") else 0.0
    if (AVAIL_SILICA, 2) in st.sed:
        dep = deposition(model, AVAIL_SILICA, state_vars, env) / h2
        put(AVAIL_SILICA, 2, dep - diss - w2 / h2 * psi)
    c1, c2x = (l1m["si"], frz["si_2"]) if exp else (si_1, si_2)
    if not steady:
        si_flux = s1 * (fdsi1 * c1 - 0.0) / h1
        put(SILICA, 1, -w2 / h1 * c1 - si_flux
            - flux_to_anaerobic(fdsi1, fpsi1, fdsi2, fpsi2, c1, c2x, 1))
    f2a = flux_to_anaerobic(fdsi1, fpsi1, fdsi2, fpsi2, c1, c2x, 2) + w2 * c1 / h2
    put(SILICA, 2, diss - w2 * si_2 / h2 + f2a)

    # Oxygen: SOD over the bed under this segment (TO2Obj.Derivative).
    put_water("oxygen", -model.sod * (vol2 / h2) / seg)
    track["SOD"] = model.sod
    model.last = track
    return rates


def output_values(model: DiagenesisModel) -> Dict[str, float]:
    """The flux columns of Windows' output: SOD (g O2/m2/d), deposition
    and water fluxes (mg/m2/d, Diag_Track)."""
    last = model.last or {}
    return {
        "SOD": max(model.sod, 0.0),
        "POC Deposition": last.get("C_dep", 0.0),
        "PON Deposition": last.get("N_dep", 0.0),
        "POP Deposition": last.get("P_dep", 0.0),
        "Ammonia Diag. Flux": last.get("NH3_flux", 0.0),
        "Nitrate Diag. Flux": last.get("NO3_flux", 0.0),
        "P Diag. Flux": last.get("PO4_flux", 0.0),
        DENITR_L1_COLUMN: model.denitr_l1.kg,
    }


def accept_step(model: DiagenesisModel, h: float) -> None:
    """After an accepted step of ``h`` days: add its layer-1
    denitrification (the rate of the step's CalculateSOD) in kg."""
    model.denitr_l1.kg += model.denitr_l1_rate * model.denitr_l1_area * h * 1e-3


# Bound once, not per call (packet P1.2, item 3); at the end of the module so
# that circular imports resolve whichever module is loaded first.
from . import classify as _classify  # noqa: E402
from . import detrital_formation as _df  # noqa: E402
from . import nutrient_cycling as _nc  # noqa: E402
from . import state as _state  # noqa: E402
from . import modes as _modes  # noqa: E402
