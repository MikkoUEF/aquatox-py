# aquatox/classify.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: Diagenesis_Calcs.pas, global.pas, Sediment.inc, State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
"""Structural classification of scenario state variables.

The scenario file identifies every state variable structurally, and that is
what this module uses. Each variable sits inside a ``TCollection`` that
carries an ``ObjID``, wrapped in a Pascal class name, and the
``TStateVariable`` block itself carries an ``SVType``::

    "TStates": {
      "TCollection": {
       "Count": 35
       "ObjID": 1020
       "TOrganism": {
        "TStateVariable": {
         "PName^": "Total Ammonia as N"
         "SVType": 0

So ``(wrapper, ObjID, SVType)`` determines the type. The previous approach
guessed from the display name -- ``_looks_like_plant``, ``"oxygen" in name``
-- which fails for every variable the GUI leaves as "Undisplayed".

The table below was derived by enumerating all ``(wrapper, ObjID, SVType)``
combinations across the six scenario files in this repository, not from
documentation, and it corrects two errors in the earlier draft mapping: 1025
is refractory *sediment detritus* (not phosphorus) and 1028 is a toxicant
carrier compartment (not detritus).

``SVType`` explains the "Undisplayed" variables: a ``TToxics`` collection
holds one state variable per carrier compartment per chemical slot, and slots
that the scenario does not use are written out with the name "Undisplayed".
They are real state variables, not a parsing failure.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# Semantic kinds this module can assign.
KIND_ANIMAL = "animal"
KIND_PLANT = "plant"
KIND_MACROPHYTE = "macrophyte"
KIND_AMMONIA = "ammonia"
KIND_NITRATE = "nitrate"
KIND_PHOSPHORUS = "phosphorus"
KIND_OXYGEN = "oxygen"
KIND_CO2 = "co2"
KIND_DETRITUS = "detritus"
KIND_TOXICANT = "toxicant"
KIND_DRIVER = "driver"          # environmental forcing held as a state variable
KIND_VOLUME = "volume"          # handled by Environment, not integrated
KIND_SOLIDS = "solids"          # inorganic suspended solids
KIND_SEDIMENT = "sediment"      # sediment bed compartment
KIND_DIAGENESIS = "diagenesis"  # sediment diagenesis state (ObjID 1062-1070)
KIND_SUSP_SEDIMENT = "susp_sediment"  # suspended cohesives/non-cohesives (ObjID 1061)
KIND_PORE_WATER = "pore_water"  # sediment-layer pore water (ObjID 1048)
KIND_DOM_PORE = "dom_pore"      # DOM in pore water (ObjID 1049)
KIND_UNKNOWN = "unknown"


@dataclass(frozen=True)
class StateStructure:
    """Structural identity of a state variable as written in the file."""

    wrapper: Optional[str]      # Pascal wrapper class, e.g. "TOrganism"
    obj_id: Optional[int]       # ObjID of the enclosing TCollection
    sv_type: Optional[int]      # SVType inside the TStateVariable block
    n_state: Optional[int] = None
    layer: Optional[int] = None
    kind: str = KIND_UNKNOWN
    detritus_type: Optional[str] = None   # "labile" | "refractory"
    detritus_layer: Optional[str] = None  # "water" | "sediment" | "buried"
    detritus_phase: Optional[str] = None  # "dissolved" | "particulate" (water only)
    driver: Optional[str] = None          # "temperature"|"wind"|"light"|"ph"

    @property
    def is_integrated(self) -> bool:
        """Whether this variable belongs in the ODE system.

        Environmental drivers and the water volume are imposed rather than
        integrated: the volume is the Environment's own water balance, and the
        drivers are read from their series each reporting step.
        """
        return self.kind not in (KIND_DRIVER, KIND_VOLUME)


# (wrapper, obj_id) -> kind, plus detritus/driver detail where it applies.
# Verified against LakePyhajarviFinland, Lake George NY, Lake Jesup FL,
# Lake Ontario PCBs, Onondaga Lake NY Sed Diagenesis and Skensved Denmark TCE.
_ORGANISM_BY_OBJID = {
    1001: (KIND_ANIMAL, {}),
    1002: (KIND_PLANT, {}),
    1017: (KIND_MACROPHYTE, {}),
    1019: (KIND_PHOSPHORUS, {}),          # "Total Soluble P"
    1020: (KIND_AMMONIA, {}),             # "Total Ammonia as N"
    1021: (KIND_NITRATE, {}),             # "Nitrate as N"
    1023: (KIND_DETRITUS, {"detritus_type": "labile", "detritus_layer": "sediment"}),
    1025: (KIND_DETRITUS, {"detritus_type": "refractory", "detritus_layer": "sediment"}),
    1026: (KIND_CO2, {}),
    1027: (KIND_OXYGEN, {}),
    # The four water-column detritus compartments, from AQUATOX's own source
    # (State.inc ObjectID methods; nState 53-56 in global.pas's AllVariables).
    # 1040 carries the user's "Susp. and dissolved detritus" input record;
    # the other three are written "Undisplayed". CLAUDE.md 5.48.
    1040: (KIND_DETRITUS, {"detritus_type": "refractory", "detritus_layer": "water", "detritus_phase": "dissolved"}),
    1041: (KIND_DETRITUS, {"detritus_type": "labile", "detritus_layer": "water", "detritus_phase": "dissolved"}),
    1024: (KIND_DETRITUS, {"detritus_type": "refractory", "detritus_layer": "water", "detritus_phase": "particulate"}),
    1022: (KIND_DETRITUS, {"detritus_type": "labile", "detritus_layer": "water", "detritus_phase": "particulate"}),
}

# AQUATOX's short state names (global.pas StateText) for the three water
# detritus compartments the file writes as "Undisplayed". They are also the
# Windows reference's column names.
WATER_DETRITUS_NAMES = {1041: "L detr diss", 1024: "R detr part", 1022: "L detr part"}


def display_name(wrapper: Optional[str], obj_id: Optional[int], name: str,
                 n_state: Optional[int] = None, layer: Optional[int] = None) -> str:
    """The file's name, except for the "Undisplayed" water detritus
    compartments and diagenesis states, which get AQUATOX's own short names
    (the diagenesis ones with their layer, as Windows reports them:
    ``L2 POC_G1``)."""
    if wrapper == "TOrganism" and name == "Undisplayed" and obj_id in WATER_DETRITUS_NAMES:
        return WATER_DETRITUS_NAMES[obj_id]
    if obj_id in _DIAGENESIS_OBJIDS and n_state is not None and layer:
        from .diagenesis import state_name
        return state_name(n_state, layer)
    if n_state is not None and (
        obj_id in _SED_LAYER_OBJIDS or (wrapper == "TBottomSediment" and layer)
    ):
        from .sediment_layers import state_name as _sed_name
        return _sed_name(n_state, layer or 0)
    return name


#: Suspended sediment (1061), pore water (1048), DOM in pore water (1049);
#: Sediment.inc ObjectID methods. CLAUDE.md 5.62.
_SED_LAYER_OBJIDS = frozenset({1061, 1048, 1049})


#: TNH4_Sediment..TSilica_Sediment (Diagenesis_Calcs.pas ObjectID).
_DIAGENESIS_OBJIDS = frozenset(range(1062, 1071))

_DRIVER_BY_OBJID = {
    1013: "temperature",
    1014: "wind",
    1015: "light",
    1034: "ph",
}

# TToxics collections: 1006 is the dissolved organic toxicant itself; the
# others are the same chemical sorbed to, or accumulated in, a carrier
# compartment, one state variable per carrier per chemical slot.
_TOXICANT_CARRIER_OBJIDS = {1009, 1028, 1029, 1038, 1050, 1051, 1052, 1053}


def classify(
    wrapper: Optional[str],
    obj_id: Optional[int],
    sv_type: Optional[int],
    name: str = "",
    n_state: Optional[int] = None,
    layer: Optional[int] = None,
) -> StateStructure:
    """Determine a state variable's structural identity.

    ``name`` is used only to refine detritus labile/refractory when the ObjID
    does not already settle it; it is never used to decide the kind.
    """
    extra: dict = {}
    kind = KIND_UNKNOWN
    driver = None

    if wrapper == "TVolume" or obj_id == 1039:
        kind = KIND_VOLUME
    elif wrapper == "TToxics":
        kind = KIND_TOXICANT
    elif wrapper == "TSandSiltClay" or obj_id == 1036:
        kind = KIND_SOLIDS
    elif wrapper == "TBottomSediment":
        kind = KIND_SEDIMENT
    elif wrapper == "TLight" or obj_id in _DRIVER_BY_OBJID:
        kind = KIND_DRIVER
        driver = _DRIVER_BY_OBJID.get(obj_id)
    elif wrapper == "TphObj":
        kind = KIND_DRIVER
        driver = "ph"
    elif obj_id in _DIAGENESIS_OBJIDS and layer:
        kind = KIND_DIAGENESIS
    elif obj_id == 1061 and not layer:
        kind = KIND_SUSP_SEDIMENT
    elif obj_id == 1048 and layer:
        kind = KIND_PORE_WATER
    elif obj_id == 1049 and layer:
        kind = KIND_DOM_PORE
    elif obj_id == 1037:
        kind = KIND_DETRITUS
        extra = {"detritus_type": _detritus_type_from_name(name), "detritus_layer": "buried"}
    elif wrapper == "TOrganism" and obj_id in _ORGANISM_BY_OBJID:
        kind, extra = _ORGANISM_BY_OBJID[obj_id]
        extra = dict(extra)

    if kind == KIND_DETRITUS and not extra.get("detritus_type"):
        extra["detritus_type"] = _detritus_type_from_name(name)

    return StateStructure(
        wrapper=wrapper,
        obj_id=obj_id,
        sv_type=sv_type,
        n_state=n_state,
        layer=layer,
        kind=kind,
        detritus_type=extra.get("detritus_type"),
        detritus_layer=extra.get("detritus_layer"),
        detritus_phase=extra.get("detritus_phase"),
        driver=driver,
    )


def _detritus_type_from_name(name: str) -> str:
    """"Refrac. sed. detritus" and "BuriedRefrDetr" both need to match, so
    this checks for "refr", not the longer "refrac" that missed the
    abbreviated buried-compartment names (verified against all six bundled
    scenarios' detritus names, not just one)."""
    return "refractory" if "refr" in (name or "").lower() else "labile"


def is_toxicant_carrier(structure: StateStructure) -> bool:
    """True when this is a toxicant held in a carrier compartment."""
    return structure.kind == KIND_TOXICANT and structure.obj_id in _TOXICANT_CARRIER_OBJIDS
