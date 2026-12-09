# aquatox/biometrics.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Biological metrics, promotion and emergence, manual 4.3/4.6/4.7 (packet
D7): trophic level, trophic state indices, ecosystem bioenergetic sums, the
Steinhaus similarity index, and promotion/insect emergence (eq. 137-141,
140b).

Every function here except ``insect_emergence`` (see below) is a pure
*reporting* calculation: derived from already-computed state, feeding
nothing back into any ``rate()``. That matches the manual's own framing --
4.6/4.7 are output-side "ecological indicators," not dynamics -- and this
project's existing precedent (``aquatox.algae_losses.chlorophyll_a``, also
D2, is exactly this kind of reporting function). None of these are wired
into ``regression.py``'s/``main.py``'s CSV snapshot pipeline; that is a
separate integration task (extending what columns get exported), not this
packet's job.

**Checked against real scenario data, not guessed (CLAUDE.md 5.25):**
`Guild_Taxa` is a functional feeding-guild label ("Susp Feeder", "Game
Fish", ...), not a taxonomic order, and `BenthicDesignation` -- the field
the manual's own text says selects "the appropriate 'Benthic metric
designation' category" for %EPT/%chironomids/%oligochaetes/%Corbicula/
%Eunotia/%cyanobacteria -- is the **empty string in every single
AnimalRecord in all six bundled scenarios**. Computing those metrics would
mean guessing taxonomic identity from organism names (fragile string
matching, not a real field), which rule 1 forbids; not implemented.

The oyster size-class model (4.4, Veliger/Spat/Seed/Sack) and the
aquatic-dependent-vertebrate bioaccumulation endpoint (4.5, eq. 139-140,
needs chapter 8's chemical tracking) are both out of scope: no bundled
scenario has any oyster-type organism, and no toxicant chapter exists yet
in this project.
"""
from __future__ import annotations

import math
from typing import Iterable, Tuple

# ---------------------------------------------------------------------------
# Promotion and emergence, eq. (137)-(138)
# ---------------------------------------------------------------------------
# Promotion between size classes (fish, oysters) stays within the system --
# it needs a real link to the next class's own state variable, which no
# bundled scenario's raw export names (CLAUDE.md 5.25, same finding as
# GameteLoss/Recruit) -- not wired. Insect *emergence* specifically is
# different: the manual is explicit it is a genuine loss "from the system"
# (the insects fly away), needing no destination compartment -- wired for
# Benthic Insect animals in aquatox.animals.animal_net_rate.

KPRO_DEFAULT = 0.5  # manual's own fixed constant, eq. (137) -- not a scenario field (checked)


def promotion_rate(
    consumption: float,
    defecation: float,
    respiration: float,
    excretion: float,
    gamete_loss: float,
    k_pro: float = KPRO_DEFAULT,
) -> float:
    """Promotion (eq. 137): a fraction of net growth (Consumption minus
    every loss term except Mortality and Migration) promoted to the next
    size class, or -- for insects -- emerged from the system."""
    growth = consumption - defecation - respiration - excretion - gamete_loss
    return k_pro * growth


def insect_emergence(temperature: float, t_opt: float, promotion: float) -> float:
    """EmergeInsect (eq. 138): synchronous emergence, cued to temperature,
    at double the ordinary promotion rate -- 0.0 outside the cue window or
    when growth (and so Promotion) is not positive (the manual: "if...the
    growth rate of the organism is zero or below zero, emergence...does
    not occur")."""
    if promotion <= 0.0:
        return 0.0
    if not ((0.8 * t_opt) < temperature < (t_opt - 1.0)):
        return 0.0
    return 2.0 * promotion


# ---------------------------------------------------------------------------
# Trophic level, eq. (140b)
# ---------------------------------------------------------------------------

def trophic_level(prey_trophic_levels_and_fractions: Iterable[Tuple[float, float]], default: float = 2.0) -> float:
    """TL_Predator (eq. 140b): algae and organic matter are trophic level
    1.0 by definition; a heterotroph not feeding in a given step is
    assigned trophic level 2.0 (the manual's own stated default), not 0."""
    terms = list(prey_trophic_levels_and_fractions)
    if not terms:
        return default
    return sum((tl_prey + 1.0) * frac_prey for tl_prey, frac_prey in terms)


# ---------------------------------------------------------------------------
# Trophic state indices, manual 4.7 (unnumbered equations)
# ---------------------------------------------------------------------------

def tsi_secchi_depth(secchi_m: float) -> float:
    """TSI(SD): lognormal-transformed Secchi depth (Gibson et al., 2000)."""
    return 60.0 - 14.41 * math.log(secchi_m)


def tsi_chlorophyll(chl_a_ug_l: float) -> float:
    """TSI(CHL)."""
    return 9.81 * math.log(chl_a_ug_l) + 30.6


def tsi_total_phosphorus(tp_mg_l: float) -> float:
    """TSI(TP)."""
    return 14.42 * math.log(tp_mg_l) + 4.15


def tsi_total_nitrogen(tn_mg_l: float) -> float:
    """TSI(TN)."""
    return 54.45 + 14.43 * math.log(tn_mg_l)


# ---------------------------------------------------------------------------
# Biomass category sums, manual 4.7
# ---------------------------------------------------------------------------

def biomass_by_category(animal_type_and_biomass: Iterable[Tuple[str, float]]) -> dict:
    """Pelagic Invt./Benthic Invt./Fish Biomass: simple sums by
    ``Animal_Type`` (already real, parsed data -- no taxonomic guessing
    needed for these three, unlike %EPT etc.)."""
    totals = {"Pelagic Invt. Biomass": 0.0, "Benthic Invt. Biomass": 0.0, "Fish Biomass": 0.0}
    for animal_type, biomass in animal_type_and_biomass:
        kind = (animal_type or "").strip().lower()
        if kind == "plankton invert":
            totals["Pelagic Invt. Biomass"] += biomass
        elif kind in ("benthic invert.", "benthic insect"):
            totals["Benthic Invt. Biomass"] += biomass
        elif kind == "fish":
            totals["Fish Biomass"] += biomass
    return totals


# ---------------------------------------------------------------------------
# Ecosystem bioenergetic metrics, manual 4.7
# ---------------------------------------------------------------------------

def gross_primary_productivity(plant_photosynthesis: Iterable[float]) -> float:
    """GPP: whole-ecosystem sum of every plant's own Photosynthesis (eq.
    36/86)."""
    return sum(plant_photosynthesis)


def community_respiration(plant_respiration: Iterable[float], animal_respiration: Iterable[float]) -> float:
    """R: whole-ecosystem sum of every plant's and animal's own
    Respiration."""
    return sum(plant_respiration) + sum(animal_respiration)


def net_primary_productivity(gpp: float, plant_dark_respiration: Iterable[float]) -> float:
    """NPP: GPP minus dark respiration only (not community respiration --
    the manual is explicit: "GPP minus dark respiration")."""
    return gpp - sum(plant_dark_respiration)


def production_to_respiration_ratio(gpp: float, community_resp: float) -> float:
    """P/R."""
    if community_resp == 0:
        return math.inf if gpp > 0 else 0.0
    return gpp / community_resp


def turnover_time(gpp: float, biomass: float) -> float:
    """Turnover time (P/B), d: biomass divided by GPP, not the reverse --
    the manual's own "ratio of GPP to biomass" wording is imprecise (a
    productivity-to-biomass ratio has units of 1/d, not d); biomass/GPP is
    what actually has units of days, matching "Turnover time... in days"."""
    if gpp == 0:
        return math.inf if biomass > 0 else 0.0
    return biomass / gpp


# ---------------------------------------------------------------------------
# Steinhaus similarity index, eq. (141)
# ---------------------------------------------------------------------------

def steinhaus_similarity(control: Iterable[float], perturbed: Iterable[float]) -> float:
    """S (eq. 141): 1.0 for identical biomass in both runs, 0.0 for
    complete dissimilarity. ``control``/``perturbed`` are paired per-species
    biomass sequences, same order, same length."""
    control = list(control)
    perturbed = list(perturbed)
    numerator = 2.0 * sum(min(c, p) for c, p in zip(control, perturbed))
    denominator = sum(c + p for c, p in zip(control, perturbed))
    if denominator == 0:
        return 1.0  # both runs have zero biomass everywhere: identical, not undefined
    return numerator / denominator
