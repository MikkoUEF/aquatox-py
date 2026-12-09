# aquatox/core.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: animal.inc, global.pas, loading.inc, Numerical.inc, reminerl.inc, State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import bisect
import math

from .typing_ext import Date
from . import classify as _classify
from . import ice as _ice
from . import light as _light
from . import hypolimnion as _hypolimnion
from . import morphometry as _morphometry

#: ``Environment._day``'s last argument and answer.
_DAY_LAST: list = [None, None]


def day_number(t: Date) -> float:
    """``t`` as a fractional day count (date ordinal plus the time of
    day), Windows' TPresent arithmetic for step histories."""
    midnight = datetime(t.year, t.month, t.day)
    return t.toordinal() + (t - midnight).total_seconds() / 86400.0

DEFAULT_WIND_CYCLE_DAYS = 365
DEFAULT_WIND_EPOCH_ORDINAL = datetime(2000, 1, 1).toordinal()
DEFAULT_WIND_TERMS: list[tuple[int, float, float]] = [
    (1, 0.83408, 0.87256),
    (2, 0.4245, -0.2871),
    (4, -0.2158, -0.6634),
    (8, -0.0264, -0.2766),
    (16, 0.0236, -0.3492),
    (32, -0.442, 0.89),
    (64, -1.4385, 0.634),
    (128, 0.0935, -1.06),
    (200, -0.564, -0.291),
    (300, -0.6484, 0.6162),
    (6, 0.1083, 0.4047),
    (3, 0.0268, -0.1209),
]

# ---------------------------
# Environment (per UML)
# ---------------------------
@dataclass
class Environment:
    volume: float                 # m^3     <<initial lake volume>>
    area: float                   # m^2     <<surface area>>
    depth_mean: float             # m
    depth_max: float              # m
    inflow_series: Dict[Date, float]   # m^3/day
    outflow_series: Dict[Date, float]  # m^3/day
    temp_epi_series: Dict[Date, float] = field(default_factory=dict)
    temp_hypo_series: Dict[Date, float] = field(default_factory=dict)
    temp_epi_constant: float | None = None
    temp_hypo_constant: float | None = None
    temp_epi_mean: float | None = None
    temp_epi_range: float | None = None
    temp_hypo_mean: float | None = None
    temp_hypo_range: float | None = None
    temp_forcing_mode: str = "series"  # series | series_interpolate | mean_range | constant
    wind_series: Dict[Date, float] = field(default_factory=dict)
    wind_constant: float | None = None
    wind_mean: float | None = None
    wind_forcing_mode: str = "constant"  # constant | default_series | time_varying
    light_series: Dict[Date, float] = field(default_factory=dict)
    light_constant: float | None = None
    light_mean: float | None = None
    light_range: float | None = None
    light_forcing_mode: str = "constant"  # constant | mean_range | time_varying
    ph_series: Dict[Date, float] = field(default_factory=dict)
    ph_constant: float | None = None
    ph_forcing_mode: str = "constant"  # constant | time_varying | calculated
    # TpHObj.Alkalinity, ueq/L: the "calculated" pH (CLAUDE.md 5.63).
    alkalinity: float | None = None
    tss_series: Dict[Date, float] = field(default_factory=dict)
    tss_constant: float | None = None
    tss_initial: float | None = None
    # TSandSiltClay.TSS_Solids: the TSS series includes phytoplankton and
    # suspended detritus, subtracted for InorgSedConc (CLAUDE.md 5.64).
    tss_solids: bool = False
    # MultLdg of each driver's loading record ("Temperature", "HypoTemp",
    # "Wind Loading", "Light", "pH", "TSS"); every Windows driver
    # CalculateLoad multiplies its value by it (CLAUDE.md 5.57).
    driver_mult: Dict[str, float] = field(default_factory=dict)
    tss_forcing_mode: str = "none"  # none | constant | time_varying
    inorganic_solids_mode: str = "none"  # none | tss | sand_silt_clay
    # Water balance, manual section 3.1, Table 3. "dynamic" integrates the
    # given InflowLoad and DischargeLoad series; "constant" derives discharge
    # from inflow so the volume never changes; "known_values" derives
    # discharge from a target volume series (known_volume_series) so the
    # state tracks it. Manning's stream-volume method is not implemented:
    # none of the bundled scenarios carry the required channel geometry
    # (CLength/Width/Slope), so it would be untestable dead code.
    volume_method: str = "dynamic"
    known_volume_series: Dict[Date, float] = field(default_factory=dict)
    # Manning's method (TVolume.Manning_Volume, TStates.ManningCoeff): the
    # stream's SiteLength (km), Channel_Slope and Manning coefficient.
    site_length_km: float | None = None
    channel_slope: float | None = None
    manning_coeff: float = 0.04
    # TSiteType (global.pas): Pond 0, Stream 1, Reservr1D 2, Lake 3,
    # Enclosure 4, Estuary 5, TribInput 6.
    site_type: int = 3
    # TVolume.StratAutomatically and StratDates (1 = stratify, 0 = overturn
    # on that date, yearly); a multi-layer sediment model switches dynamic
    # stratification off (TStates.Check_Stratification). CLAUDE.md 5.59.
    strat_automatically: bool = True
    strat_dates: Dict[Date, float] = field(default_factory=dict)
    sed_model_included: bool = False
    # The Water Volume state variable, so flows read its trial value inside
    # a Runge-Kutta stage (set by Simulation).
    volume_sv: object = field(default=None, repr=False)
    # The sediment diagenesis model (aquatox.diagenesis.DiagenesisModel)
    # when the study carries it; CLAUDE.md 5.61.
    diagenesis: object = None
    # The multi-layer sediment model (aquatox.sediment_layers), CLAUDE.md 5.62.
    sed_layers: object = None
    evap_m3_per_day: float = 0.0  # manual eq. (4); constant term only
    # TVolume.DynEvap, m3/d, when the file sets UseConstEvap FALSE
    # (lake A); see evaporation(). CLAUDE.md 5.67.
    evap_series: Dict[Date, float] = field(default_factory=dict)
    # Linked mode (CLAUDE.md 5.86): the water flows of the links into and
    # out of this segment (Calculate_Linked_Inflow, CalculateLinkedDischarge).
    link_inflows: List[Dict[Date, float]] = field(default_factory=list)
    # Each state's Washout of the current derivative evaluation, g/m3/d
    # (TStateVariable.Washout and its overrides), by name: what a linked
    # segment hands downstream (CLAUDE.md 5.86).
    washout: Dict[str, float] = field(default_factory=dict, repr=False)
    link_outflows: List[Dict[Date, float]] = field(default_factory=list)
    # m^3/day; manual eq. (70)'s sinking-turbulence impedance. The file's
    # own "MeanDischarge" is only a starting value: Windows recomputes it
    # during the run (Environment.recompute_mean_discharge, CLAUDE.md 5.45).
    mean_discharge: float = 0.0
    # Eq. (41)'s extinction coefficients as the site record writes them
    # (ECoeffWater, ECoeffSED, ECoeffDOM, ECoeffPOM); None falls back to
    # Table 7's defaults in aquatox.algae. CLAUDE.md 5.46.
    water_extinction: Optional[float] = None
    ecoeff_sed: Optional[float] = None
    ecoeff_dom: Optional[float] = None
    ecoeff_pom: Optional[float] = None
    # Bathymetric approximations, manual 3.1 eq. (9)-(13). shape_parameter is
    # read from the file's own P_Shape rather than recomputed from eq. (9):
    # it matches to 1e-9 in all six bundled scenarios (see
    # aquatox/morphometry.py), and the file is authoritative when it agrees.
    shape_parameter: float | None = None
    # Min_Vol_Frac: below this fraction of its initial volume a segment's
    # water is "zero" and only the volume changes (WaterVolZero; 5.86).
    min_vol_frac: float = 0.0
    water_vol_zero: bool = field(default=False, repr=False)
    use_bathymetry: bool = True
    encl_wall_area: float = 0.0
    # Habitat disaggregation, manual 3.1 eq. (14): riffle/run/pool percentage
    # of a stream site. 0/0/100 (all run) for the five bundled lakes, which
    # do not carry riffle or pool habitat.
    pct_riffle: float = 0.0
    pct_run: float = 100.0
    pct_pool: float = 0.0
    # Stratification, manual 3.4. max_zmix is eq. (18)'s thermocline depth
    # from fetch (SiteLength), computed once at load time. is_stratified is
    # live simulation state, not a per-scenario constant: it is the
    # onset/overturn hysteresis flag Simulation.run maintains across
    # reporting steps -- see Environment.update_stratification.
    max_zmix: float | None = None
    # TStates.MaxEpiThick: the user's Z_Thermocline loading when entered
    # (a LoadingRecord; Onondaga, Lake Ontario), else Hanna's fetch
    # formula (max_zmix_fetch). Simulation.run sets max_zmix from it every
    # day (update_max_epi_thick). CLAUDE.md 5.77.
    max_zmix_fetch: float | None = None
    z_thermocline: object = field(default=None, repr=False)
    is_stratified: bool = False
    # Adaptive light (eq. 49-51), CLAUDE.md 5.47: the last few days' daily
    # light (after ice cover), keyed by date ordinal, and MaxDailyLight for
    # the year from the start of the run -- both live run state that
    # Simulation.run maintains.
    daily_light_history: Dict[int, float] = field(default_factory=dict)
    max_daily_light: float | None = None
    # TStates.PSedConcs (State.inc :3432 UpdateSedConcs): InorgSedConc after
    # every accepted step, newest first, (day number, mg/L), kept 61 days;
    # and InorgSed60Day's once-a-day cache. Simulation.run maintains both.
    inorg_sed_history: List[Tuple[float, float]] = field(default_factory=list)
    inorg_sed_60day_cache: Tuple[int, float] | None = None
    #: Environment quantities of the current rate evaluation, keyed by the
    #: call's arguments (packet P1.2): set to {} by the solver's
    #: ``segment_rates`` and back to None after it, so a value is reused
    #: only while the states are those of one evaluation. None outside.
    eval_cache: Optional[dict] = field(default=None, repr=False, compare=False)
    #: "aquatox" (AQUATOX 3.2 as Windows runs it, the default) or
    #: "corrected" (nutrients conserved; packet H13, aquatox.modes).
    model_mode: str = "aquatox"
    #: Packet W1 (aquatox.ice): the ice source and under-ice options
    #: (None = Windows' temperature rule), and today's ice state from a
    #: dates/series source (None = not covered: temperature rule) with the
    #: series' light transmission. Simulation.run sets the last two daily.
    ice: Optional[object] = field(default=None, repr=False)
    ice_today: Optional[bool] = None
    ice_light_today: Optional[float] = None
    # TStates.PO2Concs: (day number, O2) after every accepted step, newest
    # first, four days kept (aquatox.low_oxygen). Each segment its own.
    o2_history: List[Tuple[float, float]] = field(default_factory=list, repr=False)
    # Temperature and light, manual 3.5-3.6. latitude drives Photoperiod
    # (eq. 27-28); canopy_fraction is eq. 26's Canopy, 0.0 (no shading) when
    # the file carries no Shade value, which the manual states is the
    # correct default for an unshaded site.
    latitude: float | None = None
    canopy_fraction: float = 0.0
    # Detritus colonization/decomposition, manual 5.1, from the scenario's
    # own ReminRecord block. decay_max_lab is DecayMax (eq. 160);
    # colonize_max is ColonizeMax (eq. 156) -- the file's DecayMax_Refr,
    # since refractory detritus's own "decay" rate is really its
    # colonization rate (it does not decompose directly). remin_t_opt is
    # eq. 157's TObs.
    decay_max_lab: float | None = None
    colonize_max: float | None = None
    remin_t_opt: float | None = None
    remin_t_max: float | None = None
    remin_ph_min: float | None = None
    remin_ph_max: float | None = None
    # Nitrogen, manual 5.2. k_denitri is KDenitri_Wat (CLAUDE.md 5.50; 5.17
    # summed it with KDenitri_Bot, which the source no longer uses).
    k_nitri: float | None = None
    k_denitri: float | None = None
    # KDenitri_Bot: read and writable (packet CAL1.1), not used by the model.
    k_denitri_bot: float | None = None
    # Variable stoichiometry, manual 5.4 Table 13: N and P content of
    # organic matter, per compartment (labile/refractory detritus). Used to
    # credit decomposition's and colonization's nutrient balance to
    # Ammonia/Phosphorus -- packet C3.
    n2org_lab: float | None = None
    p2org_lab: float | None = None
    n2org_refr: float | None = None
    p2org_refr: float | None = None
    # Dissolved detritus has its own ratios (N2OrgDissLab etc.); the lab/refr
    # pair above covers particulate and sedimented detritus. CLAUDE.md 5.48.
    # Remin O2Biomass, for the CBOD -> organic matter conversion of the
    # detrital input record (TAQTSite.Conv_CBOD5_to_OM).
    o2_biomass: float | None = None
    # Oxygen (CLAUDE.md 5.53): Remin O2N, site Altitude (m), UseCovar and
    # EnteredKReaer.
    o2n: float | None = None
    # TVolume.StratInflow / StratOutflow (FlowType: 0 FtEpi, 1 FtHyp,
    # 2 FtBoth): where inflow and discharge go while stratified.
    strat_inflow: int = 2
    strat_outflow: int = 2
    altitude: float = 0.0
    use_covar: bool = True
    entered_k_reaer: float = 0.0
    # Remin KSed (m/d): detritus sinking velocity, eq. (165).
    k_sed: float | None = None
    # Loss terms organisms record during one rate evaluation, for detrital
    # formation (aquatox.detrital_formation); reset by the solver.
    organism_losses: Dict[str, dict] = field(default_factory=dict)
    detrital_input: "DetritalInput | None" = None
    n2org_diss_lab: float | None = None
    p2org_diss_lab: float | None = None
    n2org_diss_refr: float | None = None
    p2org_diss_refr: float | None = None
    food_web: "FoodWeb | None" = None
    # Run control as written by the Windows GUI: simulation period, reporting
    # interval and solver settings. Populated by ScenarioIO.
    setup: "SetupRecord | None" = None
    # Two segments while stratified (TStates.Initiate_Stratification ..
    # Overturn, aquatox.hypolimnion; CLAUDE.md 5.72). ``split`` while the
    # hypolimnion segment exists; ``segment`` is the one this Environment
    # stands for (TStates.VSeg); ``other`` the other segment's Environment
    # and ``segment_states`` this segment's state variables.
    # ``init_mean_thick`` and ``onset_benthic_area`` are InitMeanThick and
    # the epilimnion's BenthicArea at onset (KCAP_in_g_m3).
    split: bool = False
    segment: str = "epi"
    other: "Environment | None" = field(default=None, repr=False, compare=False)
    segment_states: list | None = field(default=None, repr=False, compare=False)
    init_mean_thick: float | None = None
    onset_benthic_area: float | None = None
    # SinkToHypo / DetrSinkToHypo of this evaluation, g/m3 epilimnion/d,
    # by state name; filled by the epilimnion's rates, reset by the solver.
    sink_to_hypo: Dict[str, float] = field(default_factory=dict, repr=False, compare=False)
    # CalcVertDispersion of the day, m2/d (Simulation.run, while split).
    vert_dispersion: float = 0.0
    # Packet VD1: how it is computed (aquatox.modes.check_vertical_dispersion):
    # "aquatox" (Windows), "temperature" (eq. 19 always) or a constant, m2/d.
    vertical_dispersion_setting: object = "aquatox"
    # A linked study's stratified segment pair (aquatox.linked_strat): this
    # segment's side ("epi"/"hypo", TStates.VSeg), the partner segment's
    # Environment and state variables, the ThermLink(s), the step's time
    # (TPresent for ThermoclArea/WellMixed) and WellMixed's daily cache.
    link_vseg: Optional[str] = None
    link_partner: "Environment | None" = field(default=None, repr=False, compare=False)
    link_partner_states: list | None = field(default=None, repr=False, compare=False)
    therm_links: list = field(default_factory=list, repr=False, compare=False)
    link_time: Optional[datetime] = None
    well_mixed_day: object = field(default=None, repr=False, compare=False)
    well_mixed_value: bool = False

    # -- a linked stratified pair (aquatox.linked_strat) ----------------
    @property
    def linked_pair(self) -> bool:
        """Part of a linked stratified pair (TStates.Stratified in linked mode)."""
        return self.link_vseg is not None and self.link_partner is not None

    def well_mixed(self) -> bool:
        """TStates.WellMixed (State.inc :2609-2638): the mean of the
        ThermLink(s)' water flows above 30 % of the pair's volume
        (SegVolum[Epi] + SegVolum[Hyp]); evaluated once a day."""
        if not self.linked_pair or self.link_time is None:
            return False
        day = self.link_time.date()
        if self.well_mixed_day == day:
            return self.well_mixed_value
        total = self.volume + self.link_partner.volume
        value = False
        if total > 0:
            links = list(self.therm_links)[:2]
            flows = [self._get_series_value(lk.water_flow, self.link_time) for lk in links]
            flows += [0.0] * (2 - len(flows))
            from .linked_strat import WELL_MIXED_SHARE
            value = (flows[0] + flows[1]) / 2.0 > total * WELL_MIXED_SHARE
        self.well_mixed_day, self.well_mixed_value = day, value
        return value

    def max_epi_thick(self) -> float | None:
        """MaxEpiThick as the port uses it (the mixing depth, within ZMax)."""
        if self.max_zmix is None:
            return None
        return min(self.max_zmix, self.depth_max) if self.depth_max else self.max_zmix

    # -- segment quantities (TStates.SegVol, TVolume.DeltaVolume) --------
    def seg_volume(self) -> float:
        """SegVol: this segment's volume while split, else ``volume``."""
        if not self.split:
            return self.volume
        if self.segment == "epi":
            return self.epilimnion_volume()
        return self.hypolimnion_volume()

    def epi_benthic_fraction(self) -> float:
        """AreaFrac(MeanThick[Epilimnion], ZMax): the epilimnion's share of
        the bottom (EpiBenthicArea, EpiFrac of SurfaceArea/DiagenesisVol)."""
        if not self.area:
            return 1.0
        return self.area_fraction(self.epilimnion_volume() / self.area)

    def seg_surface_area(self) -> float:
        """TStates.SurfaceArea: SurfArea x EpiFrac (epilimnion) or x
        (1 - EpiFrac) (hypolimnion) while split with bathymetry."""
        if not self.split or not self.use_bathymetry:
            return self.area
        frac = self.epi_benthic_fraction()
        return self.area * (frac if self.segment == "epi" else 1.0 - frac)

    def seg_flow_share(self, flow_type: int) -> float:
        """This segment's share of inflow or discharge (StratInflow /
        StratOutflow: 0 FtEpi, 1 FtHyp, 2 FtBoth by volume)."""
        if not self.split:
            return 1.0
        if flow_type == 2:
            return self.seg_volume() / self.volume if self.volume > 0 else 0.0
        return 1.0 if (flow_type == 0) == (self.segment == "epi") else 0.0

    def seg_inflow(self, t: Date) -> float:
        """InflowH2O[VSeg]: the inflow carrying loadings into this segment.
        Linked, it is InflowH2O x OOSInflowFrac, the volume screen's own
        inflow: water from other segments brings their states as washin,
        not the loadings (TStateVariable.CalculateLoad)."""
        if self.linked:
            return max(self.get_inflow(t), 0.0)
        return self.effective_inflow(t) * self.seg_flow_share(self.strat_inflow)

    def seg_discharge(self, t: Date, dt: float) -> float:
        """Discharge[VSeg]: the discharge washing this segment out."""
        return self.get_true_discharge(t, dt) * self.seg_flow_share(self.strat_outflow)

    def drops_direct_nutrient_loads(self) -> bool:
        """A linked hypolimnion segment takes no point-source, nonpoint-source
        or direct-precipitation loads of nutrients, O2 and CO2
        (TRemineralize.CalculateLoad tests VSeg = Epilimnion with no linked
        exception, reminerl.inc :291), while detritus and suspended
        sediment loads reach it (reminerl.inc :99)."""
        return self.linked_pair and self.link_vseg == "hypo"

    def receives_direct_loads(self) -> bool:
        """Point-source, nonpoint-source and atmospheric loadings go to the
        epilimnion only while stratified (TDetritus/TRemineralize.
        CalculateLoad)."""
        return not self.split or self.segment == "epi"

    def depth_top(self) -> float:
        """TStates.DepthTop: MaxEpiThick in the hypolimnion, else 0; in a
        linked pair 0 in both while WellMixed (State.inc :2602-2607)."""
        if self.linked_pair:
            if self.link_vseg != "hypo" or self.well_mixed():
                return 0.0
            top = self.max_epi_thick()
            return top if top is not None else 0.0
        if self.split and self.segment == "hypo" and self.max_zmix is not None:
            return min(self.max_zmix, self.depth_max) if self.depth_max else self.max_zmix
        return 0.0

    def sink_to_hypo_fraction(self) -> float:
        """The share of the epilimnion's sinking that lands in the
        hypolimnion instead of the epilimnion's bottom (TPlant.Sedimentation,
        TSuspendedDetr.Sedimentation): 1 - AreaFrac(MaxEpiThick, ZMax).
        In a linked pair the epilimnion segment's, by its own bathymetry."""
        if self.linked_pair:
            if self.link_vseg != "epi":
                return 0.0
        elif not self.split or self.segment != "epi":
            return 0.0
        if not self.use_bathymetry:
            return self.thermocline_area() / self.area if self.area else 0.0
        if self.max_zmix is None or not self.depth_max:
            return 0.0
        return 1.0 - self.area_fraction(min(self.max_zmix, self.depth_max))

    def kcap_depth(self) -> float:
        """The depth a g/m2 carrying capacity is divided by
        (KCAP_in_g_m3): the mean depth, or while split
        InitMeanThick / (1 - EpiBenthicArea at onset) in both segments, as
        the source has it."""
        if self.split and self.init_mean_thick and self.onset_benthic_area is not None:
            share = 1.0 - self.onset_benthic_area
            return self.init_mean_thick / share if share > 0 else float("inf")
        return self.depth_mean

    def get_inflow(self, t: Date) -> float:
        return self._get_series_value(self.inflow_series, t)

    def get_outflow(self, t: Date) -> float:
        return self._get_series_value(self.outflow_series, t)

    def get_true_discharge(self, t: Date, dt: float) -> float:
        """The site's actual daily discharge (manual Table 3), derived the
        same way for every volume method as ``Simulation.run``'s hydrology
        block: for "dynamic" it is the file's own DischargeLoad
        (``get_outflow``); for "constant"/"known_values" it is *not*
        ``get_outflow`` -- their scenarios carry no real discharge series at
        all (5.11), so Table 3 derives it algebraically instead. Callers
        outside the run loop that need a real discharge (chapter 4's
        washout, eq. 72; sinking, eq. 70) use this rather than
        ``get_outflow`` directly, which would silently read 0.0 for those
        two methods.
        """
        return self.water_flows(t, dt)[1]

    def water_flows(self, t: Date, dt: float = 1.0) -> tuple[float, float]:
        """(Inflow, Discharge), m3/d, as TVolume.Derivative sets them for
        its ``Calc_Method`` (CLAUDE.md 5.57, 5.59):

        - constant (KeepConst): Discharge = Inflow - Evap; if negative,
          Discharge = 0 and Inflow = Evap;
        - known values: Discharge = Inflow - Evap + Volume - KnownVal; if
          negative, the deficit is added to Inflow and Discharge = 0 (the
          lake is filled by inflow, which carries loadings);
        - dynamic: both from the file;
        - Manning: Discharge from the file, Inflow = Manning_Volume -
          Volume + Discharge + Evap; if negative, Discharge takes the
          deficit and Inflow = 0.

        Loadings use this Inflow, washout this Discharge.
        """
        cache = self.eval_cache
        if cache is None:
            return self._water_flows(t, dt)
        key = ("water_flows", t, dt)
        out = cache.get(key)
        if out is None:
            out = cache[key] = self._water_flows(t, dt)
        return out

    def _water_flows(self, t: Date, dt: float) -> tuple[float, float]:
        inflow = self.get_inflow(t)
        evap = self.evaporation(t)
        volume = self.current_volume()
        if self.volume_method == "constant":
            discharge = inflow - evap
            if discharge < 0:
                return evap, 0.0
            return inflow, discharge
        if self.volume_method == "known_values":
            known_value = self._get_series_value(self.known_volume_series, t)
            discharge = inflow - evap + (volume - known_value) / dt
            if discharge < 0:
                return inflow - discharge, 0.0
            return inflow, discharge
        if self.volume_method == "manning":
            discharge = self.get_outflow(t)
            inflow = self.manning_volume(discharge) - volume + discharge + evap
            if inflow < 0:
                return 0.0, discharge - inflow
            return inflow, discharge
        if self.link_inflows or self.link_outflows:
            # TVolume in linked mode: the volume screen's own flows plus
            # every link's (State.inc :7443-7518).
            inflow += sum(self._get_series_value(series, t) for series in self.link_inflows)
            return inflow, self.get_outflow(t) + sum(
                self._get_series_value(series, t) for series in self.link_outflows)
        return inflow, self.get_outflow(t)

    @property
    def linked(self) -> bool:
        return bool(self.link_inflows or self.link_outflows)

    def evaporation(self, t: Date) -> float:
        """TVolume.Evaporation, m3/d: MeanEvap x 0.0254/365 x SurfArea with
        UseConstEvap, else the DynEvap series, times the epilimnion's
        benthic fraction AreaFrac(MeanThick[Epi], ZMax) while stratified
        (AQUATOX 3.2 State.inc)."""
        if not self.evap_series:
            # Linked, the hypolimnion segment has no constant evaporation
            # (State.inc :7607).
            if self.linked_pair and self.link_vseg == "hypo":
                return 0.0
            return self.evap_m3_per_day
        value = self._get_series_value(self.evap_series, t)
        if self.is_stratified:
            value *= self.epi_benthic_fraction()
        return value

    def current_volume(self) -> float:
        """The Water Volume state's value (its Runge-Kutta trial value
        inside a stage), else ``volume``."""
        if self.volume_sv is not None and self.volume_sv.value is not None:
            return self.volume_sv.value
        return self.volume

    def manning_volume(self, discharge: float) -> float:
        """TVolume.Manning_Volume: Y = (Q n / (sqrt(slope) W))^(3/5),
        volume = Y * length * W, W = SurfArea / length."""
        if not self.site_length_km or not self.channel_slope or not self.area:
            return self.current_volume()
        length = self.site_length_km * 1000.0
        width = self.area / length
        q = max(discharge, 0.0) / 86400.0
        depth = (q * self.manning_coeff / (math.sqrt(self.channel_slope) * width)) ** 0.6
        return depth * length * width

    def effective_inflow(self, t: Date) -> float:
        """The inflow that carries loadings (``water_flows``), never below 0."""
        return max(self.water_flows(t)[0], 0.0)

    def recompute_mean_discharge(self, t: Date) -> float:
        """MeanDischarge for eq. (70) (and eq. 165-167): "mean discharge,
        recalculated on an annual basis at the beginning of each year of
        the simulation" (manual 5.1, eq. 167's definitions). It is the mean
        of the Table 3 daily discharge over the coming year, from ``t`` to
        the same date one year later.

        Established from the optional Finnish study's Windows export, not assumed: solving
        eq. (70) for the turbulence factor from Windows' own Sediment,
        Lt_LIM, Nutr_LIM and Temp_LIM columns gives exactly 1.0 whenever
        discharge is below the mean, and an implied MeanDischarge of
        ~418,000 m3/d in January-June 1992 (this file's 1992 inflow mean:
        418,688) and ~323,700 throughout 1993 (1993 mean: 323,600). In
        July-December 1992 it is ~339,000 -- the mean of the year starting
        at the 1992-06-23 overturn. So Windows also recomputes it when
        stratification ends; ``Simulation.run`` calls this at the start of
        a run, at each 1 January, and at overturn (CLAUDE.md 5.45).

        The file's own ``MeanDischarge`` is Windows' saved runtime value
        (0 in four of six studies), so it is replaced, not used, whenever
        the site carries a flow series.
        """
        if not self.inflow_series and not self.outflow_series:
            return self.mean_discharge
        end = self._add_years(t, 1)
        days = max((end - t).days, 1)
        total = 0.0
        for i in range(days):
            day = t + timedelta(days=i)
            if self.linked and self.volume_method == "dynamic":
                total += self.water_flows(day)[1]   # the links' outflow too
            elif self.volume_method in ("dynamic", "manning"):
                total += self.get_outflow(day)
            else:
                # Table 3's constant/known-values discharge without the
                # (State - KnownVals)/dt term, which depends on the live
                # volume and averages out over a year.
                total += self.get_inflow(day) - self.evaporation(day)
        self.mean_discharge = total / days
        return self.mean_discharge

    def boundary_loading(self, record, t: Date, remineralize: bool = False) -> float:
        """The ``Loading`` term every state variable's own mass balance
        carries (e.g. eq. 34 for algae, eq. 91 for animals), in g/m3/d, from
        the variable's own four loading slots (aquatox.loadings; manual
        Table 1 and the Appendix's per-slot units):

        - inflow: a concentration in the inflow water (g/m3), times
          Inflow/Volume;
        - point source and nonpoint source: g/d, divided by Volume;
        - direct precipitation: g/m2/d, times surface area / Volume.

        Checked against the optional Finnish study's Windows export before use: its
        per-organism ``Load`` column equals ``1e-5 * InflowH2O / Water Vol``
        to within 0.1% on every date sampled, using Windows' own inflow and
        volume. Windows also reads a negative inflow as zero (its own
        ``InflowH2O`` is 0 wherever this project's inflow series is
        negative, CLAUDE.md 5.44), so the inflow is floored at 0 here.
        ``NoUserLoad`` switches all four slots off, as in the GUI.
        """
        volume = self.seg_volume()
        if record is None or record.no_user_load or volume <= 0:
            return 0.0

        def slot_value(slot) -> float:
            return self._loading_slot_value(slot, t)

        inflow = self.seg_inflow(t)
        total = slot_value(record.inflow) * inflow
        if self.receives_direct_loads() and not (remineralize and self.drops_direct_nutrient_loads()):
            total += slot_value(record.point_source)
            total += slot_value(record.nonpoint_source)
            total += slot_value(record.direct_precip) * (self.area or 0.0)
        return total / volume

    def areal_inflow_loading(self, record, t: Date) -> float:
        """Loading of a variable held in g/m3 but loaded in g/m2 (fish,
        zoobenthos, periphyton, macrophytes), g/m3/d: the inflow
        concentration x Inflow/Volume x SurfArea/Volume (the source's
        TAnimal.CalculateLoad; "seed loadings only"). Matches Windows'
        Chironomid, Oligochaete, Smelt and Lake Trout ``Load`` columns
        (percent of state per day) exactly with Windows' own inflow and
        volume. CLAUDE.md 5.49."""
        volume = self.seg_volume()
        if record is None or record.no_user_load or volume <= 0:
            return 0.0
        inflow = self.seg_inflow(t)
        return (
            self._loading_slot_value(record.inflow, t) * inflow / volume
            * self.areal_to_volumetric()
        )

    def _loading_slot_value(self, slot, t: Date) -> float:
        if slot.has_series:
            return self._get_series_value(slot.read_series(), t)
        if slot.use_constant is False:
            # UseConstant FALSE reads the series, and an empty one gives 0
            # (TLoadings.GetLoad with Count 0; ReturnAltLoad), whatever
            # constant the file keeps (CLAUDE.md 5.86).
            return 0.0
        value = slot.scaled_constant()
        return value if value is not None else 0.0

    def water_detritus_loading(self, detritus, t: Date) -> float:
        """Loading of one water-column detritus compartment, mg/L/d, from
        the shared detrital input record, as AQUATOX's source computes it
        (TDetritus.CalculateLoad and MultFrac):

        - inflow: concentration x the compartment's refractory and
          particulate fractions x a unit conversion (CBOD or organic carbon
          to organic matter), times Inflow/Volume;
        - point source, direct precipitation and nonpoint source: g/d x the
          slot's own fractions, no unit conversion, divided by Volume.

        Checked against the optional Finnish study's Windows ``Load`` columns (in percent of
        state per day): all four compartments within 0.1 % on four dates,
        1992-1996. CLAUDE.md 5.48.
        """
        return sum(
            self.water_detritus_slot_loading(detritus, slot, t) for slot in _ld.SLOT_ORDER
        )

    def water_detritus_slot_loading(self, detritus, slot_name: str, t: Date) -> float:
        """One loading slot's share of ``water_detritus_loading``, mg/L/d."""
        detr_input = self.detrital_input
        volume = self.seg_volume()
        if detr_input is None or detr_input.load.no_user_load or volume <= 0:
            return 0.0
        if slot_name != _ld.SLOT_INFLOW and not self.receives_direct_loads():
            return 0.0
        dissolved = detritus.phase == "dissolved"
        refractory = detritus.type == "refractory"
        is_inflow = slot_name == _ld.SLOT_INFLOW
        refr_pct = self._loading_slot_value(detr_input.percent_refr.slot(slot_name), t)
        part_pct = self._loading_slot_value(detr_input.percent_part.slot(slot_name), t)
        part_frac = 1.0 - part_pct / 100.0 if dissolved else part_pct / 100.0
        refr_frac = refr_pct / 100.0 if refractory else 1.0 - refr_pct / 100.0
        conv = 1.0
        if is_inflow and detr_input.data_type == _ld.DETR_CBOD:
            conv = 1.0 / ((100.0 - refr_pct) / 100.0) / (self.o2_biomass or 1.0)
        elif is_inflow and detr_input.data_type == _ld.DETR_ORG_CARB:
            conv = _ld.DETR_OM_2_OC
        load = self._loading_slot_value(detr_input.load.slot(slot_name), t) * conv * refr_frac * part_frac
        if is_inflow:
            load *= self.seg_inflow(t)
        return load / volume

    def get_temp_epi(self, t: Date) -> float:
        return self._get_series_value(self.temp_epi_series, t)

    def get_temp_hypo(self, t: Date) -> float:
        return self._get_series_value(self.temp_hypo_series, t)

    def get_temperature_pair(self, t: Date) -> tuple[float | None, float | None, bool]:
        epi_value, hypo_value = self.raw_temperature_pair(t)
        if epi_value is None:
            return None, None, False
        stratified = abs(epi_value - hypo_value) > 3.0
        if not stratified:
            hypo_value = epi_value
        return epi_value, hypo_value, stratified

    def raw_temperature_pair(self, t: Date) -> tuple[float | None, float | None]:
        """(epilimnion, hypolimnion) temperature as each segment's
        TTemperature.CalculateLoad gives it, before
        ``get_temperature_pair`` equates them across a small gradient."""
        if self.temp_forcing_mode == "series":
            if not self.temp_epi_series:
                return None, None
            epi_value = self.temp_epi_series.get(t)
            hypo_value = self.temp_hypo_series.get(t) if self.temp_hypo_series else None
            if epi_value is None:
                return None, None
            if self.temp_hypo_series and hypo_value is None:
                return None, None
        elif self.temp_forcing_mode == "series_interpolate":
            if not self.temp_epi_series:
                return None, None
            # TLoadings.GetLoad: outside the dated range the series repeats
            # yearly, it does not stop (CLAUDE.md 5.56).
            epi_value = self._get_series_value(self.temp_epi_series, t)
            if self.temp_hypo_series:
                hypo_value = self._get_series_value(self.temp_hypo_series, t)
            else:
                hypo_value = None
            if epi_value is None:
                return None, None
        elif self.temp_forcing_mode == "mean_range":
            epi_value = self._seasonal_temperature(self.temp_epi_mean, self.temp_epi_range, t)
            hypo_value = self._seasonal_temperature(self.temp_hypo_mean, self.temp_hypo_range, t)
        else:
            epi_value = self.temp_epi_constant
            hypo_value = self.temp_hypo_constant

        if epi_value is None and hypo_value is None:
            return None, None
        epi_mult = self.driver_mult.get("Temperature", 1.0)
        hypo_mult = (
            epi_mult if self.temp_forcing_mode == "mean_range"
            else self.driver_mult.get("HypoTemp", 1.0)
        )
        if epi_value is not None:
            epi_value *= epi_mult
        if hypo_value is not None:
            hypo_value *= hypo_mult
        if epi_value is None:
            epi_value = hypo_value
        if hypo_value is None:
            hypo_value = epi_value
        return epi_value, hypo_value

    def get_wind(self, t: Date) -> float | None:
        return self._scaled(self._get_wind_raw(t), "Wind Loading")

    def _get_wind_raw(self, t: Date) -> float | None:
        if self.wind_forcing_mode == "default_series":
            return self._default_wind_value(t)
        if self.wind_forcing_mode == "time_varying":
            if not self.wind_series:
                return None
            return self._get_series_value(self.wind_series, t)
        return self.wind_constant

    def get_light(self, t: Date) -> float | None:
        return self._scaled(self._get_light_raw(t), "Light")

    def _get_light_raw(self, t: Date) -> float | None:
        if self.light_forcing_mode == "time_varying":
            if not self.light_series:
                return None
            return self._get_series_value(self.light_series, t)
        if self.light_forcing_mode == "mean_range":
            return self._seasonal_light(self.light_mean, self.light_range, t)
        return self.light_constant

    def get_ph(self, t: Date) -> float | None:
        return self._scaled(self._get_ph_raw(t), "pH")

    def _get_ph_raw(self, t: Date) -> float | None:
        if self.ph_forcing_mode == "time_varying":
            if not self.ph_series:
                return None
            return self._get_series_value(self.ph_series, t)
        return self.ph_constant

    def calculated_ph(self, state_vars) -> float:
        """TpHObj.CalculateLoad's pHCalc (Marmorek et al. 1996, after Small
        and Sutton 1986) from the water's CO2, temperature, dissolved
        refractory detritus and the site's alkalinity, held within
        3.75-8.25. CLAUDE.md 5.63."""
        from . import classify as _c
        from .state import Detritus, _find_by_kind, _find_driver_value

        temp = _find_driver_value(state_vars, "temperature") or 0.0
        co2 = _find_by_kind(state_vars, _c.KIND_CO2)
        cco2 = (co2.value if co2 is not None else 0.0) / 44.0 * 1000.0
        dom = next(
            (sv.value for sv in state_vars
             if isinstance(sv, Detritus) and sv.layer == "water"
             and sv.type == "refractory" and sv.phase == "dissolved"),
            0.0,
        )
        ph2co3 = 10 ** (-(6.57 - 0.0118 * temp + 0.00012 * temp * temp) * 0.92)
        alpha = ph2co3 * cco2 + 1e-14
        a = -math.log10(math.sqrt(alpha))
        b = 1.0 / math.log(10.0)
        c = 2.0 * math.sqrt(alpha)
        x = ((self.alkalinity or 0.0) - 5.1 * dom * 0.5) / c
        ph = a + b * math.log(math.sqrt(x * x + 1.0) + x)
        return min(max(ph, 3.75), 8.25)

    def inorganic_sediment(self, t: Date, state_vars) -> float:
        """TStates.InorgSedConc, mg/L: the suspended cohesives and
        non-cohesives 63-250 um where the study has them (not >250 um),
        else TSS less, with ``TSS_Solids``, the phytoplankton and the
        suspended particulate detritus, never below 0. CLAUDE.md 5.64."""
        cache = self.eval_cache
        if cache is None:
            return self._inorganic_sediment(t, state_vars)
        key = ("inorganic_sediment", t, tuple(map(id, state_vars)))
        out = cache.get(key)
        if out is None:
            out = cache[key] = self._inorganic_sediment(t, state_vars)
        return out

    def _inorganic_sediment(self, t: Date, state_vars) -> float:
        Detritus = _state.Detritus
        Plant = _state.Plant

        cohesive = [
            sv for sv in state_vars
            if getattr(getattr(sv, "structure", None), "kind", None) == _c.KIND_SUSP_SEDIMENT
        ]
        if cohesive:
            return sum(
                sv.value for sv in cohesive
                if sv.structure.n_state in (47, 48) and sv.value > -1
            )
        if self.inorganic_solids_mode != "tss":
            return 0.0
        inorg = self.get_tss(t) or 0.0
        if self.tss_solids:
            for sv in state_vars:
                if isinstance(sv, Plant) and sv.params is not None and sv.params.plant_type == "Phytoplankton":
                    inorg -= sv.value
                elif (isinstance(sv, Detritus) and sv.layer == "water"
                      and sv.phase == "particulate" and sv.value > 0):
                    inorg -= sv.value
        return max(inorg, 0.0)

    def record_inorg_sed(self, day: float, conc: float) -> None:
        """TStates.UpdateSedConcs (State.inc :3432-3452): prepend this
        step's InorgSedConc and drop points more than 61 days old."""
        history = self.inorg_sed_history
        history.insert(0, (day, conc))
        while history and day - history[-1][0] > 61.0:
            history.pop()

    def inorg_sed_60day(self, t: Date, state_vars) -> float:
        """TStates.InorgSed60Day(MustHave60=False), State.inc :2386-2427:
        the trapezoidal mean of InorgSedConc from now back through the
        step history until a point more than 60 days old (inclusive), the
        current value when there is no history; computed once a day."""
        day = day_number(t)
        if self.inorg_sed_60day_cache is not None and self.inorg_sed_60day_cache[0] == math.floor(day):
            return self.inorg_sed_60day_cache[1]
        last_inorg = self.inorganic_sediment(t, state_vars)
        result = last_inorg
        last_time = day
        running = 0.0
        for when, conc in self.inorg_sed_history:
            over = day - when - 0.001 > 60.0
            running += (conc + last_inorg) / 2.0 * (last_time - when)
            last_time, last_inorg = when, conc
            if over:
                break
        if self.inorg_sed_history and day - last_time > 5e-19:
            result = running / (day - last_time)
        self.inorg_sed_60day_cache = (math.floor(day), result)
        return result

    def inorg_sed_dep(self, t: Date, state_vars) -> float:
        """TStates.InorgSedDep, kg/m2/d, without a sand-silt-clay model
        (State.inc :697-705): 0.270 ln(InorgSed60Day) - 0.072, floored at 0.
        The deposition branch (:707-722) is for studies with cohesive or
        silt state variables; every such study we hold gives its feeders
        Sorting 1, so FoodDilution never reads it (CLAUDE.md 5.69)."""
        ss60 = self.inorg_sed_60day(t, state_vars)
        if ss60 < 5e-19:
            return 0.0
        return max(0.270 * math.log(ss60) - 0.072, 0.0)

    def get_tss(self, t: Date) -> float | None:
        return self._scaled(self._get_tss_raw(t), "TSS")

    def _get_tss_raw(self, t: Date) -> float | None:
        if self.tss_forcing_mode == "time_varying":
            if not self.tss_series:
                return None
            return self._get_series_value(self.tss_series, t)
        if self.tss_forcing_mode == "constant":
            return self.tss_constant

    def _scaled(self, value: float | None, driver: str) -> float | None:
        if value is None:
            return None
        return value * self.driver_mult.get(driver, 1.0)

    def get_depth(self) -> float:
        """Current mean depth (m), manual 3.1's bathymetry bypass.

        With ``use_bathymetry`` off, the manual specifies vertical walls and
        constant area, so depth is just volume/area at any time. With it on,
        depth varies with the true bathymetry (eq. 11 inverted for Z given
        the current volume fraction), which nothing in this codebase needs
        yet -- chapters 4 and 5, the callers listed under "Dynamic Mean
        Depth" in the manual, are still placeholders -- so this returns the
        site's static mean depth instead of solving that inversion.
        """
        if not self.use_bathymetry and self.area:
            return self.volume / self.area
        return self.depth_mean

    def area_fraction(self, z: float) -> float:
        """AreaFrac (eq. 10): fraction of surface area at or below depth z."""

        p = self.shape_parameter if self.shape_parameter is not None else 0.0
        return _morphometry.area_fraction(z, self.depth_max, p)

    def volume_fraction(self, z: float) -> float:
        """VolFrac (eq. 11): fraction of site volume above depth z."""
        cache = self.eval_cache
        key = ("volume_fraction", z)
        if cache is not None and key in cache:
            return cache[key]
        p = self.shape_parameter if self.shape_parameter is not None else 0.0
        out = _morphometry.volume_fraction(z, self.depth_max, p)
        if cache is not None:
            cache[key] = out
        return out

    def littoral_fraction(self, z_euphotic: float) -> float:
        """FracLittoral (eq. 12-13): fraction of site area in the euphotic
        zone, enlarged for an enclosure's walls when the site has one."""
        from . import morphometry as _morphometry

        frac_lit = self.area_fraction(z_euphotic)
        return _morphometry.littoral_fraction_with_enclosure(
            frac_lit, self.area, self.encl_wall_area
        )

    def update_max_epi_thick(self, t: Date) -> float | None:
        """MaxEpiThick at ``t``: ReturnLoad(TPresent, Z_Thermocline) when
        the user entered one, else the fetch formula. Sets ``max_zmix``."""
        record = self.z_thermocline
        if record is not None and not record.no_user_load:
            self.max_zmix = self._loading_slot_value(record.inflow, t)
        else:
            self.max_zmix = self.max_zmix_fetch
        return self.max_zmix

    def update_stratification(self, epi_temp: float, hypo_temp: float, t: Date | None = None) -> bool:
        """Advance the onset/overturn hysteresis (manual 3.4) by one step
        and return the new ``is_stratified``. Mutates ``self.is_stratified``;
        call this exactly once per reporting step, from ``Simulation.run``,
        not from one-off diagnostic lookups -- see the module docstring in
        aquatox/stratification.py for why this cannot be a pure function of
        today's temperatures alone.

        TStates.Check_Stratification: nothing changes with a multi-layer
        sediment model or without bathymetry; with ``StratAutomatically``
        off the user's StratDates decide (GetLoad without interpolation: a
        value only on a listed date, yearly); streams and enclosures never
        begin to stratify. CLAUDE.md 5.59."""
        from . import stratification as _stratification

        # Linked, stratification is the user's pair of segments, never
        # dynamic (TStates.Check_Stratification exits; CLAUDE.md 5.86).
        if self.sed_model_included or not self.use_bathymetry or self.linked:
            self.is_stratified = False
            return False
        if not self.strat_automatically:
            entered = self._strat_date_value(t) if t is not None else None
            if entered is not None:
                if entered == 0:
                    self.is_stratified = False
                elif entered > 0:
                    self.is_stratified = True
            return self.is_stratified
        stratified = _stratification.stratification_transition(
            self.is_stratified, epi_temp, hypo_temp, self.max_zmix, self.depth_max
        )
        if stratified and not self.is_stratified and self.site_type in (1, 4):
            stratified = False
        self.is_stratified = stratified
        return self.is_stratified

    def _strat_date_value(self, t: Date) -> float | None:
        """TLoadings.GetLoad(t, Interp=False): a listed date's value; a date
        after the list moves back a year at a time until it falls inside,
        one before it forward; no match gives None (Windows' -9999)."""
        if not self.strat_dates:
            return None
        dates = sorted(self.strat_dates)
        if len(dates) == 1:
            return self.strat_dates[dates[0]]
        day = datetime(t.year, t.month, t.day)
        while day > dates[-1]:
            day = self._add_years(day, -1)
        while day < dates[0]:
            day = self._add_years(day, 1)
            if day > dates[-1]:
                return None
        return self.strat_dates.get(day)

    def epilimnion_flow_share(self, flow_type: int, stratified: bool) -> float:
        """The epilimnion's share of a flow (TVolume.DeltaVolume): all of it
        when mixed or with FtEpi, none with FtHyp, its volume fraction with
        FtBoth."""
        if not stratified or flow_type == 0:
            return 1.0
        if flow_type == 1:
            return 0.0
        return self.epilimnion_volume() / self.volume if self.volume > 0 else 1.0

    def areal_to_volumetric(self) -> float:
        """g/m2 -> g/m3 for the file's initial conditions and areal loadings
        of fish, zoobenthos, periphyton, macrophytes and sedimented detritus
        (source: ``SurfArea / Volume``). CLAUDE.md 5.49."""
        return self.area / self.volume if self.area and self.volume > 0 else 1.0

    def areal_output_factor(self, sv) -> float:
        """g/m3 -> g/m2 for output (``TStates.OutputState``): fish use the
        whole system's Volume/SurfArea, the others the segment's
        (``MeanThick``)."""
        is_fish = _state.is_fish
        if is_fish(sv):
            return self.volume / self.area if self.area else 1.0
        if self.split:
            area = self.seg_surface_area()
            return self.seg_volume() / area if area else 1.0
        if not self.is_stratified:
            # SegVol / SurfaceArea, not MeanThick (CLAUDE.md 5.76).
            return self.volume / self.area if self.area else 1.0
        return self.mean_thickness()

    def mean_thickness(self) -> float:
        """MeanThick of this segment, m (TVolume.DeltaVolume): while mixed
        DynamicZMean -- ICZMean with bathymetry, Volume/SurfArea without
        (``get_depth``) --; while stratified the epilimnion's
        SegVolum/SurfArea and the hypolimnion's SegVolum/ThermoclArea. The
        ``Thick`` of algal sinking (eq. 70), detritus sedimentation (eq.
        165) and reaeration. Windows' ``Thickness`` column: the optional Finnish study 5.4 m
        mixed, 4.73 m stratified; Lake George 20.0 m mixed (ICZMean, while
        its Volume/SurfArea is 14.8). CLAUDE.md 5.48, 5.76."""
        if not self.area:
            return self.get_depth()
        if self.linked_pair:
            # Linked and stratified: MeanThick[VSeg] := SegVolum[VSeg] / SurfArea
            # (TVolume.DeltaVolume, State.inc :7359).
            return self.volume / self.area
        if self.split and self.segment == "hypo":
            # MeanThick[Hypolimnion] := SegVolum[Hyp] / ThermoclArea.
            area = self.thermocline_area()
            return self.hypolimnion_volume() / area if area else 0.0
        if self.is_stratified:
            return self.epilimnion_volume() / self.area
        return self.get_depth()

    def epilimnion_volume(self) -> float:
        """Volume above the thermocline (manual 3.1 eq. 11, evaluated at
        eq. 18's mixing depth), clamped to the site's own max depth."""
        if self.max_zmix is None or not self.depth_max:
            return self.volume
        cache = self.eval_cache
        key = ("epilimnion_volume", self.volume, self.max_zmix)
        if cache is not None and key in cache:
            return cache[key]
        z = min(self.max_zmix, self.depth_max)
        out = self.volume * self.volume_fraction(z)
        if cache is not None:
            cache[key] = out
        return out

    def hypolimnion_volume(self) -> float:
        """Volume below the thermocline; see ``epilimnion_volume``."""
        return self.volume - self.epilimnion_volume()

    def thermocline_area(self) -> float:
        """TStates.ThermoclArea: SurfArea x (1 - AreaFrac(MaxEpiThick, ZMax)),
        the lake's cross-section at the mixing depth (AreaFrac is the share
        of the bottom above a depth, the "donut"; CLAUDE.md 5.72)."""
        if self.linked_pair and self.therm_links and self.link_time is not None:
            # Linked and stratified: the ThermLink's XSection, the
            # bathymetric area when it is 0 (State.inc :565-571).
            xs = self._get_series_value(self.therm_links[0].xsection, self.link_time)
            if xs > 0:
                return xs
        if self.max_zmix is None or not self.depth_max:
            return self.area
        z = min(self.max_zmix, self.depth_max)
        return self.area * (1.0 - self.area_fraction(z))

    def _default_wind_value(self, t: Date) -> float | None:
        if self.wind_mean is None:
            return None
        mean_value = self.wind_mean if self.wind_mean > 0 else 3.0
        julian_day = t.timetuple().tm_yday
        base_angle = 2.0 * math.pi * julian_day / DEFAULT_WIND_CYCLE_DAYS
        value = mean_value
        for freq, coef_cos, coef_sin in DEFAULT_WIND_TERMS:
            angle = base_angle * freq
            value += coef_cos * math.cos(angle) + coef_sin * math.sin(angle)
        return max(value, 0.0)

    @staticmethod
    def _get_series_value(series: Dict[Date, float], t: Date) -> float:
        """A loading or driver series at time ``t``, as TLoadings.GetLoad
        reads it: the time is truncated to the day (no bundled series is
        hourly), so the value holds for the whole day, and only between
        dated points is it interpolated linearly, day by day. Outside the
        dated range the series repeats yearly. CLAUDE.md 5.52."""
        if not series:
            return 0.0
        t = Environment._day(t)
        if t in series:
            return series[t]
        dates = Environment._get_sorted_dates(series)
        if len(dates) == 1:
            return series[dates[0]]
        return Environment._windows_get_load(series, dates, t)

    @staticmethod
    def _one_year(t: Date, forward: bool) -> Date:
        """TLoadings.AddOneYear / SubtractOneYear: 366 days when the year
        the step crosses February of is a leap year, else 365."""
        import calendar
        year = t.year
        if forward and t.month > 2:
            year += 1
        if not forward and t.month < 3:
            year -= 1
        days = 366 if calendar.isleap(year) else 365
        return t + timedelta(days=days if forward else -days)

    @staticmethod
    def _windows_get_load(series: Dict[Date, float], dates: List[Date], t: Date) -> float:
        """TLoadings.GetLoad (loading.inc :156-250) with interpolation:
        a date after the series moves back a year at a time until it is not;
        a date before it moves forward a year at a time until it is not
        (possibly past the end, where the first point one year on closes the
        cycle); then linear interpolation between the neighbours. CLAUDE.md
        5.73: the port used to wrap within the first or last year only,
        which put lake A's May 2011 hypolimnion at 5 deg C instead of
        Windows' 5.3-7.3."""
        def index(when):
            i = bisect.bisect_left(dates, when)
            return -1 if i >= len(dates) else i

        i = index(t)
        if i == -1:
            while i == -1:
                t = Environment._one_year(t, forward=False)
                i = index(t)
        if i == 0 and dates[0] != t:
            while i == 0:
                t = Environment._one_year(t, forward=True)
                i = index(t)
        if i > -1 and dates[i] == t:
            return series[dates[i]]
        if i == -1:
            x1, y1 = dates[-1], series[dates[-1]]
            x2, y2 = Environment._one_year(dates[0], forward=True), series[dates[0]]
        else:
            x1, y1 = dates[i - 1], series[dates[i - 1]]
            x2, y2 = dates[i], series[dates[i]]
        span = (x2 - x1).total_seconds()
        if span <= 0:
            return y1
        return y1 + (y2 - y1) * (t - x1).total_seconds() / span

    @staticmethod
    def _get_series_value_linear(series: Dict[Date, float], t: Date) -> float | None:
        if not series:
            return None
        t = Environment._day(t)
        dates = Environment._get_sorted_dates(series)
        if t < dates[0] or t > dates[-1]:
            return None
        if t in series:
            return series[t]
        return Environment._interpolate_linear(series, dates, t)

    @staticmethod
    def _day(t: Date) -> Date:
        """``Trunc(TimeIndex)``: the start of ``t``'s day. The last answer
        is kept: one evaluation asks about the same ``t`` object ~200 times."""
        last = _DAY_LAST
        if t is last[0]:
            return last[1]
        out = datetime(t.year, t.month, t.day) if isinstance(t, datetime) else t
        last[0], last[1] = t, out
        return out

    @staticmethod
    def _get_sorted_dates(series: Dict[Date, float]) -> List[Date]:
        return sorted(series.keys())

    @staticmethod
    def _shift_to_year(t: Date, year: int) -> Date:
        return Environment._add_years(t, year - t.year)

    @staticmethod
    def _add_years(t: Date, years: int) -> Date:
        target_year = t.year + years
        try:
            return t.replace(year=target_year)
        except ValueError:
            return t.replace(year=target_year, month=2, day=28)

    @staticmethod
    def _interpolate_linear(series: Dict[Date, float], dates: List[Date], t: Date) -> float:
        idx = bisect.bisect_left(dates, t)
        if idx <= 0:
            return series[dates[0]]
        if idx >= len(dates):
            return series[dates[-1]]
        left = dates[idx - 1]
        right = dates[idx]
        left_val = series[left]
        right_val = series[right]
        span_seconds = (right - left).total_seconds()
        if span_seconds <= 0:
            return left_val
        frac = (t - left).total_seconds() / span_seconds
        return left_val + (right_val - left_val) * frac

    @staticmethod
    def _interpolate_cyclic(series: Dict[Date, float], dates: List[Date], t: Date) -> float:
        dates = sorted(dates)
        first = dates[0]
        last = dates[-1]
        if t in series:
            return series[t]
        t_adj = t
        if t_adj < first:
            t_adj = Environment._add_years(t_adj, 1)
        first_plus = Environment._add_years(first, 1)
        extended_dates = dates + [first_plus]
        idx = bisect.bisect_left(extended_dates, t_adj)
        if idx <= 0:
            return series[first]
        if idx >= len(extended_dates):
            return series[first]
        left = extended_dates[idx - 1]
        right = extended_dates[idx]
        left_val = series[left] if left in series else series[first]
        right_val = series[right] if right in series else series[first]
        span_seconds = (right - left).total_seconds()
        if span_seconds <= 0:
            return left_val
        frac = (t_adj - left).total_seconds() / span_seconds
        return left_val + (right_val - left_val) * frac

    @staticmethod
    def _seasonal_temperature(mean: float | None, temp_range: float | None, t: Date) -> float | None:
        """Temperature (manual 3.5 eq. 25), the default sine approximation."""
        if mean is None or temp_range is None:
            return None
        from . import light as _light

        return _light.seasonal_temperature(mean, temp_range, t.timetuple().tm_yday)

    def _seasonal_light(self, mean: float | None, light_range: float | None, t: Date) -> float | None:
        """Solar (manual 3.6 eq. 26), the default sine approximation."""
        if mean is None or light_range is None:
            return None
        from . import light as _light

        frac_light = _light.canopy_transmission(self.canopy_fraction)
        return _light.seasonal_light(mean, light_range, t.timetuple().tm_yday, frac_light)

    def photoperiod(self, t: Date) -> float | None:
        """Photoperiod (manual 3.6 eq. 27), fraction of the day with
        daylight. None if the scenario carries no latitude -- see the
        docstring in aquatox/light.py for why this is implemented exactly
        as printed despite an inconsistency with the manual's own figure."""
        if self.latitude is None:
            return None

        return _light.photoperiod(t.timetuple().tm_yday, self.latitude)

# ---------------------------
# StateVariable hierarchy (forward ref; real classes in state.py)
# ---------------------------
class StateVariable:
    name: str
    value: float
    units: str
    def rate(self, t: Date, dt: float, env: "Environment", state_vars: List["StateVariable"]) -> float:
        raise NotImplementedError

# ---------------------------
# ODESolver (per UML)
# ---------------------------
# The implementation lives in aquatox.solver: Cash-Karp adaptive Runge-Kutta
# 4(5), the method the technical documentation specifies (section 2.1), with
# the constant-step and legacy Euler options retained. Re-exported here so
# `from aquatox.core import ODESolver` keeps working.
from .solver import ODESolver  # noqa: E402,F401

# ---------------------------
# Simulation (per UML)
# ---------------------------
@dataclass
class Simulation:
    env: Environment
    state_vars: List[StateVariable]
    solver: ODESolver
    _outputs: List[Tuple[Date, Dict[str, float]]] = field(default_factory=list)
    # The rows at their own instant, before Windows' AverageOutput is
    # applied (CLAUDE.md 5.65); equal to _outputs when it is off.
    _instant_outputs: List[Tuple[Date, Dict[str, float]]] = field(default_factory=list)
    # Packet H1: opt-in, diagnostic-only. When set to a Plant's display name
    # before calling run(), each reporting day's real algal budget terms
    # (photosynthesis, each loss, each limitation factor -- aquatox.algae.
    # plant_net_rate's own ``diagnostics`` parameter) are recorded here,
    # computed from the exact live env/state_vars the real integration used
    # that day, not a reconstruction. None for every other caller, so this
    # changes nothing about how any existing scenario runs.
    algal_diagnostics_target: str | None = None
    algal_diagnostics: List[Tuple[Date, Dict[str, float]]] = field(default_factory=list)
    # The animal counterpart (Phase H, after H3): same contract, for an
    # Animal's display name. Adds the food-web terms animal_net_rate itself
    # does not compute -- Consumption, Defecation and Predation (the loss
    # this animal suffers to its own predators) -- from one
    # food_web.compute_rates() call on the same live state.
    animal_diagnostics_target: str | None = None
    animal_diagnostics: List[Tuple[Date, Dict[str, float]]] = field(default_factory=list)
    # Two segments while stratified (aquatox.hypolimnion, CLAUDE.md 5.72):
    # off runs the whole lake as one mixed segment, as before 5.72.
    two_segments: bool = True
    hypo_env: "Environment | None" = None
    hypo_vars: List[StateVariable] = field(default_factory=list)
    # The hypolimnion's states on each reporting day while it exists
    # (its concentrations, g/m3), for diagnostics.
    hypo_outputs: List[Tuple[Date, Dict[str, float]]] = field(default_factory=list)
    # Diagnostics: called as on_day(simulation, t) on every day of the run,
    # on the day's starting states, after its row is recorded.
    on_day: object = field(default=None, repr=False)

    def __post_init__(self) -> None:
        # Flows read the Water Volume state's trial value inside a
        # Runge-Kutta stage (Environment.current_volume), also when a caller
        # drives the solver directly instead of through run().
        self.env.volume_sv = self._find_water_volume()

    @classmethod
    def load_scenario(
        cls,
        file_path: str,
        food_web_path: str | None = None,
        interactive: bool = False,
    ) -> "Simulation":
        """Parse ``file_path`` and build one runnable ``Simulation``.

        For a sweep that runs the same scenario many times (packet F1),
        parsing is the part worth doing once: call ``parse_scenario``
        directly and clone a fresh ``Simulation`` per run with
        ``from_parsed`` instead of calling this repeatedly, which
        re-parses the ~800 kB export from scratch every time.
        """
        env, svs = cls.parse_scenario(
            file_path, food_web_path=food_web_path, interactive=interactive
        )
        return cls.from_parsed(env, svs)

    @staticmethod
    def parse_scenario(
        file_path: str,
        food_web_path: str | None = None,
        interactive: bool = False,
    ) -> Tuple[Environment, List[StateVariable]]:
        """The expensive part of ``load_scenario`` (regex-parsing the
        Windows export) on its own, so it can be done once and reused
        (packet F1). Pass the result to ``from_parsed`` as many times as
        needed -- each call deep-copies rather than re-parsing, so
        concurrent or repeated runs never share or corrupt each other's
        mutable state (``.value``, ``env.volume``, ...).
        """
        from .io_utils import ScenarioIO
        return ScenarioIO.load_initial_conditions(
            file_path, food_web_path=food_web_path, interactive=interactive
        )

    @classmethod
    def from_parsed(
        cls, env: Environment, state_vars: List[StateVariable],
    ) -> "Simulation":
        """A fresh, independent ``Simulation`` cloned from an
        already-parsed ``(env, state_vars)`` pair (packet F1), via deep
        copy: the template passed in is never mutated by the returned
        run, so the same parsed scenario can seed any number of
        independent simulations (a parameter sweep, packet F2, or
        parallel runs) without re-parsing the source file for each one.
        """
        import copy
        env_copy = copy.deepcopy(env)
        state_vars_copy = copy.deepcopy(state_vars)
        solver = ODESolver.from_setup(env_copy.setup) if env_copy.setup is not None else ODESolver()
        return cls(env=env_copy, state_vars=state_vars_copy, solver=solver)


    @property
    def model_mode(self) -> str:
        return self.env.model_mode

    def set_mode(self, mode: str | None) -> "Simulation":
        """Run in ``mode`` ("aquatox", the default, or "corrected";
        aquatox.modes). Returns the simulation."""
        _modes.set_mode(self, mode)
        return self

    @property
    def layer1_solver(self) -> str:
        return _modes.layer1_solver_of(self.env)

    def set_layer1_solver(self, name: str | None) -> "Simulation":
        """Integrate a dynamic diagenesis layer 1 "explicit" (the default,
        with the Runge-Kutta step) or "exponential" (packet R4,
        aquatox.diagenesis.freeze_layer1). Returns the simulation."""
        _modes.set_layer1_solver(self, name)
        return self

    @property
    def vertical_dispersion(self) -> "str | float":
        return _modes.vertical_dispersion_of(self.env)

    def set_vertical_dispersion(self, value) -> "Simulation":
        """The epilimnion-hypolimnion dispersion of a dynamically stratified
        single segment (packet VD1): "aquatox" (the default, Windows'
        CalcVertDispersion), "temperature" (eq. 19 whatever the retention
        time) or a positive constant, m2/d. Anything but "aquatox" is
        Corrected mode only (``ValueError`` in Aquatox mode: set the mode
        first). Returns the simulation."""
        _modes.set_vertical_dispersion(self, value)
        return self

    def _find_driver(self, driver: str, *name_matches: str):
        """Locate the state variable carrying an environmental forcing.

        Prefers the structural tag from the scenario file (ObjID/wrapper via
        aquatox.classify) and falls back to matching the display name, which
        is all the earlier code had to go on.
        """
        for sv in self.state_vars:
            structure = getattr(sv, "structure", None)
            if structure is not None and structure.driver == driver:
                return sv
        for sv in self.state_vars:
            if sv.name.lower() in name_matches:
                return sv
        return None

    def _find_water_volume(self):
        """Locate the Water Volume state variable, by structural kind, or
        by class for one built directly rather than parsed."""
        from .state import WaterVolume

        for sv in self.state_vars:
            if isinstance(sv, WaterVolume):
                return sv
        for sv in self.state_vars:
            structure = getattr(sv, "structure", None)
            if structure is not None and structure.kind == _classify.KIND_VOLUME:
                return sv
        return None

    def _init_adaptive_light(self, t: Date) -> None:
        """MaxDailyLight and each plant's ZOpt (eq. 51), set once at the
        start of the run as AQUATOX's ``TStates.SetStateToInitConds`` does.

        MaxDailyLight is the largest daily light over the coming year, with
        the ice-cover reduction taken from the *initial* water temperature
        for every day of that year -- the source evaluates the light load
        365 times without advancing temperature. ZOpt uses each plant's
        EnteredLightSat and the initial-condition extinction. CLAUDE.md 5.47.
        """
        from . import algae as _algae
        from .state import Plant

        self.env.daily_light_history.clear()
        if self.env.light_forcing_mode not in ("constant", "mean_range", "time_varying"):
            self.env.max_daily_light = None
            return
        temp_sv = self._find_driver("temperature", "temperature")
        temp0 = temp_sv.value if temp_sv is not None else None
        transmission = _ice.light_transmission(self.env) if _ice.is_ice(self.env, temp0) else 1.0
        lights = [self.env.get_light(t + timedelta(days=n)) for n in range(366)]
        lights = [x for x in lights if x is not None]
        self.env.max_daily_light = max(lights) * transmission if lights else None
        for sv in self.state_vars:
            if isinstance(sv, Plant) and sv.params is not None:
                sv.z_opt = _algae.initial_optimum_depth(sv, t, self.env, self.state_vars)

    def run(
        self,
        time_end: Date | None = None,
        dt_days: float | None = None,
        time_start: Date | None = None,
    ) -> None:
        """Run the simulation (``run_steps``, integrating each day with this
        simulation's own solver)."""
        for t, dt, trace in self.run_steps(time_end=time_end, dt_days=dt_days, time_start=time_start):
            self.solver.integrate(self.state_vars + self.hypo_vars, self.env, t, dt, trace=trace)

    def run_steps(
        self,
        time_end: Date | None = None,
        dt_days: float | None = None,
        time_start: Date | None = None,
    ):
        """The run as a generator: everything a day needs before and after
        its integration is done here, and at the integration it yields
        ``(t, dt_days, trace)`` for the caller to integrate
        ``state_vars + hypo_vars`` -- alone (``run``), or together with
        other segments' (a linked study's feedback set, CLAUDE.md 5.86).

        Main loop: update env volume via flows; integrate states.

        With no arguments the simulation period and the reporting interval come
        from the scenario file's SetupRecord (``FirstDay``, ``LastDay``,
        ``StoreStepSize``). Arguments override them, for running a shorter
        window than the file specifies.
        """
        from .state import is_areal as _is_areal
        if not self.state_vars:
            return

        setup = self.env.setup
        if dt_days is None:
            dt_days = setup.store_step_size if setup is not None else 1.0
        if time_end is None:
            if setup is not None and setup.last_day is not None:
                time_end = setup.last_day
            elif self.env.inflow_series:
                time_end = max(self.env.inflow_series.keys())
            else:
                raise ValueError(
                    "No end date: pass time_end, or use a scenario whose "
                    "SetupRecord contains LastDay."
                )

        # Start time: explicit argument, then the file's FirstDay, then the
        # earliest flow observation.
        if time_start is not None:
            t = time_start
        elif setup is not None and setup.first_day is not None:
            t = setup.first_day
        elif self.env.inflow_series:
            t = min(self.env.inflow_series.keys())
        elif self.env.outflow_series:
            t = min(self.env.outflow_series.keys())
        else:
            t = datetime.utcnow()

        volume_sv = self._find_water_volume()
        self.env.volume_sv = volume_sv
        first_step = True
        # SetupRecord.AverageOutput (every bundled study): a row after the
        # first is the interval's average, not the instant (CLAUDE.md 5.65).
        average = bool(setup is not None and setup.average_output)
        # Windows steps at most one day (Numerical.inc MaxStep) and reads the
        # forcings every derivative, whatever the storage step; rows come
        # every StoreStepSize (CLAUDE.md 5.67). So the loop moves a day at a
        # time and reports every `store_steps` days.
        store_days = dt_days
        dt_days = min(1.0, store_days)
        store_steps = max(1, int(round(store_days / dt_days)))
        day_index = 0
        interval_snapshots: List[Dict[str, float]] = []
        interval_trace: list = []
        interval_offset = 0.0
        # FoodDilution's InorgSed60Day needs the step history of suspended
        # inorganic sediment (State.inc UpdateSedConcs); a run starts it
        # empty, as Windows' PSedConcs.
        self.env.inorg_sed_history.clear()
        self.env.o2_history.clear()
        self.env.inorg_sed_60day_cache = None
        track_sed = _food_dilution_active(self.state_vars)

        while True:
            # MeanDischarge, recomputed at the start of the run and of each
            # year (and at overturn, below) -- Environment.
            # recompute_mean_discharge, CLAUDE.md 5.45.
            # Today's ice state from a dates/series source (packet W1).
            _ice.update_day(self, t)
            if first_step:
                self._init_adaptive_light(t)
            if first_step or (t.month == 1 and t.day == 1):
                mean_discharge = self.env.recompute_mean_discharge(t)
                if self.hypo_env is not None:
                    for seg in (self.env, self.hypo_env):
                        seg.mean_discharge = mean_discharge * seg.seg_flow_share(seg.strat_outflow)
                first_step = False
            # MaxEpiThick of the day (a user Z_Thermocline moves it); a
            # moving thermocline moves water between the segments.
            old_epi_volume = self.env.epilimnion_volume() if self.hypo_env is not None else None
            self.env.update_max_epi_thick(t)
            if self.hypo_env is not None:
                self.hypo_env.max_zmix = self.env.max_zmix
                _hypolimnion.move_thermocline(self, old_epi_volume)
            epi_temp = None
            hypo_temp = None
            stratified = False
            wind_value = None
            light_value = None
            raw_light_value = None
            ph_value = None
            tss_value = None

            if self.env.temp_forcing_mode in ("series", "series_interpolate", "mean_range", "constant"):
                epi_temp, hypo_temp, stratified = self.env.get_temperature_pair(t)
                if (epi_temp is None or hypo_temp is None) and self.env.temp_epi_series:
                    epi_temp = self.env._get_series_value(self.env.temp_epi_series, t)
                    hypo_temp = (
                        self.env._get_series_value(self.env.temp_hypo_series, t)
                        if self.env.temp_hypo_series else epi_temp
                    )
                if self.env.linked_pair and self.env.link_vseg == "hypo" and self.env.temp_hypo_series:
                    # A linked hypolimnion segment with its own HypoTempLoads
                    # runs on them (TTemperature.CalculateLoad, State.inc
                    # :7644-7658); without, on its own temperature loading.
                    raw_hypo = self.env.raw_temperature_pair(t)[1]
                    if raw_hypo is None:
                        raw_hypo = self.env._get_series_value(self.env.temp_hypo_series, t)
                    epi_temp = hypo_temp = raw_hypo
                if epi_temp is not None and hypo_temp is not None:
                    # Manual 3.4's onset/overturn hysteresis, not a fresh
                    # per-day threshold -- see Environment.update_stratification.
                    was_stratified = self.env.is_stratified
                    stratified = self.env.update_stratification(epi_temp, hypo_temp, t)
                    if was_stratified and not stratified:
                        if self.hypo_env is not None:
                            _hypolimnion.overturn(self)
                        self.env.recompute_mean_discharge(t)
                    if stratified and not was_stratified and self.two_segments and self.env.use_bathymetry:
                        _hypolimnion.initiate(self, t)
                    if not stratified:
                        hypo_temp = epi_temp
                if epi_temp is not None:
                    target = self._find_driver("temperature", "temperature")
                    if target is not None:
                        target.value = epi_temp
            # Ice cover (manual 3.6-3.7): below the site's freezing
            # threshold (0 deg C flowing, 3 deg C standing -- riffle/pool
            # habitat is the only signal this repo has for "flowing"),
            # light transmission drops to 15% and wind is set to 0. Real
            # Windows Jesup/the optional Finnish study output confirms both -- see CLAUDE.md
            # 5.19. Without a temperature reading there is no ice-cover
            # signal, so nothing is gated.
            # Packet W1: one ice signal (aquatox.ice) -- Windows' test on
            # epi_temp, or the dates/series source when it covers today.
            under_ice = _ice.is_ice(self.env, epi_temp)
            ice_transmission = _ice.light_transmission(self.env) if under_ice else 1.0

            # A linked hypolimnion segment: no wind (State.inc :7777), and its
            # light takes no ice factor (State.inc :7722, epilimnion only).
            linked_hypo = self.env.linked_pair and self.env.link_vseg == "hypo"
            if linked_hypo:
                ice_transmission = 1.0
            if self.env.wind_forcing_mode in ("default_series", "time_varying", "constant"):
                wind_value = 0.0 if (under_ice or linked_hypo) else self.env.get_wind(t)
                if wind_value is not None:
                    target = self._find_driver("wind", "wind loading")
                    if target is not None:
                        target.value = wind_value
            if self.env.light_forcing_mode in ("constant", "mean_range", "time_varying"):
                light_value = self.env.get_light(t)
                raw_light_value = light_value
                if light_value is not None:
                    light_value *= ice_transmission
                    history = self.env.daily_light_history
                    history[t.toordinal()] = light_value
                    for day in [d for d in history if d < t.toordinal() - 4]:
                        del history[day]
                    target = self._find_driver("light", "light")
                    if target is not None:
                        target.value = light_value
            if self.env.ph_forcing_mode == "calculated":
                ph_value = self.env.calculated_ph(self.state_vars)
                target = self._find_driver("ph", "ph")
                if target is not None:
                    target.value = ph_value
            elif self.env.ph_forcing_mode in ("constant", "time_varying"):
                ph_value = self.env.get_ph(t)
                if ph_value is not None:
                    target = self._find_driver("ph", "ph")
                    if target is not None:
                        target.value = ph_value
            if self.env.inorganic_solids_mode == "tss":
                tss_value = self.env.get_tss(t)
                if tss_value is not None:
                    for sv in self.state_vars:
                        name = sv.name.lower()
                        if name == "tss" or ("susp" in name and "solid" in name) or "total suspended" in name:
                            sv.value = tss_value
                            break

            if self.hypo_env is not None:
                raw_hypo = self.env.raw_temperature_pair(t)[1]
                if light_value is not None and ice_transmission <= 0.0:
                    # A series' 0 transmission: the hypolimnion's light is
                    # the uncovered day's (no division by zero).
                    _hypolimnion.set_drivers(self, t, epi_temp, raw_hypo, raw_light_value, 1.0)
                else:
                    _hypolimnion.set_drivers(self, t, epi_temp, raw_hypo, light_value, ice_transmission)
                # The hypolimnion's light history is its own: TLight takes
                # the ice-cover factor in the epilimnion only.
                if light_value is not None:
                    raw_light = light_value / ice_transmission if ice_transmission > 0 else raw_light_value
                    history = self.hypo_env.daily_light_history
                    history[t.toordinal()] = raw_light
                    for day in [d for d in history if d < t.toordinal() - 4]:
                        del history[day]
                self.env.vert_dispersion = _hypolimnion.vertical_dispersion(
                    self.env, t, self.env.water_flows(t, dt_days)[1]
                )

            # 1) record outputs for the *current*, not-yet-stepped state.
            # Windows AQUATOX's own reference exports report one row per day
            # from FirstDay to LastDay *inclusive* -- N+1 rows for an N-day
            # period, confirmed against Lake Jesup (2393 rows, 2392-day span)
            # and the optional Finnish study (730 rows, 729-day span) -- with the first row
            # being the bare initial condition, not a row already one step
            # advanced. Recording before integrating, and only stopping once
            # t has reached time_end, reproduces exactly that: see CLAUDE.md
            # 5.19/5.11 for the mismatch this fixed.
            if self.env.diagenesis is not None and not self._outputs:
                # Windows' first row already carries CalculateSOD's SOD and
                # steady-state layer 1 (CLAUDE.md 5.61).
                from .diagenesis import calculate_sod as _calculate_sod

                _calculate_sod(self.env.diagenesis, self.state_vars, self.env,
                               self.solver.relative_error)
            inflow, outflow = self.env.water_flows(t, dt_days)  # m^3/day

            snapshot = {
                sv.name: sv.value * self.env.areal_output_factor(sv) if _is_areal(sv) else sv.value
                for sv in self.state_vars
            }
            # Report the epilimnion volume while stratified, not the site
            # total (manual 3.1/3.4, packet G2). The total volume itself is
            # unaffected -- self.env.volume keeps integrating the whole
            # site's mass balance, exactly as every other process still
            # reads it; this only changes what gets written to the output
            # row. Verified against the real the optional Finnish study reference: Windows'
            # own reported volume sits at the full 831,600,000 m3 for most
            # of the run, then drops to 87.680% for a single stratified
            # window whose dates match its own SinkToHypo columns exactly
            # (CLAUDE.md 5.19/5.14) -- env.epilimnion_volume() reproduces
            # that fraction (0.876800...) to six significant figures on the
            # same real run, confirming eq. (11)'s volume_fraction is what
            # Windows' own "Water Vol" column reports once stratified, not
            # a separate quantity.
            snapshot["volume_m3"] = (
                self.env.epilimnion_volume() if stratified else self.env.volume
            )
            # Reported like Windows' InflowH2O/DischH2O: the epilimnion's share
            # while stratified (TVolume.DeltaVolume; CLAUDE.md 5.56).
            snapshot["inflow_m3_per_day"] = inflow * self.env.epilimnion_flow_share(self.env.strat_inflow, stratified)
            snapshot["outflow_m3_per_day"] = outflow * self.env.epilimnion_flow_share(self.env.strat_outflow, stratified)
            if self.env.temp_forcing_mode in ("series", "series_interpolate", "mean_range", "constant"):
                snapshot["Temperature_Epilimnion"] = epi_temp
                snapshot["Temperature_Hypolimnion"] = hypo_temp
                snapshot["Temperature_Stratified"] = stratified
            snapshot["wind_m_s"] = wind_value
            snapshot["light_ly_d"] = light_value
            snapshot["ph"] = ph_value
            snapshot["tss_mg_l"] = tss_value
            snapshot["Inorg. Sed."] = self.env.inorganic_sediment(t, self.state_vars)
            if self.env.sed_layers is not None:
                from .sediment_layers import output_values as _sed_output, update_sed_data as _update

                if not self._outputs:
                    _update(self.env.sed_layers, self.state_vars, self.env)
                snapshot.update(_sed_output(self.env.sed_layers))
            if self.env.diagenesis is not None:
                # Of the last derivative evaluation; 0 on the first row,
                # as in Windows' output (CLAUDE.md 5.61).
                from .diagenesis import output_values as _diagenesis_output

                snapshot.update(_diagenesis_output(self.env.diagenesis))
            # The "(ppb)" columns of toxicants in carriers (KineticPPB;
            # CLAUDE.md 5.81), averaged like any other number.
            from .toxicant import output_columns as _tox_output
            snapshot.update(_tox_output(self.state_vars))
            interval_snapshots.append(snapshot)
            if self.hypo_env is not None:
                self.hypo_outputs.append((t, {sv.name: sv.value for sv in self.hypo_vars}))
            if day_index % store_steps == 0 or t >= time_end:
                self._instant_outputs.append((t, snapshot))
                if average and len(interval_snapshots) > 1 and len(interval_trace) > 1:
                    state_means = {}
                    for i, sv in enumerate(self.state_vars):
                        mean = _trapezoid_mean(interval_trace, i)
                        state_means[sv.name] = (
                            mean * self.env.areal_output_factor(sv) if _is_areal(sv) else mean
                        )
                    self._outputs.append((t, _averaged_row(interval_snapshots, state_means)))
                else:
                    self._outputs.append((t, snapshot))
                interval_snapshots = [snapshot]
                interval_trace = []
                interval_offset = 0.0

            # Packet H1: opt-in algal budget diagnostics, computed from the
            # exact live env/state_vars this reporting day's real
            # integration is about to use -- see the field's own docstring.
            if self.algal_diagnostics_target is not None:
                from .algae import plant_net_rate as _plant_net_rate
                from .state import Plant as _Plant

                target = next(
                    (
                        sv for sv in self.state_vars
                        if isinstance(sv, _Plant) and sv.name == self.algal_diagnostics_target
                    ),
                    None,
                )
                if target is not None:
                    terms: Dict[str, float] = {}
                    # This moment's predation for rates_pct (packet H10).
                    if self.env.food_web is not None:
                        self.env.food_web_rates = self.env.food_web.compute_rates(
                            t, dt_days, self.env, self.state_vars
                        )
                    _plant_net_rate(target, t, dt_days, self.env, self.state_vars, diagnostics=terms)
                    self.algal_diagnostics.append((t, terms))

            if self.animal_diagnostics_target is not None:
                from .animals import animal_net_rate as _animal_net_rate
                from .state import Animal as _Animal

                target = next(
                    (
                        sv for sv in self.state_vars
                        if isinstance(sv, _Animal) and sv.name == self.animal_diagnostics_target
                    ),
                    None,
                )
                if target is not None:
                    terms = {}
                    fw_rates: Dict[str, float] = {}
                    if self.env.food_web is not None:
                        fw_rates = self.env.food_web.compute_rates(t, dt_days, self.env, self.state_vars)
                    _animal_net_rate(target, t, dt_days, self.env, self.state_vars, diagnostics=terms)
                    fw = self.env.food_web
                    consumption = fw.last_consumption.get(target.name, 0.0) if fw is not None else 0.0
                    defecation = fw.last_defecation.get(target.name, 0.0) if fw is not None else 0.0
                    # rates[target] = (consumption - defecation) - predation
                    predation = (consumption - defecation) - fw_rates.get(target.name, 0.0)
                    terms.update({
                        "Consumption": consumption,
                        "Defecation": defecation,
                        "Predation": predation,
                    })
                    self.animal_diagnostics.append((t, terms))

            if self.on_day is not None:
                self.on_day(self, t)

            if t >= time_end:
                break

            # 2) integrate the state variables from t to t + dt_days. For
            # every volume method this now includes the Water Volume state
            # variable itself (manual eq. 3, Table 3): each method's rate()
            # is a genuine, if sometimes trivial, rate law -- see the
            # WaterVolume docstring in aquatox/state.py.
            trace = [] if (average or track_sed) else None
            yield t, dt_days, trace
            if track_sed and trace:
                self._record_inorg_sed(t, trace)
            if trace and average:
                if interval_trace:
                    trace = trace[1:]   # the day's start is the last day's end
                interval_trace.extend((interval_offset + p, y) for p, y in trace)
                interval_offset += dt_days
            if volume_sv is not None:
                self.env.volume = volume_sv.value
            else:
                self.env.volume += (inflow - outflow - self.env.evaporation(t)) * dt_days
            if self.hypo_env is not None:
                self.hypo_env.volume = self.env.volume

            # 3) advance time
            t = t + timedelta(days=dt_days)
            day_index += 1

    def _record_inorg_sed(self, t: Date, trace) -> None:
        """UpdateSedConcs after every accepted step of one integrate call:
        InorgSedConc on the step's end states at the step's end time."""
        saved = [sv.value for sv in self.state_vars]
        start = day_number(t)
        try:
            for offset, y in trace[1:]:
                for sv, value in zip(self.state_vars, y):
                    sv.value = value
                when = t + timedelta(days=offset)
                self.env.record_inorg_sed(start + offset, self.env.inorganic_sediment(when, self.state_vars))
        finally:
            for sv, value in zip(self.state_vars, saved):
                sv.value = value

    def output_results(self) -> List[Tuple[Date, Dict[str, float]]]:
        """The rows as Windows reports them: averaged over each reporting
        interval when the file's AverageOutput is on (CLAUDE.md 5.65)."""
        return list(self._outputs)

    def instantaneous_results(self) -> List[Tuple[Date, Dict[str, float]]]:
        """The rows at their own instant, whatever AverageOutput says."""
        return list(self._instant_outputs)


def _food_dilution_active(state_vars) -> bool:
    """Whether any animal's FoodDilution can depart from 1: a guild that
    Windows dilutes and Sorting below 1 (animal.inc :1426-1465)."""
    from .foodweb import DILUTED_GUILDS
    for sv in state_vars:
        params = getattr(sv, "params", None)
        guild = getattr(params, "guild_taxa", None)
        sorting = getattr(params, "sorting", None)
        if guild in DILUTED_GUILDS and (sorting if sorting is not None else 0.0) < 1.0:
            return True
    return False


#: Row keys that hold the forcing in effect during the interval: the
#: port holds a driver for the whole reporting day, as Windows does
#: (TLoadings.GetLoad truncates time to the day; CLAUDE.md 5.65).
_INTERVAL_KEYS = frozenset({
    "Temperature_Epilimnion", "Temperature_Hypolimnion", "Temperature_Stratified",
    "wind_m_s", "light_ly_d", "ph", "tss_mg_l", "Inorg. Sed.",
    "inflow_m3_per_day", "outflow_m3_per_day",
})


def _trapezoid_mean(trace, index: int) -> float:
    """Time average of state ``index`` over a trace of (time, states)."""
    total = 0.0
    for (t0, y0), (t1, y1) in zip(trace, trace[1:]):
        total += (y0[index] + y1[index]) / 2.0 * (t1 - t0)
    span = trace[-1][0] - trace[0][0]
    return total / span if span > 0 else trace[-1][1][index]


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _averaged_row(snapshots: List[Dict[str, float]],
                  state_means: Dict[str, float]) -> Dict[str, float]:
    """TStates.WriteResults with AverageOutput over one storage interval,
    given the daily instants from its start to its end: each state
    variable's trapezoidal mean over the sub-steps; each forcing the mean of
    the daily values in effect (the first for a flag); any other number the
    trapezoidal mean of the daily instants. CLAUDE.md 5.65, 5.67."""
    current = snapshots[-1]
    days = snapshots[:-1]
    row: Dict[str, float] = {}
    for key, value in current.items():
        if key in state_means:
            row[key] = state_means[key]
        elif key in _INTERVAL_KEYS:
            held = [s.get(key) for s in days]
            numbers = [v for v in held if _is_number(v)]
            row[key] = sum(numbers) / len(numbers) if numbers and len(numbers) == len(held) else held[0]
        elif all(_is_number(s.get(key)) for s in snapshots):
            values = [s[key] for s in snapshots]
            row[key] = (sum(values) - (values[0] + values[-1]) / 2.0) / (len(values) - 1)
        else:
            row[key] = value
    return row


def simulate_water_volume(
    env: Environment,
    time_start: Date | None = None,
    time_end: Date | None = None,
    dt_days: float = 1.0,
) -> List[Tuple[Date, Dict[str, float]]]:
    series_keys = set(env.inflow_series.keys()) | set(env.outflow_series.keys())
    if not series_keys:
        return []

    if time_start is None:
        time_start = min(series_keys)
    if time_end is None:
        time_end = max(series_keys)

    t = time_start
    outputs: List[Tuple[Date, Dict[str, float]]] = []
    while t <= time_end:
        inflow = env.get_inflow(t)
        outflow = env.get_outflow(t)
        env.volume += (inflow - outflow) * dt_days
        outputs.append(
            (
                t,
                {
                    "volume_m3": env.volume,
                    "inflow_m3_per_day": inflow,
                    "outflow_m3_per_day": outflow,
                },
            )
        )
        t = t + timedelta(days=dt_days)
    return outputs


# Bound once, not per call (packet P1.2, item 3); at the end of the module so
# that circular imports resolve whichever module is loaded first.
from . import classify as _c  # noqa: E402
from . import loadings as _ld  # noqa: E402
from . import modes as _modes  # noqa: E402
from . import state as _state  # noqa: E402
