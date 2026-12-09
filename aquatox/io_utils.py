# aquatox/io_utils.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# It follows the AQUATOX Release 3.2 Delphi source: animal.inc, aquaobj.pas, global.pas, loading.inc, State.inc.
# AQUATOX: Copyright (c) 2005-2018, Eco Modeling and Warren Pinnacle Consulting, Inc. (CPL-1.0).
# Translation, changes and new code: Copyright (c) 2026 University of Eastern Finland and contributors (CPL-1.0).
from __future__ import annotations
from datetime import datetime, timedelta
from pathlib import Path
import json
import re
from typing import Dict

from .core import Environment
from .state import (
    StateVariable, Nutrient, Detritus, Plant, Animal, Biota,
    Ammonia, Nitrate, Phosphorus, Oxygen, CarbonDioxide, Toxicant,
    EnvironmentalDriver, InorganicSolids, SedimentBed, WaterVolume, Chemical,
    PlantParams, AnimalParams, ChemicalParams, AnimalToxRecord, PlantToxRecord,
    is_areal,
)
from . import prompts as _prompts
from . import classify as _classify
from . import loadings as _loadings
from . import diagenesis as _diagenesis
from . import sediment_layers as _sediment_layers
from . import stratification as _stratification
from .setup_record import parse_setup_record
from .linked import refuse_linked_study

# Dates carry no meaning for a loading the file gives as a constant, but
# Environment expresses every forcing as a dated series and returns the single
# value of a one-entry series for any date. A constant loading is therefore
# stored as a one-entry series anchored on the simulation's first day, or on
# this sentinel when the file has no SetupRecord.
_CONSTANT_ANCHOR = datetime(1899, 12, 30)

class ScenarioIO:
    @staticmethod
    def load_initial_conditions(
        file: str,
        food_web_path: str | None = None,
        interactive: bool = False,
    ) -> tuple[Environment, list[StateVariable]]:
        """Load a scenario exported by the Windows AQUATOX GUI.

        The file carries the model, the parameters, the forcing-mode flags and
        the run control, so by default nothing is asked. Pass
        ``interactive=True`` to choose the forcing modes by hand and to be
        prompted for anything the file omits.
        """
        _prompts.enable(interactive)
        path = Path(file)
        if not path.exists():
            raise FileNotFoundError(
                f"Scenario file not found: {file}. This must be a .txt export "
                "from the Windows AQUATOX GUI."
            )
        text = path.read_text(encoding="utf-8", errors="ignore")
        refuse_linked_study(text, path)
        return ScenarioIO.load_from_text(text, food_web_path=food_web_path)

    @staticmethod
    def load_from_text(
        text: str,
        food_web_path: str | None = None,
    ) -> tuple[Environment, list[StateVariable]]:
        """``load_initial_conditions`` on an export's text: a single-segment
        study, or one segment of a linked study as ``aquatox.linked``
        assembles it."""
        setup = parse_setup_record(text)
        chemicals = ScenarioIO.parse_chemicals(text)
        # Parsed once and reused: the state records carry the loadings the
        # environment's water balance needs, and re-walking a 1 MB export for
        # each of them is pure waste.
        records = ScenarioIO._parse_state_records(text, chemicals=chemicals, setup=setup)

        env = ScenarioIO._build_environment(text, records=records, setup=setup)
        env.setup = setup
        env.chemicals = chemicals
        state_vars = [ScenarioIO._make_state_var(record) for record in records]
        env.sed_layers = _sediment_layers.parse(text)
        if _diagenesis.is_included(state_vars):
            from .parameters import parse_generic_parameters

            env.diagenesis = _diagenesis.DiagenesisModel(
                params={
                    key: p.value for key, p in parse_generic_parameters(text).items()
                    if p.value is not None
                },
                steady_state=ScenarioIO._find_str(
                    text, r'"Diagenesis_Steady_State":\s*(TRUE|FALSE)'
                ) == "TRUE",
            )
        if not state_vars:
            state_vars = ScenarioIO._prompt_state_variables()
        if env.inorganic_solids_mode == "tss" and env.tss_initial is not None:
            ScenarioIO._apply_tss_initial(state_vars, env.tss_initial)
        ScenarioIO._attach_plant_params(text, state_vars)
        ScenarioIO._attach_animal_params(text, state_vars)
        ScenarioIO._attach_tox_records(text, state_vars)
        # Areal variables are held in g/m3, as AQUATOX's source holds them
        # (Convert_Initial_Condition_Units); output converts back. 5.49.
        factor = env.areal_to_volumetric()
        for sv in state_vars:
            # The file's InitialCond, in the file's units (g/m2 for areal
            # variables): DailyBurial compares against it (5.80).
            sv.initial_condition = sv.value
            if is_areal(sv):
                sv.value *= factor
        # TO2Obj.NoLoadOrWash (CLAUDE.md 5.86).
        flag = ScenarioIO._find_str(text, r'"TO2Obj":\s*\{[^{]*?"NoLoadOrWash":\s*(TRUE|FALSE)')
        if flag == "TRUE":
            from .state import Oxygen as _Oxygen
            for sv in state_vars:
                if isinstance(sv, _Oxygen):
                    sv.no_load_or_wash = True
        # A toxicant in a carrier is held in ug/L, from the file's ppb and
        # the converted carrier (CLAUDE.md 5.81).
        from . import toxicant as _toxicant
        _toxicant.convert_initial_conditions(state_vars)
        # Nitrate/phosphate entered as Total N / Total P (CLAUDE.md 5.50).
        from . import nutrient_cycling as _nutrient_cycling
        _nutrient_cycling.apply_total_nutrient_ic(env, state_vars)

        food_web = ScenarioIO._parse_foodweb_from_scenario(text)
        if food_web is None:
            resolved_food_web = None
            if food_web_path:
                resolved_food_web = Path(food_web_path)
            else:
                default_path = Path.cwd() / "AQ_Species_Models.cn"
                if default_path.exists():
                    resolved_food_web = default_path

            if resolved_food_web and resolved_food_web.exists():
                from .foodweb import FoodWeb

                food_web = FoodWeb.from_interspecies_csv(str(resolved_food_web))

        env.food_web = food_web
        return env, state_vars

    @staticmethod
    def _build_environment(text: str, records=None, setup=None) -> Environment:
        if records is None:
            records = ScenarioIO._parse_state_records(text, setup=setup)
        area = ScenarioIO._find_float(text, r'"SurfArea":\s*([-\d.E+]+)')
        depth_mean = ScenarioIO._find_float(text, r'"ICZMean":\s*([-\d.E+]+)')
        depth_max = ScenarioIO._find_float(text, r'"ZMax":\s*([-\d.E+]+)')
        evap_m3_per_day = ScenarioIO._parse_evaporation(text, area)
        evap_series = ScenarioIO._parse_evaporation_series(text)
        mean_discharge = ScenarioIO._find_float(text, r'"MeanDischarge":\s*([-\d.E+]+)') or 0.0
        # Light extinction coefficients of eq. (41), from the site record
        # (CLAUDE.md 5.46: every bundled study writes them, and three of six
        # differ from Table 7's WaterExtinction default).
        water_extinction = ScenarioIO._find_float(text, r'"ECoeffWater":\s*([-\d.E+]+)')
        ecoeff_sed = ScenarioIO._find_float(text, r'"ECoeffSED":\s*([-\d.E+]+)')
        ecoeff_dom = ScenarioIO._find_float(text, r'"ECoeffDOM":\s*([-\d.E+]+)')
        ecoeff_pom = ScenarioIO._find_float(text, r'"ECoeffPOM":\s*([-\d.E+]+)')
        shape_parameter = ScenarioIO._find_float(text, r'"P_Shape":\s*([-\d.E+]+)')
        use_bathymetry_raw = ScenarioIO._find_str(text, r'"UseBathymetry":\s*(TRUE|FALSE)')
        use_bathymetry = True if use_bathymetry_raw is None else use_bathymetry_raw == "TRUE"
        encl_wall_area = ScenarioIO._find_float(text, r'"EnclWallArea":\s*([-\d.E+]+)') or 0.0
        pct_riffle = ScenarioIO._find_float(text, r'"PctRiffle":\s*([-\d.E+]+)') or 0.0
        pct_pool = ScenarioIO._find_float(text, r'"PctPool":\s*([-\d.E+]+)') or 0.0
        site_length_km = ScenarioIO._find_float(text, r'"SiteLength":\s*([-\d.E+]+)')
        max_zmix = (
            _stratification.max_mixing_depth(site_length_km)
            if site_length_km is not None
            else None
        )
        latitude = ScenarioIO._find_float(text, r'"Latitude":\s*([-\d.E+]+)')
        canopy_fraction = ScenarioIO._find_float(text, r'"Shade":\s*([-\d.E+]+)') or 0.0
        remin_block = ScenarioIO._extract_named_block(text, "ReminRecord")
        decay_max_lab = None
        colonize_max = None
        remin_t_opt = None
        remin_t_max = None
        remin_ph_min = None
        remin_ph_max = None
        k_nitri = None
        k_denitri = None
        k_denitri_bot = None
        n2org_lab = None
        p2org_lab = None
        n2org_refr = None
        p2org_refr = None
        o2_biomass = None
        o2n = None
        k_sed = None
        n2org_diss_lab = None
        p2org_diss_lab = None
        n2org_diss_refr = None
        p2org_diss_refr = None
        if remin_block is not None:
            decay_max_lab = ScenarioIO._find_float(remin_block, r'"DecayMax_Lab":\s*([-\d.E+]+)')
            colonize_max = ScenarioIO._find_float(remin_block, r'"DecayMax_Refr":\s*([-\d.E+]+)')
            remin_t_opt = ScenarioIO._find_float(remin_block, r'"TOpt":\s*([-\d.E+]+)')
            remin_t_max = ScenarioIO._find_float(remin_block, r'"TMax":\s*([-\d.E+]+)')
            remin_ph_min = ScenarioIO._find_float(remin_block, r'"pHMin":\s*([-\d.E+]+)')
            remin_ph_max = ScenarioIO._find_float(remin_block, r'"pHMax":\s*([-\d.E+]+)')
            n2org_lab = ScenarioIO._find_float(remin_block, r'"N2OrgLab":\s*([-\d.E+]+)')
            p2org_lab = ScenarioIO._find_float(remin_block, r'"P2OrgLab":\s*([-\d.E+]+)')
            n2org_refr = ScenarioIO._find_float(remin_block, r'"N2Org_Refr":\s*([-\d.E+]+)')
            p2org_refr = ScenarioIO._find_float(remin_block, r'"P2Org_Refr":\s*([-\d.E+]+)')
            k_sed = ScenarioIO._find_float(remin_block, r'"KSed":\s*([-\d.E+]+)')
            o2n = ScenarioIO._find_float(remin_block, r'"O2N":\s*([-\d.E+]+)')
            o2_biomass = ScenarioIO._find_float(remin_block, r'"O2Biomass":\s*([-\d.E+]+)')
            n2org_diss_lab = ScenarioIO._find_float(remin_block, r'"N2OrgDissLab":\s*([-\d.E+]+)')
            p2org_diss_lab = ScenarioIO._find_float(remin_block, r'"P2OrgDissLab":\s*([-\d.E+]+)')
            n2org_diss_refr = ScenarioIO._find_float(remin_block, r'"N2OrgDissRefr":\s*([-\d.E+]+)')
            p2org_diss_refr = ScenarioIO._find_float(remin_block, r'"P2OrgDissRefr":\s*([-\d.E+]+)')
            k_nitri = ScenarioIO._find_float(remin_block, r'"KNitri":\s*([-\d.E+]+)')
            k_denitri_bot = ScenarioIO._find_float(remin_block, r'"KDenitri_Bot":\s*([-\d.E+]+)')
            k_denitri_wat = ScenarioIO._find_float(remin_block, r'"KDenitri_Wat":\s*([-\d.E+]+)')
            # AQUATOX's source uses KDenitri_Wat only; the bottom term was
            # removed ("Denitrification 5-17-11"). CLAUDE.md 5.50 corrects
            # 5.17's sum of the two. KDenitri_Bot is kept on the Environment
            # only so a calibration vector can read and write it (CAL1.1).
            k_denitri = k_denitri_wat
        volume_record = ScenarioIO._water_volume_record(records)
        # The water volume's own InitialCond, not the SiteRecord's
        # StaticVolume: the two agree on five of the six bundled scenarios,
        # but Skensved's StaticVolume is 0 while its state variable's
        # InitialCond is 38.5 -- see manual 3.1 and CLAUDE.md 5.11.
        volume = volume_record.get("initial") if volume_record is not None else None
        if volume is None:
            volume = ScenarioIO._find_float(text, r'"StaticVolume":\s*([-\d.E+]+)')
        site_type_raw = ScenarioIO._find_float(text, r'"SiteType":\s*(\d+)')
        site_type = int(site_type_raw) if site_type_raw is not None else 3
        volume_method = ScenarioIO._volume_method(text, site_type)
        inflow_series, outflow_series, known_volume_series = (
            ScenarioIO._parse_water_volume(
                records, ScenarioIO._constant_anchor(setup), evap_m3_per_day,
                volume_method,
            )
        )
        temp_epi_series, temp_hypo_series = ScenarioIO._parse_temperature_series(text)
        temp_epi_const, temp_hypo_const = ScenarioIO._parse_temperature_constants(text)
        temp_epi_mean, temp_epi_range, temp_hypo_mean, temp_hypo_range = (
            ScenarioIO._parse_temperature_mean_range(text)
        )
        wind_series = ScenarioIO._parse_wind_series(text)
        wind_constant = ScenarioIO._parse_wind_constant(text)
        wind_mean = ScenarioIO._parse_wind_mean(text)
        wind_use_constant = ScenarioIO._parse_wind_use_constant(text)
        light_series = ScenarioIO._parse_light_series(text)
        light_constant = ScenarioIO._parse_light_constant(text)
        light_mean, light_range = ScenarioIO._parse_light_mean_range(text)
        light_use_constant = ScenarioIO._parse_light_use_constant(text)
        ph_series = ScenarioIO._parse_ph_series(text)
        ph_constant = ScenarioIO._parse_ph_constant(text)
        ph_use_constant = ScenarioIO._parse_ph_use_constant(text)
        tss_series = ScenarioIO._parse_tss_series(text)
        tss_constant = ScenarioIO._parse_tss_constant(text)
        tss_initial = ScenarioIO._parse_tss_initial(text)
        tss_use_constant = ScenarioIO._parse_tss_use_constant(text)
        driver_mult = ScenarioIO._parse_driver_mults(text)
        if ScenarioIO._driver_no_user_load(text, "Temperature"):
            temp_epi_series, temp_hypo_series = {}, {}
        if ScenarioIO._driver_no_user_load(text, "Light"):
            light_series, light_use_constant = {}, False
        temp_forcing_mode = ScenarioIO._choose_temperature_mode(
            temp_epi_series,
            temp_hypo_series,
            temp_epi_mean,
            temp_epi_range,
            temp_hypo_mean,
            temp_hypo_range,
        )
        wind_forcing_mode = ScenarioIO._choose_wind_mode(
            wind_series,
            wind_constant,
            wind_mean,
            wind_use_constant,
        )
        light_forcing_mode = ScenarioIO._choose_light_mode(
            light_series,
            light_constant,
            light_mean,
            light_range,
            light_use_constant,
        )
        ph_forcing_mode = ScenarioIO._choose_ph_mode(
            ph_series,
            ph_constant,
            ph_use_constant,
        )
        ph_block = next(
            (b for b in ScenarioIO._extract_state_blocks(text)
             if ScenarioIO._find_str(b, r'"PName\^":\s*"([^"]+)"') == "pH"),
            None,
        )
        if ph_block is not None and ScenarioIO._find_str(
            ph_block, r'"NoUserLoad":\s*(TRUE|FALSE)'
        ) == "TRUE":
            # TpHObj.CalculateLoad computes pH when the user gives none
            # (CLAUDE.md 5.63); the file's ConstLoad is then unused.
            ph_forcing_mode = "calculated"
        alk_match = re.search(r'"TphObj":.*?"alkalinity":\s*([-\d.E+]+)', text, re.DOTALL)
        alkalinity = float(alk_match.group(1)) if alk_match else None
        inorganic_mode, tss_forcing_mode = ScenarioIO._choose_inorganic_solids_mode(
            tss_series,
            tss_constant,
            tss_use_constant,
        )

        if volume is None:
            volume = ScenarioIO._prompt_float("Enter lake volume (m^3): ")
        if area is None:
            area = ScenarioIO._prompt_float("Enter surface area (m^2): ")
        if depth_mean is None:
            depth_mean = ScenarioIO._prompt_float("Enter mean depth (m): ")
        if depth_max is None:
            depth_max = ScenarioIO._prompt_float("Enter max depth (m): ")
        if not inflow_series and volume_method != "manning":
            inflow_series = ScenarioIO._prompt_series("inflow")
        if not outflow_series and volume_method in ("dynamic", "manning"):
            outflow_series = ScenarioIO._prompt_series("outflow")
        if temp_forcing_mode == "mean_range":
            if temp_epi_mean is None:
                temp_epi_mean = ScenarioIO._prompt_float("Enter epilimnion temp mean (deg C): ")
            if temp_epi_range is None:
                temp_epi_range = ScenarioIO._prompt_float("Enter epilimnion temp range (deg C): ")
            if temp_hypo_mean is None:
                temp_hypo_mean = ScenarioIO._prompt_float("Enter hypolimnion temp mean (deg C): ")
            if temp_hypo_range is None:
                temp_hypo_range = ScenarioIO._prompt_float("Enter hypolimnion temp range (deg C): ")
        if wind_forcing_mode == "constant" and wind_constant is None:
            wind_constant = ScenarioIO._prompt_float("Enter constant wind loading (m/s): ")
        if wind_forcing_mode == "default_series":
            if wind_mean is None:
                wind_mean = ScenarioIO._prompt_float(
                    "Enter mean wind value (m/s) for default time series: "
                )
            else:
                prompt = f"Use mean wind value from file ({wind_mean} m/s)? [Y/n]: "
                while True:
                    raw = _prompts.ask(prompt).strip().lower()
                    if raw in ("", "y", "yes"):
                        break
                    if raw in ("n", "no"):
                        wind_mean = ScenarioIO._prompt_float(
                            "Enter mean wind value (m/s) for default time series: "
                        )
                        break
                    _prompts.note("Enter y or n.")
        if wind_forcing_mode == "time_varying" and not wind_series:
            wind_series = ScenarioIO._prompt_time_series(
                "wind",
                "Wind value per day (m/s): ",
            )
        if light_forcing_mode == "constant" and light_constant is None:
            light_constant = ScenarioIO._prompt_float("Enter constant light loading (Ly/d): ")
        if light_forcing_mode == "mean_range":
            if light_mean is None:
                light_mean = ScenarioIO._prompt_float("Enter mean light value (Ly/d): ")
            if light_range is None:
                light_range = ScenarioIO._prompt_float("Enter light range (Ly/d): ")
        if light_forcing_mode == "time_varying" and not light_series:
            light_series = ScenarioIO._prompt_time_series(
                "light",
                "Light value per day (Ly/d): ",
            )
        if ph_forcing_mode == "constant" and ph_constant is None:
            ph_constant = ScenarioIO._prompt_float("Enter constant pH: ")
        if ph_forcing_mode == "time_varying" and not ph_series:
            ph_series = ScenarioIO._prompt_time_series(
                "pH",
                "pH value per day: ",
            )
        if inorganic_mode == "tss":
            if tss_forcing_mode == "constant" and tss_constant is None:
                tss_constant = ScenarioIO._prompt_float("Enter constant TSS (mg/L): ")
                if tss_initial is None:
                    tss_initial = tss_constant
            if tss_forcing_mode == "time_varying":
                if tss_initial is None:
                    tss_initial = ScenarioIO._prompt_float("Enter initial TSS (mg/L): ")
                if not tss_series:
                    tss_series = ScenarioIO._prompt_time_series(
                        "TSS",
                        "TSS value per day (mg/L): ",
                    )

        return Environment(
            volume=volume,
            area=area,
            depth_mean=depth_mean,
            depth_max=depth_max,
            inflow_series=inflow_series,
            outflow_series=outflow_series,
            volume_method=volume_method,
            known_volume_series=known_volume_series,
            site_type=site_type,
            site_length_km=site_length_km,
            channel_slope=ScenarioIO._find_float(text, r'"Channel_Slope":\s*([-\d.E+]+)'),
            manning_coeff=ScenarioIO._manning_coeff(text),
            strat_automatically=ScenarioIO._find_str(text, r'"StratAutomatically":\s*(TRUE|FALSE)') != "FALSE",
            strat_dates=ScenarioIO._strat_dates(text),
            sed_model_included='"TBottomSediment"' in text,
            evap_m3_per_day=evap_m3_per_day,
            evap_series=evap_series,
            mean_discharge=mean_discharge,
            water_extinction=water_extinction,
            ecoeff_sed=ecoeff_sed,
            ecoeff_dom=ecoeff_dom,
            ecoeff_pom=ecoeff_pom,
            temp_epi_series=temp_epi_series,
            temp_hypo_series=temp_hypo_series,
            temp_epi_constant=temp_epi_const,
            temp_hypo_constant=temp_hypo_const,
            temp_epi_mean=temp_epi_mean,
            temp_epi_range=temp_epi_range,
            temp_hypo_mean=temp_hypo_mean,
            temp_hypo_range=temp_hypo_range,
            temp_forcing_mode=temp_forcing_mode,
            wind_series=wind_series,
            wind_constant=wind_constant,
            wind_mean=wind_mean,
            wind_forcing_mode=wind_forcing_mode,
            light_series=light_series,
            light_constant=light_constant,
            light_mean=light_mean,
            light_range=light_range,
            light_forcing_mode=light_forcing_mode,
            ph_series=ph_series,
            ph_constant=ph_constant,
            ph_forcing_mode=ph_forcing_mode,
            alkalinity=alkalinity,
            tss_solids=ScenarioIO._find_str(text, r'"TSS_Solids":\s*(TRUE|FALSE)') == "TRUE",
            tss_series=tss_series,
            tss_constant=tss_constant,
            tss_initial=tss_initial,
            driver_mult=driver_mult,
            tss_forcing_mode=tss_forcing_mode,
            inorganic_solids_mode=inorganic_mode,
            shape_parameter=shape_parameter,
            min_vol_frac=ScenarioIO._find_float(text, r'"Min_Vol_Frac":\s*([-\d.E+]+)') or 0.0,
            use_bathymetry=use_bathymetry,
            encl_wall_area=encl_wall_area,
            decay_max_lab=decay_max_lab,
            colonize_max=colonize_max,
            remin_t_opt=remin_t_opt,
            remin_t_max=remin_t_max,
            remin_ph_min=remin_ph_min,
            remin_ph_max=remin_ph_max,
            k_nitri=k_nitri,
            k_denitri=k_denitri,
            k_denitri_bot=k_denitri_bot,
            n2org_lab=n2org_lab,
            p2org_lab=p2org_lab,
            n2org_refr=n2org_refr,
            p2org_refr=p2org_refr,
            o2_biomass=o2_biomass,
            o2n=o2n,
            strat_inflow=ScenarioIO._flow_type(text, "StratInflow"),
            strat_outflow=ScenarioIO._flow_type(text, "StratOutflow"),
            altitude=ScenarioIO._find_float(text, r'"Altitude":\s*([-\d.E+]+)') or 0.0,
            use_covar=ScenarioIO._find_str(text, r'"UseCovar":\s*(TRUE|FALSE)') != "FALSE",
            entered_k_reaer=ScenarioIO._find_float(text, r'"EnteredKReaer":\s*([-\d.E+]+)') or 0.0,
            k_sed=k_sed,
            detrital_input=ScenarioIO._parse_detrital_input(text),
            n2org_diss_lab=n2org_diss_lab,
            p2org_diss_lab=p2org_diss_lab,
            n2org_diss_refr=n2org_diss_refr,
            p2org_diss_refr=p2org_diss_refr,
            pct_riffle=pct_riffle,
            pct_run=max(0.0, 100.0 - pct_riffle - pct_pool),
            pct_pool=pct_pool,
            max_zmix=max_zmix,
            max_zmix_fetch=max_zmix,
            z_thermocline=ScenarioIO._z_thermocline_record(text),
            latitude=latitude,
            canopy_fraction=canopy_fraction,
        )

    @staticmethod
    def _constant_anchor(setup=None) -> datetime:
        if setup is not None and getattr(setup, "first_day", None) is not None:
            return setup.first_day
        return _CONSTANT_ANCHOR

    @staticmethod
    def _slot_to_series(
        slot,
        anchor: datetime,
        drop_zero_constant: bool = False,
    ) -> Dict[datetime, float]:
        """Turn one loading slot into a dated series, MultLdg applied.

        A slot the file gives as a constant becomes a one-entry series; see
        ``_CONSTANT_ANCHOR``. ``drop_zero_constant`` distinguishes "the user
        entered zero" from "nothing was entered here", which the export cannot
        express: the GUI writes ``Alt_UseConstant TRUE`` with
        ``Alt_ConstLoad 0`` for a slot that carries no data at all.
        """
        if slot.has_series:
            return slot.scaled_series()
        if slot.use_constant is False:
            return {}   # an empty series reads 0 (TLoadings.GetLoad; 5.86)
        value = slot.scaled_constant()
        if value is None:
            return {}
        if drop_zero_constant and value == 0.0:
            return {}
        return {anchor: value}

    @staticmethod
    def _water_volume_record(records) -> dict | None:
        for record in records:
            structure = record.get("structure")
            if structure is not None and structure.kind == _classify.KIND_VOLUME:
                return record
        for record in records:
            if record.get("name") == "Water Volume":
                return record
        return None

    @staticmethod
    def _parse_evaporation(text: str, area: float | None) -> float:
        """Mean daily evaporation, manual 3.1 eq. (4): MeanEvap/365 * 0.0254 * Area.

        All six bundled scenarios write ``UseConstEvap: TRUE``, i.e. an annual
        value rather than a daily time series; a time-varying evaporation
        series is not implemented, since no scenario carries one to test
        against.
        """
        mean_evap = ScenarioIO._find_float(text, r'"MeanEvap":\s*([-\d.E+]+)')
        if mean_evap is None or area is None:
            return 0.0
        return mean_evap / 365.0 * 0.0254 * area

    @staticmethod
    def _parse_evaporation_series(text: str) -> Dict[datetime, float]:
        """TVolume.DynEvap (m3/d): the collection after ``"UseConstEvap":
        FALSE``; empty when the file uses the constant MeanEvap."""
        match = re.search(
            r'"UseConstEvap":\s*FALSE\s*"Hourly":\s*(?:TRUE|FALSE)\s*"TCollection":\s*\{(.*?)\n\s*\}',
            text, re.DOTALL,
        )
        if not match:
            return {}
        return {
            datetime(1899, 12, 30) + timedelta(days=float(d)): float(v)
            for d, v in re.findall(r'"Date":\s*([-\d.E+]+)\s*"Loading":\s*([-\d.E+]+)', match.group(1))
        }

    @staticmethod
    def _parse_water_volume(
        records,
        anchor: datetime,
        evap_m3_per_day: float,
        method: str,
    ) -> tuple[Dict[datetime, float], Dict[datetime, float], Dict[datetime, float]]:
        """Inflow, discharge and KnownVals of the Water Volume variable.

        Returns ``(inflow_series, outflow_series, known_volume_series)``.
        The water-volume variable reuses the loading slots for the
        quantities of technical documentation section 3.1, Table 3
        (TVolume.CalculateLoad): the base slot holds KnownVals (m^3), the
        Point Source slot InflowLoad and the Direct Precip slot
        DischargeLoad. Which of them is read depends on ``method``, the
        file's ``Calc_Method`` (``_volume_method``): Manning reads no
        inflow, only Dynamic and Manning read the discharge, only Known
        values reads KnownVals. For Constant the reported discharge series
        is Inflow - Evap (Environment.water_flows derives the live one).
        """
        record = ScenarioIO._water_volume_record(records)
        if record is None or record.get("loadings") is None:
            return {}, {}, {}
        loading = record.get("loadings")

        inflow = {}
        if method != "manning":
            inflow = ScenarioIO._slot_to_series(
                _loadings.water_volume_inflow(loading), anchor
            )
        discharge = {}
        if method in ("dynamic", "manning"):
            discharge = ScenarioIO._slot_to_series(
                _loadings.water_volume_discharge(loading), anchor
            )
        known = {}
        if method == "known_values":
            # TVolume.CalculateLoad: KnownValueLoad := Loadings.GetLoad,
            # the series whatever UseConstant says (CLAUDE.md 5.73).
            slot = _loadings.water_volume_known_values(loading)
            if slot.file_has_series:
                known = slot.scaled_series()
            else:
                known = ScenarioIO._slot_to_series(slot, anchor)
        if method == "constant":
            discharge = {date: value - evap_m3_per_day for date, value in inflow.items()}
        return inflow, discharge, known

    #: TVolume.Calc_Method, VolumeMethType (aquaobj.pas).
    _CALC_METHODS = {0: "manning", 1: "constant", 2: "dynamic", 3: "known_values"}

    @staticmethod
    def _volume_method(text: str, site_type: int) -> str:
        """The Table 3 method from the file's ``Calc_Method`` (packet H7,
        CLAUDE.md 5.59). Absent means KeepConst (TVolume.Init); Manning at
        a site that is not a stream becomes KeepConst
        (TStates.SetMemLocRec / State.inc)."""
        raw = ScenarioIO._find_float(text, r'"Calc_Method":\s*(\d+)')
        method = ScenarioIO._CALC_METHODS.get(int(raw), "constant") if raw is not None else "constant"
        if method == "manning" and site_type != 1:
            method = "constant"
        return method

    @staticmethod
    def _manning_coeff(text: str) -> float:
        """TStates.ManningCoeff: the entered value, else by StreamType."""
        if ScenarioIO._find_str(text, r'"UseEnteredManning":\s*(TRUE|FALSE)') == "TRUE":
            entered = ScenarioIO._find_float(text, r'"EnteredManning":\s*([-\d.E+]+)')
            if entered is not None:
                return entered
        stream_type = ScenarioIO._find_str(text, r'"StreamType":\s*"([^"]*)"') or ""
        if stream_type == "concrete channel":
            return 0.020
        if stream_type == "dredged channel":
            return 0.030
        return 0.040

    @staticmethod
    def _strat_dates(text: str) -> Dict[datetime, float]:
        """TVolume.StratDates: the collection right after
        ``StratAutomatically`` (Pascal dates)."""
        match = re.search(
            r'"StratAutomatically":\s*(?:TRUE|FALSE)\s*"Hourly":\s*(?:TRUE|FALSE)\s*"TCollection":\s*\{(.*?)\n\s*\}',
            text, re.DOTALL,
        )
        if not match:
            return {}
        dates = re.findall(r'"Date":\s*([-\d.E+]+)\s*"Loading":\s*([-\d.E+]+)', match.group(1))
        return {
            datetime(1899, 12, 30) + timedelta(days=float(d)): float(v) for d, v in dates
        }

    @staticmethod
    def _z_thermocline_record(text: str):
        """The user's thermocline depth (``Z_Thermocline LoadingsRecord``)
        when NoUserLoad is FALSE, else None (TStates.MaxEpiThick)."""
        block = ScenarioIO._extract_named_block(text, "Z_Thermocline LoadingsRecord")
        if not block:
            return None
        record = _loadings.parse_loading_record(block, name="Z_Thermocline")
        return None if record.no_user_load else record

    @staticmethod
    def _parse_temperature_series(text: str) -> tuple[Dict[datetime, float], Dict[datetime, float]]:
        epi_series: Dict[datetime, float] = {}
        hypo_series: Dict[datetime, float] = {}

        for block in ScenarioIO._extract_state_blocks(text):
            if ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"') == "Temperature":
                epi_series = ScenarioIO._parse_time_series_from_block(block)
                break

        hypo_block = ScenarioIO._extract_named_block(text, "HypoTempLoads LoadingsRecord")
        if hypo_block:
            hypo_series = ScenarioIO._parse_time_series_from_block(hypo_block)

        return epi_series, hypo_series

    @staticmethod
    def _parse_temperature_constants(text: str) -> tuple[float | None, float | None]:
        epi_const = None
        hypo_const = ScenarioIO._find_float(text, r'"HypoTempIC":\s*([-\d.E+]+)')
        for block in ScenarioIO._extract_state_blocks(text):
            if ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"') == "Temperature":
                epi_const = ScenarioIO._find_float(block, r'"InitialCond":\s*([-\d.E+]+)')
                break
        return epi_const, hypo_const

    @staticmethod
    def _parse_temperature_mean_range(
        text: str,
    ) -> tuple[float | None, float | None, float | None, float | None]:
        epi_mean = ScenarioIO._find_float(text, r'"TempMean\[epilimnion\]":\s*([-\d.E+]+)')
        epi_range = ScenarioIO._find_float(text, r'"TempRange\[epilimnion\]":\s*([-\d.E+]+)')
        hypo_mean = ScenarioIO._find_float(text, r'"TempMean\[Hypolimnion\]":\s*([-\d.E+]+)')
        hypo_range = ScenarioIO._find_float(text, r'"TempRange\[Hypolimnion\]":\s*([-\d.E+]+)')
        return epi_mean, epi_range, hypo_mean, hypo_range

    @staticmethod
    def _parse_wind_series(text: str) -> Dict[datetime, float]:
        for block in ScenarioIO._extract_state_blocks(text):
            if ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"') == "Wind Loading":
                return ScenarioIO._parse_time_series_from_block(block)
        return {}

    @staticmethod
    def _parse_wind_constant(text: str) -> float | None:
        for block in ScenarioIO._extract_state_blocks(text):
            if ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"') != "Wind Loading":
                continue
            const_value = ScenarioIO._find_float(block, r'"ConstLoad":\s*([-\d.E+]+)')
            if const_value is not None:
                return const_value
            return ScenarioIO._find_float(block, r'"InitialCond":\s*([-\d.E+]+)')
        return None

    @staticmethod
    def _parse_wind_mean(text: str) -> float | None:
        for block in ScenarioIO._extract_state_blocks(text):
            if ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"') == "Wind Loading":
                return ScenarioIO._find_float(block, r'"TWindLoading\.MeanValue":\s*([-\d.E+]+)')
        return None

    @staticmethod
    def _parse_wind_use_constant(text: str) -> bool | None:
        for block in ScenarioIO._extract_state_blocks(text):
            if ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"') == "Wind Loading":
                raw = ScenarioIO._find_str(block, r'"UseConstant":\s*(TRUE|FALSE)')
                if raw is None:
                    return None
                return raw.upper() == "TRUE"
        return None

    @staticmethod
    def _parse_light_series(text: str) -> Dict[datetime, float]:
        for block in ScenarioIO._extract_state_blocks(text):
            if ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"') == "Light":
                return ScenarioIO._parse_time_series_from_block(block)
        return {}

    @staticmethod
    def _parse_light_constant(text: str) -> float | None:
        for block in ScenarioIO._extract_state_blocks(text):
            if ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"') != "Light":
                continue
            const_value = ScenarioIO._find_float(block, r'"ConstLoad":\s*([-\d.E+]+)')
            if const_value is not None:
                return const_value
            return ScenarioIO._find_float(block, r'"InitialCond":\s*([-\d.E+]+)')
        return None

    @staticmethod
    def _parse_light_mean_range(text: str) -> tuple[float | None, float | None]:
        light_mean = ScenarioIO._find_float(text, r'"LightMean":\s*([-\d.E+]+)')
        light_range = ScenarioIO._find_float(text, r'"LightRange":\s*([-\d.E+]+)')
        return light_mean, light_range

    @staticmethod
    def _flow_type(text: str, key: str) -> int:
        """TVolume.StratInflow/StratOutflow; FtBoth (2) when absent."""
        value = ScenarioIO._find_float(text, r'"%s":\s*(\d+)' % key)
        return 2 if value is None else int(value)

    @staticmethod
    def _driver_no_user_load(text: str, pname: str) -> bool:
        """The ``NoUserLoad`` flag of a driver's own loading record. TRUE
        means Windows computes the driver from the site's defaults (the
        annual temperature/light curves) and ignores any series in the
        record (TTemperature/TLight.CalculateLoad). CLAUDE.md 5.56."""
        for block in ScenarioIO._extract_state_blocks(text):
            if ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"') == pname:
                return ScenarioIO._find_str(block, r'"NoUserLoad":\s*(TRUE|FALSE)') == "TRUE"
        return False

    @staticmethod
    def _parse_driver_mults(text: str) -> Dict[str, float]:
        """``MultLdg`` of each driver record, only where it is not 1.

        TTemperature/TLight/TWindLoading/TpHObj/TTSS.CalculateLoad all
        multiply the driver by its record's MultLdg, whether the value
        comes from the series, the constant or the site default curve
        (State.inc, loading.inc ReturnLoad). CLAUDE.md 5.57.
        """
        mults: Dict[str, float] = {}
        blocks = {
            "Temperature": None, "Wind Loading": None, "Light": None, "pH": None,
        }
        for block in ScenarioIO._extract_state_blocks(text):
            name = ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"')
            if name in blocks and blocks[name] is None:
                blocks[name] = block
        blocks["TSS"] = ScenarioIO._find_tss_block(text)
        hypo = ScenarioIO._extract_named_block(text, "HypoTempLoads LoadingsRecord")
        if hypo:
            blocks["HypoTemp"] = hypo
        for key, block in blocks.items():
            if not block:
                continue
            value = ScenarioIO._find_float(block, r'"MultLdg":\s*([-\d.E+]+)')
            if value is not None and value != 1.0:
                mults[key] = value
        return mults

    @staticmethod
    def _parse_light_use_constant(text: str) -> bool | None:
        for block in ScenarioIO._extract_state_blocks(text):
            if ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"') == "Light":
                raw = ScenarioIO._find_str(block, r'"UseConstant":\s*(TRUE|FALSE)')
                if raw is None:
                    return None
                return raw.upper() == "TRUE"
        return None

    @staticmethod
    def _parse_ph_series(text: str) -> Dict[datetime, float]:
        for block in ScenarioIO._extract_state_blocks(text):
            if ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"') == "pH":
                return ScenarioIO._parse_time_series_from_block(block)
        return {}

    @staticmethod
    def _parse_ph_constant(text: str) -> float | None:
        for block in ScenarioIO._extract_state_blocks(text):
            if ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"') != "pH":
                continue
            const_value = ScenarioIO._find_float(block, r'"ConstLoad":\s*([-\d.E+]+)')
            if const_value is not None:
                return const_value
            return ScenarioIO._find_float(block, r'"InitialCond":\s*([-\d.E+]+)')
        return None

    @staticmethod
    def _parse_ph_use_constant(text: str) -> bool | None:
        for block in ScenarioIO._extract_state_blocks(text):
            if ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"') == "pH":
                raw = ScenarioIO._find_str(block, r'"UseConstant":\s*(TRUE|FALSE)')
                if raw is None:
                    return None
                return raw.upper() == "TRUE"
        return None

    @staticmethod
    def _parse_tss_series(text: str) -> Dict[datetime, float]:
        block = ScenarioIO._find_tss_block(text)
        if not block:
            return {}
        return ScenarioIO._parse_time_series_from_block(block)

    @staticmethod
    def _parse_tss_constant(text: str) -> float | None:
        block = ScenarioIO._find_tss_block(text)
        if not block:
            return None
        const_value = ScenarioIO._find_float(block, r'"ConstLoad":\s*([-\d.E+]+)')
        if const_value is not None:
            return const_value
        return ScenarioIO._find_float(block, r'"InitialCond":\s*([-\d.E+]+)')

    @staticmethod
    def _parse_tss_initial(text: str) -> float | None:
        block = ScenarioIO._find_tss_block(text)
        if not block:
            return None
        return ScenarioIO._find_float(block, r'"InitialCond":\s*([-\d.E+]+)')

    @staticmethod
    def _parse_tss_use_constant(text: str) -> bool | None:
        block = ScenarioIO._find_tss_block(text)
        if not block:
            return None
        raw = ScenarioIO._find_str(block, r'"UseConstant":\s*(TRUE|FALSE)')
        if raw is None:
            return None
        return raw.upper() == "TRUE"

    @staticmethod
    def _find_tss_block(text: str) -> str | None:
        for block in ScenarioIO._extract_state_blocks(text):
            name = ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"')
            if not name:
                continue
            lower = name.lower()
            if lower == "tss":
                return block
            if "susp" in lower and "solid" in lower:
                return block
            if "total suspended" in lower:
                return block
        return None

    @staticmethod
    def _choose_temperature_mode(
        epi_series: Dict[datetime, float],
        hypo_series: Dict[datetime, float],
        epi_mean: float | None,
        epi_range: float | None,
        hypo_mean: float | None,
        hypo_range: float | None,
    ) -> str:
        has_series = bool(epi_series)
        has_mean_range = (
            epi_mean is not None
            and epi_range is not None
            and hypo_mean is not None
            and hypo_range is not None
        )
        has_constant = True  # constants can always be prompted if missing

        if has_series:
            default_mode = "series_interpolate"
        elif has_mean_range:
            default_mode = "mean_range"
        else:
            default_mode = "constant"

        if not _prompts.INTERACTIVE:
            return default_mode

        _prompts.note("Temperature forcing options:")
        _prompts.note("  1) Enter constant epilimnion/hypolimnion temperature")
        _prompts.note("  2) Use time-varying temperature (exact series lookup)")
        _prompts.note("  3) Use time-varying temperature (interpolate missing dates)")
        _prompts.note("  4) Use annual mean/range (seasonal curve)")
        default_label = {
            "constant": "1",
            "series": "2",
            "series_interpolate": "3",
            "mean_range": "4",
        }[default_mode]

        while True:
            raw = _prompts.ask(f"Select temperature mode [default {default_label}]: ").strip().lower()
            if raw == "":
                selected = default_mode
            elif raw in ("1", "constant", "const"):
                selected = "constant"
            elif raw in ("2", "series", "time", "time-varying", "timevarying"):
                selected = "series"
            elif raw in ("3", "series_interpolate", "interpolate", "interp"):
                selected = "series_interpolate"
            elif raw in ("4", "mean_range", "mean/range", "mean"):
                selected = "mean_range"
            else:
                _prompts.note("Enter 1, 2, 3, or 4.")
                continue

            if selected in ("series", "series_interpolate") and not has_series:
                _prompts.note("Time-series temperature data not found in scenario; choose 1 or 4.")
                continue
            if selected == "mean_range" and not has_mean_range:
                _prompts.note("Temperature mean/range values not found in scenario; values will be prompted.")
            if selected == "constant" and not has_constant:
                _prompts.note("Constant temperature mode unavailable.")
                continue
            return selected

    @staticmethod
    def _choose_wind_mode(
        wind_series: Dict[datetime, float],
        wind_constant: float | None,
        wind_mean: float | None,
        wind_use_constant: bool | None,
    ) -> str:
        has_series = bool(wind_series)
        has_constant = wind_constant is not None
        has_mean = wind_mean is not None

        if wind_use_constant is True and has_constant:
            default_mode = "constant"
        elif wind_use_constant is False and has_series:
            default_mode = "time_varying"
        elif wind_use_constant is False and has_mean:
            # UseConstant FALSE with no series of its own: the GUI's other
            # time-varying option, the 365-day default curve about
            # TWindLoading.MeanValue. Lake George NY and Lake Ontario PCBs are
            # both written this way; treating them as "time_varying" asked for
            # a wind series the file does not contain.
            default_mode = "default_series"
        elif has_mean:
            default_mode = "default_series"
        elif has_constant:
            default_mode = "constant"
        else:
            default_mode = "time_varying"

        if not _prompts.INTERACTIVE:
            return default_mode

        _prompts.note("Wind loading options:")
        _prompts.note("  1) Enter constant wind")
        _prompts.note("  2) Use default time series (365-day Fourier)")
        _prompts.note("  3) Use time-varying wind (annual wrap of series)")
        default_label = {
            "constant": "1",
            "default_series": "2",
            "time_varying": "3",
        }[default_mode]
        while True:
            raw = _prompts.ask(f"Select wind loading mode [default {default_label}]: ").strip().lower()
            if raw == "":
                return default_mode
            if raw in ("1", "constant", "const"):
                return "constant"
            if raw in ("2", "default", "default_series", "default time series"):
                return "default_series"
            if raw in ("3", "time", "time-varying", "timevarying"):
                return "time_varying"
            _prompts.note("Enter 1, 2, or 3.")

    @staticmethod
    def _choose_light_mode(
        light_series: Dict[datetime, float],
        light_constant: float | None,
        light_mean: float | None,
        light_range: float | None,
        light_use_constant: bool | None,
    ) -> str:
        has_series = bool(light_series)
        has_constant = light_constant is not None
        has_mean_range = light_mean is not None and light_range is not None

        if light_use_constant is True and has_constant:
            return "constant"
        if light_use_constant is False and has_series:
            default_mode = "time_varying"
        elif has_mean_range:
            default_mode = "mean_range"
        elif has_series:
            default_mode = "time_varying"
        elif has_constant:
            default_mode = "constant"
        else:
            default_mode = "constant"

        if not _prompts.INTERACTIVE:
            return default_mode

        _prompts.note("Light loading options:")
        _prompts.note("  1) Enter constant light")
        _prompts.note("  2) Use annual mean and range")
        _prompts.note("  3) Use time-varying light")
        default_label = {
            "constant": "1",
            "mean_range": "2",
            "time_varying": "3",
        }[default_mode]
        while True:
            raw = _prompts.ask(f"Select light loading mode [default {default_label}]: ").strip().lower()
            if raw == "":
                return default_mode
            if raw in ("1", "constant", "const"):
                return "constant"
            if raw in ("2", "mean", "mean_range", "annual", "range"):
                return "mean_range"
            if raw in ("3", "time", "time-varying", "timevarying"):
                return "time_varying"
            _prompts.note("Enter 1, 2, or 3.")

    @staticmethod
    def _choose_ph_mode(
        ph_series: Dict[datetime, float],
        ph_constant: float | None,
        ph_use_constant: bool | None,
    ) -> str:
        has_series = bool(ph_series)
        has_constant = ph_constant is not None

        if ph_use_constant is True and has_constant:
            return "constant"
        if ph_use_constant is False and has_series:
            default_mode = "time_varying"
        elif has_series:
            default_mode = "time_varying"
        elif has_constant:
            default_mode = "constant"
        else:
            default_mode = "constant"

        if not _prompts.INTERACTIVE:
            return default_mode

        _prompts.note("pH loading options:")
        _prompts.note("  1) Enter constant pH")
        _prompts.note("  2) Use time-varying pH")
        default_label = {
            "constant": "1",
            "time_varying": "2",
        }[default_mode]
        while True:
            raw = _prompts.ask(f"Select pH loading mode [default {default_label}]: ").strip().lower()
            if raw == "":
                return default_mode
            if raw in ("1", "constant", "const"):
                return "constant"
            if raw in ("2", "time", "time-varying", "timevarying"):
                return "time_varying"
            _prompts.note("Enter 1 or 2.")

    @staticmethod
    def _choose_inorganic_solids_mode(
        tss_series: Dict[datetime, float],
        tss_constant: float | None,
        tss_use_constant: bool | None,
    ) -> tuple[str, str]:
        has_series = bool(tss_series)
        has_constant = tss_constant is not None

        if tss_use_constant is True and has_constant:
            default_tss_mode = "constant"
        elif tss_use_constant is False and has_series:
            default_tss_mode = "time_varying"
        elif has_series:
            default_tss_mode = "time_varying"
        elif has_constant:
            default_tss_mode = "constant"
        else:
            default_tss_mode = "constant"

        if not _prompts.INTERACTIVE:
            # Simulate inorganics when the scenario actually carries them.
            # The interactive default was "no", which ignored TSS data that
            # the file provides.
            if has_series or has_constant:
                return "tss", default_tss_mode
            return "none", "none"

        _prompts.note("Do you wish to simulate Inorganic Solids within the system?")
        _prompts.note("  1) No, don't simulate inorganics")
        _prompts.note("  2) Yes, simulate TSS")
        _prompts.note("  3) Yes, use Sand-Silt-Clay Model")
        while True:
            raw = _prompts.ask("Select inorganic solids mode [default 1]: ").strip().lower()
            if raw == "" or raw in ("1", "no", "none"):
                return "none", "none"
            if raw in ("2", "tss", "yes"):
                break
            if raw in ("3", "sand", "sand-silt-clay", "sand silt clay"):
                return "sand_silt_clay", "none"
            _prompts.note("Enter 1, 2, or 3.")

        _prompts.note("TSS options:")
        _prompts.note("  1) Enter constant TSS")
        _prompts.note("  2) Use time-varying TSS (annual wrap of series)")
        default_label = "1" if default_tss_mode == "constant" else "2"
        while True:
            raw = _prompts.ask(f"Select TSS mode [default {default_label}]: ").strip().lower()
            if raw == "":
                return "tss", default_tss_mode
            if raw in ("1", "constant", "const"):
                return "tss", "constant"
            if raw in ("2", "time", "time-varying", "timevarying"):
                return "tss", "time_varying"
            _prompts.note("Enter 1 or 2.")

    @staticmethod
    def _parse_time_series_from_block(block: str) -> Dict[datetime, float]:
        match = re.search(
            r"Time Series Loadings:\s*n=\d+;(.+?)(?=\n\s*\"MultLdg\"|\n\s*\"LoadsRec\.MultLdg\"|\n\s*\"PRequiresData\^\"|$)",
            block,
            re.DOTALL,
        )
        if not match:
            return {}
        return ScenarioIO._parse_time_series(match.group(1).strip())

    @staticmethod
    def _parse_state_variables(text: str) -> list[StateVariable]:
        state_vars: list[StateVariable] = []
        for record in ScenarioIO._parse_state_records(text):
            state_vars.append(ScenarioIO._make_state_var(record))
        return state_vars

    @staticmethod
    def _prompt_state_variables() -> list[StateVariable]:
        count = ScenarioIO._prompt_int("How many state variables to initialize? ")
        records: list[dict] = []
        for idx in range(1, count + 1):
            name = ScenarioIO._prompt_text(f"{idx}. name: ")
            value = ScenarioIO._prompt_float(f"{idx}. initial value: ")
            units = ScenarioIO._prompt_text(f"{idx}. units: ")
            records.append({"name": name, "initial": value, "units": units})
        return [ScenarioIO._make_state_var(record) for record in records]

    @staticmethod
    def _make_state_var(record: dict) -> StateVariable:
        """Build a typed state variable from a parsed record.

        Classification is structural -- the wrapper class, ObjID and SVType
        the scenario file records -- so a variable the GUI wrote out as
        "Undisplayed" still gets its correct type. Display names are used only
        where the structure genuinely leaves a choice open (labile vs
        refractory detritus).

        Anything the structure does not identify becomes a plain
        StateVariable carrying its structural metadata, so a later phase can
        refine it. Nothing is silently dropped.
        """
        name = record["name"]
        value = record["initial"]
        units = record.get("units") or "arb"

        structure = record.get("structure")
        if structure is None:
            structure = _classify.classify(
                record.get("wrapper"), record.get("obj_id"), record.get("sv_type"), name
            )

        kind = structure.kind
        made: StateVariable

        if kind == _classify.KIND_ANIMAL:
            made = Animal(
                name=name, value=value, units=units, biomass=value,
                max_growth=0.0, mortality_rate=0.0,
                feeding_prefs={}, consumption_rate=0.0,
            )
        elif kind in (_classify.KIND_PLANT, _classify.KIND_MACROPHYTE):
            made = Plant(
                name=name, value=value, units=units, biomass=value,
                max_growth=0.0, mortality_rate=0.0, nutrient_uptake_rate=0.0,
            )
        elif kind == _classify.KIND_AMMONIA:
            made = Ammonia(name=name, value=value, units=units)
        elif kind == _classify.KIND_NITRATE:
            made = Nitrate(name=name, value=value, units=units)
        elif kind == _classify.KIND_PHOSPHORUS:
            made = Phosphorus(
                name=name, value=value, units=units,
                frac_avail=record.get("frac_avail", 1.0),
                use_total_p=record.get("use_total_p", False),
            )
        elif kind == _classify.KIND_OXYGEN:
            made = Oxygen(name=name, value=value, units=units)
        elif kind == _classify.KIND_CO2:
            made = CarbonDioxide(name=name, value=value, units=units)
        elif kind == _classify.KIND_DETRITUS:
            made = Detritus(
                name=name, value=value, units=units,
                type=structure.detritus_type or "labile",
                layer=structure.detritus_layer or "water",
                phase=structure.detritus_phase,
            )
        elif kind == _classify.KIND_TOXICANT:
            made = Toxicant(
                name=name, value=value, units=units,
                ppb=record.get("ppb", 0.0),
                carrier_name=record.get("carrier_name"),
                carrier_index=record.get("carrier_index"),
                chemical_slot=structure.sv_type,
                chemical_index=record.get("chemical_index"),
                chemical_name=record.get("chemical_name"),
                is_dissolved=bool(record.get("is_dissolved", False)),
            )
        elif kind == _classify.KIND_DRIVER:
            made = EnvironmentalDriver(
                name=name, value=value, units=units, driver=structure.driver
            )
        elif kind == _classify.KIND_SOLIDS:
            made = InorganicSolids(name=name, value=value, units=units)
        elif kind == _classify.KIND_SEDIMENT:
            made = SedimentBed(name=name, value=value, units=units)
        elif kind == _classify.KIND_VOLUME:
            made = WaterVolume(name=name, value=value, units=units)
        else:
            made = StateVariable(name=name, value=value, units=units)

        made.structure = structure
        made.loadings = record.get("loadings")
        made.nutrient_flags = record.get("nutrient_flags")
        return made

    @staticmethod
    def _looks_like_plant(name: str) -> bool:
        return any(token in name for token in ("diatoms", "greens", "cyanobacteria", "otheralg"))

    @staticmethod
    def _looks_like_animal(name: str) -> bool:
        return any(token in name for token in ("feeder", "fish", "zooplank", "chironomid", "oligochaete"))

    @staticmethod
    def _parse_state_records(text: str, chemicals=None, setup=None) -> list[dict]:
        """Parse every state variable, with its structural identity.

        The ObjID and the Pascal wrapper class sit in the enclosing
        TCollection, outside the TStateVariable block, so they are collected
        as the file is walked rather than searched for inside the block. The
        Total N / Total P flags of section 5.4 sit after the block closes, and
        are read from the trailing lines for the same reason.
        """
        records: list[dict] = []
        for block, wrapper, obj_id, trailer in ScenarioIO._extract_state_blocks_with_context(text):
            name = ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"')
            if not name:
                continue
            n_state = ScenarioIO._find_int(block, r'"nState":\s*(\d+)')
            layer = ScenarioIO._find_int(block, r'"Layer":\s*(\d+)')
            name = _classify.display_name(wrapper, obj_id, name, n_state, layer)
            value = ScenarioIO._find_float(block, r'"InitialCond":\s*([-\d.E+]+)')
            if value is None:
                continue
            units = ScenarioIO._find_str(block, r'"StateUnit":\s*"([^"]+)"') or "arb"
            sv_type = ScenarioIO._find_int(block, r'"SVType":\s*(\d+)')
            structure = _classify.classify(
                wrapper, obj_id, sv_type, name, n_state=n_state, layer=layer
            )
            loading_block = ScenarioIO._extract_named_block(block, " LoadingsRecord")
            loading = (
                _loadings.parse_loading_record(
                    loading_block,
                    name=name,
                    units=ScenarioIO._find_str(block, r'"LoadingUnit":\s*"([^"]+)"') or units,
                )
                if loading_block
                else None
            )
            records.append({
                "name": name,
                "initial": value,
                "units": units,
                "wrapper": wrapper,
                "obj_id": obj_id,
                "sv_type": sv_type,
                "n_state": n_state,
                "layer": layer,
                "structure": structure,
                "loadings": loading,
                "nutrient_flags": _loadings.parse_total_nutrient_flags(trailer),
            })

        ScenarioIO._resolve_chemistry(records, chemicals)
        ScenarioIO._resolve_nutrient_flags(records)
        return records

    @staticmethod
    def _resolve_nutrient_flags(records: list[dict]) -> None:
        """Copy the section 5.4 flags into the fields Phosphorus declares."""
        for record in records:
            flags = record.get("nutrient_flags")
            if flags is None:
                continue
            if flags.frac_avail is not None:
                record["frac_avail"] = flags.frac_avail
            record["use_total_p"] = flags.any_total

    @staticmethod
    def _resolve_chemistry(records: list[dict], chemicals=None) -> None:
        """Fill in the chemical slot and carrier of every TToxics variable.

        See the Toxicant docstring for the indexing. Carrier names come from
        the ordinary state variable that shares the toxicant's ``nState``,
        because the GUI writes a name for the first chemical's carriers only,
        and an abbreviated one at that.
        """
        # Keyed by (nState, layer): a sediment layer's cohesives share the
        # water column's nState (CLAUDE.md 5.62).
        carrier_names: Dict[tuple, str] = {}
        ambiguous: set[tuple] = set()
        for record in records:
            if record.get("wrapper") == "TToxics":
                continue
            index = (record.get("n_state"), record.get("layer") or 0)
            name = record.get("name")
            if index[0] is None or not name or name == "Undisplayed":
                continue
            if index in carrier_names and carrier_names[index] != name:
                ambiguous.add(index)
            carrier_names.setdefault(index, name)
        for index in ambiguous:
            carrier_names.pop(index, None)

        by_index = {chem.index: chem for chem in (chemicals or [])}

        for record in records:
            if record.get("wrapper") != "TToxics":
                continue
            sv_type = record.get("sv_type")
            n_state = record.get("n_state")
            display = record.get("name") or ""
            display_index, display_name = ScenarioIO._chemical_from_display(display)

            if sv_type == 0:
                record["is_dissolved"] = True
                record["carrier_name"] = None
                record["carrier_index"] = None
                # The display name states the chemical outright; nState is the
                # same number, zero-based, and is the fallback.
                record["chemical_index"] = (
                    display_index
                    if display_index is not None
                    else (n_state + 1 if n_state is not None else None)
                )
            else:
                record["is_dissolved"] = False
                record["carrier_index"] = n_state
                record["carrier_name"] = carrier_names.get((n_state, record.get("layer") or 0)) or (
                    display if display and display != "Undisplayed" else None
                )
                record["chemical_index"] = sv_type - 1 if sv_type is not None else None
                record["name"] = ScenarioIO._toxicant_output_name(record)

            chem = by_index.get(record["chemical_index"])
            record["chemical_name"] = chem.name if chem is not None else display_name

            # "ppb or ug/kg" (equation 414): fill ppb only where the file's own
            # unit says so. The dissolved variable is ug/L and is not converted.
            units = (record.get("units") or "").lower().replace(" ", "")
            record["ppb"] = record["initial"] if units.startswith("ug/kg") else 0.0

    #: StateText of the carriers that are not organisms (global.pas),
    #: as Windows' output names them after the chemical: ``T1R detr sed``.
    _CARRIER_TEXT = {
        25: "Pore Water", 26: "R DOM PoreW", 27: "L DOM PoreW",
        47: "Cohesives <63", 48: "Non-Cohesives 63-250", 49: "Non-Cohesives >250",
        51: "R detr sed", 52: "L detr sed", 53: "R detr diss", 54: "L detr diss",
        55: "R detr part", 56: "L detr part", 57: "BuryRDetr", 58: "BuryLDetr",
    }

    @staticmethod
    def _toxicant_output_name(record: dict) -> str:
        """Windows' output name of a carrier toxicant: ``T<chemical>`` and
        the carrier's short name (the organism's name in brackets, or the
        StateText), prefixed ``L<layer> `` in a sediment layer. The file's
        own PName is the carrier's name, which made the first chemical's
        sedimented-detritus toxicant a second state called "Refrac. sed.
        detritus" that overwrote the detritus itself in the output
        (CLAUDE.md 5.62)."""
        n_state = record.get("n_state")
        short = ScenarioIO._CARRIER_TEXT.get(n_state)
        if short is None:
            carrier = record.get("carrier_name") or ""
            match = re.search(r"\[([^\]]*)\]", carrier)
            short = match.group(1) if match else (carrier or f"nState {n_state}")
        name = f"T{record.get('chemical_index')}{short}"
        if record.get("layer"):
            name = f"L{record['layer']} {name}"
        return name

    @staticmethod
    def _chemical_from_display(name: str) -> tuple[int | None, str | None]:
        """Read ``tox 3: [PCB 66]`` into ``(3, "PCB 66")``."""
        match = re.search(r"tox\s*(\d+)\s*:\s*\[([^\]]*)\]", name, re.IGNORECASE)
        if not match:
            return None, None
        return int(match.group(1)), match.group(2).strip() or None

    @staticmethod
    def parse_chemicals(text: str) -> list[Chemical]:
        """Every ``ChemicalRecord`` in the scenario, in file order.

        ``LoadChem<i>`` marks which of the twenty chemical slots the scenario
        loads; it is recorded as ``active`` and left None when the file has no
        such flag rather than assumed.
        """
        load_chem = {
            int(match.group(1)): match.group(2).upper() == "TRUE"
            for match in re.finditer(r'"LoadChem(\d+)":\s*(TRUE|FALSE)', text)
        }
        chemicals: list[Chemical] = []
        for index, block in enumerate(
            ScenarioIO._extract_blocks(text, "ChemicalRecord"), start=1
        ):
            name = ScenarioIO._find_str(block, r'"ChemName":\s*"([^"]*)"')
            if not name:
                continue
            chem_is_base = ScenarioIO._find_str(block, r'"ChemIsBase":\s*(TRUE|FALSE)') == "TRUE"
            calc_kp_sed = ScenarioIO._find_str(block, r'"CalcKPSed":\s*(TRUE|FALSE)') == "TRUE"
            chemicals.append(
                Chemical(
                    index=index,
                    name=name,
                    cas_number=ScenarioIO._find_str(block, r'"CASRegNo":\s*"([^"]*)"'),
                    mol_weight=ScenarioIO._find_float(block, r'"MolWt":\s*([-\d.E+]+)'),
                    solubility=ScenarioIO._find_float(block, r'"Solubility":\s*([-\d.E+]+)'),
                    henry=ScenarioIO._find_float(block, r'"Henry":\s*([-\d.E+]+)'),
                    vapor_pressure=ScenarioIO._find_float(block, r'"VPress":\s*([-\d.E+]+)'),
                    log_kow=ScenarioIO._find_float(block, r'"LogKow":\s*([-\d.E+]+)'),
                    active=load_chem.get(index),
                    params=ChemicalParams(
                        chem_is_base=chem_is_base,
                        pka=ScenarioIO._find_float(block, r'"pka":\s*([-\d.E+]+)'),
                        k_uncat=ScenarioIO._find_float(block, r'"KUnCat":\s*([-\d.E+]+)'),
                        k_acid=ScenarioIO._find_float(block, r'"KAcid":\s*([-\d.E+]+)'),
                        k_base=ScenarioIO._find_float(block, r'"KBase":\s*([-\d.E+]+)'),
                        en=ScenarioIO._find_float(block, r'"En":\s*([-\d.E+]+)'),
                        photolysis_rate=ScenarioIO._find_float(block, r'"PhotolysisRate":\s*([-\d.E+]+)'),
                        km_degrdn=ScenarioIO._find_float(block, r'"KMDegrdn":\s*([-\d.E+]+)'),
                        km_degr_anaerobic=ScenarioIO._find_float(block, r'"KMDegrAnaerobic":\s*([-\d.E+]+)'),
                        calc_kp_sed=calc_kp_sed,
                        k_p_sed=ScenarioIO._find_float(block, r'"KPSed":\s*([-\d.E+]+)'),
                        k1_detritus=ScenarioIO._find_float(block, r'"K1Detritus":\s*([-\d.E+]+)'),
                        weibull_shape=ScenarioIO._find_float(block, r'"Weibull_Shape":\s*([-\d.E+]+)'),
                        weibull_slope_factor=ScenarioIO._find_float(block, r'"WeibullSlopeFactor":\s*([-\d.E+]+)'),
                    ),
                )
            )
        return chemicals

    @staticmethod
    def parse_animal_tox_records(text: str) -> list[AnimalToxRecord]:
        """Every ``TAnimalToxRecord``, tagged with the ``ChemicalRecord``
        it follows in file order -- verified directly: Lake Ontario's 16
        chemicals each own exactly 11 animal (and 4 plant) tox records in
        a contiguous run before the next ``ChemicalRecord`` starts
        (CLAUDE.md 5.30)."""
        chem_starts = [m.start() for m in re.finditer(r'"ChemicalRecord":\s*\{', text)]
        records: list[AnimalToxRecord] = []
        for i, start in enumerate(chem_starts):
            end = chem_starts[i + 1] if i + 1 < len(chem_starts) else len(text)
            segment = text[start:end]
            for block in ScenarioIO._extract_blocks(segment, "TAnimalToxRecord"):
                name = ScenarioIO._find_str(block, r'"Animal_name":\s*"([^"]*)"')
                if not name:
                    continue
                records.append(
                    AnimalToxRecord(
                        animal_name=name,
                        chemical_index=i + 1,
                        entered_k2=ScenarioIO._find_float(block, r'"Entered_K2":\s*([-\d.E+]+)'),
                        entered_k1=ScenarioIO._find_float(block, r'"Entered_K1":\s*([-\d.E+]+)'),
                        entered_bcf=ScenarioIO._find_float(block, r'"Entered_BCF":\s*([-\d.E+]+)'),
                        bio_rate_const=ScenarioIO._find_float(block, r'"Bio_rate_const":\s*([-\d.E+]+)'),
                        mean_wet_wt=ScenarioIO._find_float(block, r'"Mean_wet_wt":\s*([-\d.E+]+)'),
                        lipid_frac=ScenarioIO._find_float(block, r'"Lipid_frac":\s*([-\d.E+]+)'),
                        lc50=ScenarioIO._find_float(block, r'"LC50":\s*([-\d.E+]+)'),
                        lc50_exp_time=ScenarioIO._find_float(block, r'"LC50_exp_time":\s*([-\d.E+]+)'),
                        ec50_growth=ScenarioIO._find_float(block, r'"EC50_growth":\s*([-\d.E+]+)'),
                        growth_exp_time=ScenarioIO._find_float(block, r'"Growth_exp_time":\s*([-\d.E+]+)'),
                        ec50_repro=ScenarioIO._find_float(block, r'"EC50_repro":\s*([-\d.E+]+)'),
                        repro_exp_time=ScenarioIO._find_float(block, r'"Repro_exp_time":\s*([-\d.E+]+)'),
                        drift_thresh=ScenarioIO._find_float(block, r'"Drift_Thresh":\s*([-\d.E+]+)'),
                        lc50_slope=ScenarioIO._find_float(block, r'"LC50_Slope":\s*([-\d.E+]+)'),
                    )
                )
        return records

    @staticmethod
    def parse_plant_tox_records(text: str) -> list[PlantToxRecord]:
        """The plant counterpart of ``parse_animal_tox_records``."""
        chem_starts = [m.start() for m in re.finditer(r'"ChemicalRecord":\s*\{', text)]
        records: list[PlantToxRecord] = []
        for i, start in enumerate(chem_starts):
            end = chem_starts[i + 1] if i + 1 < len(chem_starts) else len(text)
            segment = text[start:end]
            for block in ScenarioIO._extract_blocks(segment, "TPlantToxRecord"):
                name = ScenarioIO._find_str(block, r'"Plant_name":\s*"([^"]*)"')
                if not name:
                    continue
                records.append(
                    PlantToxRecord(
                        plant_name=name,
                        chemical_index=i + 1,
                        k2=ScenarioIO._find_float(block, r'"K2":\s*([-\d.E+]+)'),
                        k1=ScenarioIO._find_float(block, r'"K1":\s*([-\d.E+]+)'),
                        entered_bcf=ScenarioIO._find_float(block, r'"Entered_BCF":\s*([-\d.E+]+)'),
                        bio_rate_const=ScenarioIO._find_float(block, r'"Bio_rate_const":\s*([-\d.E+]+)'),
                        lipid_frac=ScenarioIO._find_float(block, r'"Lipid_frac":\s*([-\d.E+]+)'),
                        lc50=ScenarioIO._find_float(block, r'"LC50":\s*([-\d.E+]+)'),
                        lc50_exp_time=ScenarioIO._find_float(block, r'"LC50_exp_time":\s*([-\d.E+]+)'),
                        ec50_photo=ScenarioIO._find_float(block, r'"EC50_photo":\s*([-\d.E+]+)'),
                        ec50_dislodge=ScenarioIO._find_float(block, r'"EC50_dislodge":\s*([-\d.E+]+)'),
                        lc50_slope=ScenarioIO._find_float(block, r'"LC50_Slope":\s*([-\d.E+]+)'),
                    )
                )
        return records

    @staticmethod
    def _attach_tox_records(text: str, state_vars: list) -> None:
        """Pair each non-dissolved ``Toxicant`` carrier with its own
        ``TAnimalToxRecord``/``TPlantToxRecord``, run *after*
        ``_attach_plant_params``/``_attach_animal_params`` so ``sv.params``
        is already set. Verified directly against Skensved TCE: a
        ``TPlantToxRecord``'s ``Plant_name`` (e.g. "Diatoms") matches the
        carrier's own ``PlantParams.taxonomic_type`` exactly, not its
        bracketed species name; a ``TAnimalToxRecord``'s ``Animal_name``
        matches ``AnimalParams.name`` exactly for most species (Daphnia,
        Amphipod, Chironomid, Stonefly) but is a guild-level short form
        for others ("Trout" for both "Brown Trout, Lg" and "Brown Trout,
        YOY") -- so animals try an exact match first, falling back to a
        substring match. Some tox records (e.g. "Ostracod", "Bluegreens"
        in Skensved) have no matching carrier in a given scenario and are
        simply left unmatched, not an error."""
        animal_records = ScenarioIO.parse_animal_tox_records(text)
        plant_records = ScenarioIO.parse_plant_tox_records(text)
        for sv in state_vars:
            if not isinstance(sv, Toxicant) or sv.is_dissolved:
                continue
            carrier_sv = next(
                (other for other in state_vars if getattr(getattr(other, "structure", None), "n_state", None) == sv.carrier_index),
                None,
            )
            # Windows pairs them by the organism's ToxicityRecord,
            # ignoring case (TAnimal/TPlant.ChangeData, CalcRiskConc;
            # CLAUDE.md 5.81); the name matching below is the fallback for
            # files that do not write it.
            wanted = (getattr(getattr(carrier_sv, "params", None), "toxicity_record", None) or "").lower()
            if wanted:
                pool = animal_records if isinstance(carrier_sv, Animal) else plant_records
                rec = next((r for r in pool if r.chemical_index == sv.chemical_index
                            and (getattr(r, "animal_name", None) or getattr(r, "plant_name", None) or "").lower() == wanted),
                           None)
                if rec is not None:
                    sv.tox_record = rec
                    continue
            if isinstance(carrier_sv, Animal) and carrier_sv.params is not None:
                name = carrier_sv.params.name
                for rec in animal_records:
                    if rec.chemical_index == sv.chemical_index and rec.animal_name == name:
                        sv.tox_record = rec
                        break
                else:
                    for rec in animal_records:
                        if rec.chemical_index == sv.chemical_index and rec.animal_name in name:
                            sv.tox_record = rec
                            break
            elif isinstance(carrier_sv, Plant) and carrier_sv.params is not None:
                taxon = carrier_sv.params.taxonomic_type
                for rec in plant_records:
                    if rec.chemical_index == sv.chemical_index and rec.plant_name == taxon:
                        sv.tox_record = rec
                        break

    @staticmethod
    def parse_plant_params(text: str) -> list[PlantParams]:
        """Every ``PlantRecord`` in the scenario, in file order (packet D1,
        manual 4.1). ``PlantName`` is the classified ``Plant`` state
        variable's own name wrapped in brackets (e.g. state variable
        ``"Diatoms1: [Cyclotella nana]"`` for ``PlantName`` ``"Cyclotella
        nana"``), verified against all six bundled scenarios -- see
        ``PlantParams``'s docstring for how to pair them.
        """
        plants: list[PlantParams] = []
        for block in ScenarioIO._extract_blocks(text, "PlantRecord"):
            name = ScenarioIO._find_str(block, r'"PlantName":\s*"([^"]*)"')
            plant_type = ScenarioIO._find_str(block, r'"PlantType":\s*"([^"]*)"')
            if not name or not plant_type:
                continue
            surface_floating = ScenarioIO._find_str(block, r'"SurfaceFloating":\s*(TRUE|FALSE)')
            use_adaptive = ScenarioIO._find_str(block, r'"UseAdaptiveLight":\s*(TRUE|FALSE)')
            plants.append(
                PlantParams(
                    name=name,
                    plant_type=plant_type,
                    taxonomic_type=ScenarioIO._find_str(block, r'"Taxonomic_Type":\s*"([^"]*)"'),
                    macrophyte_type=ScenarioIO._find_str(block, r'"Macrophyte_Type":\s*"([^"]*)"'),
                    surface_floating=surface_floating == "TRUE",
                    wet2dry=ScenarioIO._find_float(block, r'"Wet2Dry":\s*([-\d.E+]+)'),
                    toxicity_record=ScenarioIO._find_str(block, r'"ToxicityRecord":\s*"([^"]*)"'),
                    light_sat=ScenarioIO._find_float(block, r'"EnteredLightSat":\s*([-\d.E+]+)'),
                    use_adaptive_light=use_adaptive == "TRUE",
                    min_light_sat=ScenarioIO._find_float(block, r'"MinLightSat":\s*([-\d.E+]+)'),
                    max_light_sat=ScenarioIO._find_float(block, r'"MaxLightSat":\s*([-\d.E+]+)'),
                    kp=ScenarioIO._find_float(block, r'"KPO4":\s*([-\d.E+]+)'),
                    kn=ScenarioIO._find_float(block, r'"KN":\s*([-\d.E+]+)'),
                    kco2=ScenarioIO._find_float(block, r'"KCarbon":\s*([-\d.E+]+)'),
                    q10=ScenarioIO._find_float(block, r'"Q10":\s*([-\d.E+]+)'),
                    t_opt=ScenarioIO._find_float(block, r'"TOpt":\s*([-\d.E+]+)'),
                    t_max=ScenarioIO._find_float(block, r'"TMax":\s*([-\d.E+]+)'),
                    t_ref=ScenarioIO._find_float(block, r'"TRef":\s*([-\d.E+]+)'),
                    p_max=ScenarioIO._find_float(block, r'"PMax":\s*([-\d.E+]+)'),
                    ecoeff_phyto=ScenarioIO._find_float(block, r'"ECoeffPhyto":\s*([-\d.E+]+)'),
                    red_still_water=ScenarioIO._find_float(block, r'"Red_Still_Water":\s*([-\d.E+]+)'),
                    n_half_sat_internal=ScenarioIO._find_float(block, r'"NHalfSatInternal":\s*([-\d.E+]+)'),
                    p_half_sat_internal=ScenarioIO._find_float(block, r'"PHalfSatInternal":\s*([-\d.E+]+)'),
                    max_n_uptake=ScenarioIO._find_float(block, r'"MaxNUptake":\s*([-\d.E+]+)'),
                    max_p_uptake=ScenarioIO._find_float(block, r'"MaxPUptake":\s*([-\d.E+]+)'),
                    min_n_ratio=ScenarioIO._find_float(block, r'"Min_N_Ratio":\s*([-\d.E+]+)'),
                    min_p_ratio=ScenarioIO._find_float(block, r'"Min_P_Ratio":\s*([-\d.E+]+)'),
                    resp20=ScenarioIO._find_float(block, r'"Resp20":\s*([-\d.E+]+)'),
                    kresp=ScenarioIO._find_float(block, r'"KResp":\s*([-\d.E+]+)'),
                    kmort=ScenarioIO._find_float(block, r'"KMort":\s*([-\d.E+]+)'),
                    emort=ScenarioIO._find_float(block, r'"EMort":\s*([-\d.E+]+)'),
                    ksed=ScenarioIO._find_float(block, r'"KSed":\s*([-\d.E+]+)'),
                    esed=ScenarioIO._find_float(block, r'"ESed":\s*([-\d.E+]+)'),
                    frac_sloughed=(
                        lambda v: v / 100.0 if v is not None else None
                    )(ScenarioIO._find_float(block, r'"PctSloughed":\s*([-\d.E+]+)')),
                    f_crit=ScenarioIO._find_float(block, r'"FCrit":\s*([-\d.E+]+)'),
                    pref_riffle=ScenarioIO._find_float(block, r'"PrefRiffle":\s*([-\d.E+]+)'),
                    pref_pool=ScenarioIO._find_float(block, r'"PrefPool":\s*([-\d.E+]+)'),
                    k_cap=ScenarioIO._find_float(block, r'"KCap":\s*([-\d.E+]+)'),
                    macro_vel_max=ScenarioIO._find_float(block, r'"Macro_VelMax":\s*([-\d.E+]+)'),
                    n2org=ScenarioIO._find_float(block, r'"N2OrgInit":\s*([-\d.E+]+)'),
                    p2org=ScenarioIO._find_float(block, r'"P2OrgInit":\s*([-\d.E+]+)'),
                    plant_to_chla=ScenarioIO._find_float(block, r'"Plant_to_Chla":\s*([-\d.E+]+)'),
                )
            )
        return plants

    @staticmethod
    def _attach_plant_params(text: str, state_vars: list) -> None:
        """Pair each classified ``Plant`` state variable with its own
        ``PlantRecord`` (packet D1/D2), matching by the bracketed-name
        convention -- see ``PlantParams``'s docstring in ``state.py``.
        Silently leaves ``params`` at its ``None`` default for a plant
        whose name cannot be matched (should not happen on any bundled
        scenario -- see ``test_every_plant_state_variable_gets_matched``),
        so ``Plant.rate()`` falls back rather than raising.
        """
        plants = ScenarioIO.parse_plant_params(text)
        for sv in state_vars:
            if not isinstance(sv, Plant):
                continue
            for params in plants:
                if f"[{params.name}]" in sv.name:
                    sv.params = params
                    break

    @staticmethod
    def parse_animal_params(text: str) -> list[AnimalParams]:
        """Every ``AnimalRecord`` in the scenario, in file order (packets
        D4/D5, manual 4.3). ``AnimalName`` is bracketed into its state
        variable's own name the same way ``PlantName`` is -- see
        ``AnimalParams``'s docstring.
        """
        def _bool(block: str, key: str) -> bool:
            return ScenarioIO._find_str(block, rf'"{key}":\s*(TRUE|FALSE)') == "TRUE"

        animals: list[AnimalParams] = []
        for block in ScenarioIO._extract_blocks(text, "AnimalRecord"):
            name = ScenarioIO._find_str(block, r'"AnimalName":\s*"([^"]*)"')
            if not name:
                continue
            animals.append(
                AnimalParams(
                    name=name,
                    animal_type=ScenarioIO._find_str(block, r'"Animal_Type":\s*"([^"]*)"'),
                    guild_taxa=ScenarioIO._find_str(block, r'"Guild_Taxa":\s*"([^"]*)"'),
                    sorting=ScenarioIO._find_float(block, r'"Sorting":\s*([-\d.E+]+)'),
                    f_half_sat=ScenarioIO._find_float(block, r'"FHalfSat":\s*([-\d.E+]+)'),
                    c_max=ScenarioIO._find_float(block, r'"CMax":\s*([-\d.E+]+)'),
                    b_min=ScenarioIO._find_float(block, r'"BMin":\s*([-\d.E+]+)'),
                    q10=ScenarioIO._find_float(block, r'"Q10":\s*([-\d.E+]+)'),
                    t_opt=ScenarioIO._find_float(block, r'"TOpt":\s*([-\d.E+]+)'),
                    t_max=ScenarioIO._find_float(block, r'"TMax":\s*([-\d.E+]+)'),
                    t_ref=ScenarioIO._find_float(block, r'"TRef":\s*([-\d.E+]+)'),
                    endog_resp=ScenarioIO._find_float(block, r'"EndogResp":\s*([-\d.E+]+)'),
                    k_resp=ScenarioIO._find_float(block, r'"KResp":\s*([-\d.E+]+)'),
                    k_excr=ScenarioIO._find_float(block, r'"KExcr":\s*([-\d.E+]+)'),
                    pct_gamete=ScenarioIO._find_float(block, r'"PctGamete":\s*([-\d.E+]+)'),
                    g_mort=ScenarioIO._find_float(block, r'"GMort":\s*([-\d.E+]+)'),
                    k_mort=ScenarioIO._find_float(block, r'"KMort":\s*([-\d.E+]+)'),
                    k_cap=ScenarioIO._find_float(block, r'"KCap":\s*([-\d.E+]+)'),
                    mean_weight=ScenarioIO._find_float(block, r'"MeanWeight":\s*([-\d.E+]+)'),
                    life_span=ScenarioIO._find_float(block, r'"LifeSpan":\s*([-\d.E+]+)'),
                    ave_drift=ScenarioIO._find_float(block, r'"AveDrift":\s*([-\d.E+]+)'),
                    auto_spawn=_bool(block, "AutoSpawn"),
                    unlimited_spawning=_bool(block, "UnlimitedSpawning"),
                    spawn_limit=ScenarioIO._find_int(block, r'"SpawnLimit":\s*(\d+)') or 0,
                    use_allom_c=_bool(block, "UseAllom_C"),
                    ca=ScenarioIO._find_float(block, r'"CA":\s*([-\d.E+]+)'),
                    cb=ScenarioIO._find_float(block, r'"CB":\s*([-\d.E+]+)'),
                    use_allom_r=_bool(block, "UseAllom_R"),
                    ra=ScenarioIO._find_float(block, r'"RA":\s*([-\d.E+]+)'),
                    rb=ScenarioIO._find_float(block, r'"RB":\s*([-\d.E+]+)'),
                    use_set1=_bool(block, "UseSet1"),
                    rq=ScenarioIO._find_float(block, r'"RQ":\s*([-\d.E+]+)'),
                    rto=ScenarioIO._find_float(block, r'"RTO":\s*([-\d.E+]+)'),
                    rtm=ScenarioIO._find_float(block, r'"RTM":\s*([-\d.E+]+)'),
                    rtl=ScenarioIO._find_float(block, r'"RTL":\s*([-\d.E+]+)'),
                    rk1=ScenarioIO._find_float(block, r'"RK1":\s*([-\d.E+]+)'),
                    rk4=ScenarioIO._find_float(block, r'"RK4":\s*([-\d.E+]+)'),
                    act=ScenarioIO._find_float(block, r'"ACT":\s*([-\d.E+]+)'),
                    bact=ScenarioIO._find_float(block, r'"BACT":\s*([-\d.E+]+)'),
                    frac_in_water_col=ScenarioIO._find_float(block, r'"FracInWaterCol":\s*([-\d.E+]+)'),
                    pref_riffle=ScenarioIO._find_float(block, r'"PrefRiffle":\s*([-\d.E+]+)'),
                    pref_pool=ScenarioIO._find_float(block, r'"PrefPool":\s*([-\d.E+]+)'),
                    vel_max=ScenarioIO._find_float(block, r'"VelMax":\s*([-\d.E+]+)'),
                    fishing_frac=ScenarioIO._find_float(block, r'"Fishing_Frac":\s*([-\d.E+]+)'),
                    p2org=ScenarioIO._find_float(block, r'"P2Org":\s*([-\d.E+]+)'),
                    n2org=ScenarioIO._find_float(block, r'"N2Org":\s*([-\d.E+]+)'),
                    wet2dry=ScenarioIO._find_float(block, r'"Wet2Dry":\s*([-\d.E+]+)'),
                    toxicity_record=ScenarioIO._find_str(block, r'"ToxicityRecord":\s*"([^"]*)"'),
                    fish_frac_lipid=ScenarioIO._find_float(block, r'"FishFracLipid":\s*([-\d.E+]+)'),
                    ammonia_lc50=ScenarioIO._find_float(block, r'"Ammonia_LC50":\s*([-\d.E+]+)'),
                    can_seek_refuge=_bool(block, "CanSeekRefuge"),
                    visual_feeder=_bool(block, "Visual_Feeder"),
                    burrow_index=ScenarioIO._find_float(block, r'"Burrow_Index":\s*([-\d.E+]+)'),
                    o2_ec50_growth=ScenarioIO._find_float(block, r'"O2_EC50growth":\s*([-\d.E+]+)'),
                    o2_ec50_repro=ScenarioIO._find_float(block, r'"O2_EC50repro":\s*([-\d.E+]+)'),
                    o2_lethal_conc=ScenarioIO._find_float(block, r'"O2_LethalConc":\s*([-\d.E+]+)'),
                    o2_lethal_pct=ScenarioIO._find_float(block, r'"O2_LethalPct":\s*([-\d.E+]+)'),
                )
            )
        return animals

    @staticmethod
    def _attach_animal_params(text: str, state_vars: list) -> None:
        """Pair each classified ``Animal`` state variable with its own
        ``AnimalRecord`` (packets D4/D5), matching by the bracketed-name
        convention -- see ``AnimalParams``'s docstring in ``state.py``."""
        animals = ScenarioIO.parse_animal_params(text)
        for sv in state_vars:
            if not isinstance(sv, Animal):
                continue
            for params in animals:
                if f"[{params.name}]" in sv.name:
                    sv.params = params
                    break

    @staticmethod
    def parse_chemical_states(text: str) -> list[Toxicant]:
        """Every toxicant state variable, typed and indexed.

        A convenience for inspecting a scenario's chemistry without running it;
        ``load_initial_conditions`` produces the same objects as part of the
        full state list.
        """
        chemicals = ScenarioIO.parse_chemicals(text)
        records = ScenarioIO._parse_state_records(text, chemicals=chemicals)
        return [
            ScenarioIO._make_state_var(record)
            for record in records
            if record.get("wrapper") == "TToxics"
        ]

    # How far past a state-variable block to look for its trailing keys. The
    # longest trailer in the six bundled scenarios is phosphorus' eight lines
    # (FracAvail, three Alt_FracAvail and four TP_* flags); the scan also stops
    # at the next ObjID or opening block, so the bound is only a guard.
    _TRAILER_SCAN_LINES = 40

    @staticmethod
    def _extract_state_blocks_with_context(
        text: str,
    ) -> list[tuple[str, str | None, int | None, str]]:
        """Yield ``(block_text, wrapper_class, obj_id, trailer)`` per variable.

        Structure in the scenario file::

            "TCollection": {
             "ObjID": 1020
             "TOrganism": {
              "TStateVariable": {
               ...
               }
              }
             "TN_IC": TRUE          <- the trailer
             "TN_Inflow": TRUE

        The most recent ObjID seen, and the most recent Pascal class opened
        after it, describe the block that follows. A few keys belong to the
        variable but are written after its block closes -- the Total N /
        Total P flags and FracAvail of section 5.4 -- so the lines up to the
        next ObjID or opening block are returned as the trailer.
        """
        results: list[tuple[str, str | None, int | None, str]] = []
        objid_re = re.compile(r'"ObjID":\s*(\d+)')
        wrapper_re = re.compile(r'^\s*"(T[A-Za-z0-9_]+)":\s*\{')
        lines = text.splitlines()
        obj_id: int | None = None
        wrapper: str | None = None
        index = 0
        total = len(lines)
        while index < total:
            line = lines[index]
            objid_match = objid_re.search(line)
            if objid_match:
                obj_id = int(objid_match.group(1))
                wrapper = None          # a new collection; its class follows
            wrapper_match = wrapper_re.match(line)
            if wrapper_match and wrapper_match.group(1) not in ("TStateVariable", "TCollection"):
                wrapper = wrapper_match.group(1)
            if '"TStateVariable": {' in line:
                depth = line.count("{") - line.count("}")
                cursor = index + 1
                buffer: list[str] = [line]
                while cursor < total and depth > 0:
                    buffer.append(lines[cursor])
                    depth += lines[cursor].count("{") - lines[cursor].count("}")
                    cursor += 1
                trailer: list[str] = []
                for offset in range(ScenarioIO._TRAILER_SCAN_LINES):
                    position = cursor + offset
                    if position >= total:
                        break
                    candidate = lines[position]
                    if '"ObjID"' in candidate or re.search(r'":\s*\{\s*$', candidate):
                        break
                    trailer.append(candidate)
                results.append(("\n".join(buffer), wrapper, obj_id, "\n".join(trailer)))
                index = cursor
                continue
            index += 1
        return results

    @staticmethod
    def _parse_foodweb_from_scenario(text: str):
        state_index: Dict[int, str] = {}
        has_diagenesis = False
        for block, wrapper, obj_id, _ in ScenarioIO._extract_state_blocks_with_context(text):
            name = ScenarioIO._find_str(block, r'"PName\^":\s*"([^"]+)"')
            idx = ScenarioIO._find_int(block, r'"nState":\s*(\d+)')
            layer = ScenarioIO._find_int(block, r'"Layer":\s*(\d+)')
            if layer:
                # Sediment-layer states share nState with the water column's
                # (diagenesis ammonia is 20 like water ammonia); prey are the
                # water column's.
                has_diagenesis = has_diagenesis or obj_id in _diagenesis.OBJ_IDS
                continue
            # A toxicant shares its carrier's nState (its SVType is not 0)
            # and is written "Undisplayed": without skipping it every prey
            # of a toxicant study was renamed and no animal ate (5.81).
            if ScenarioIO._find_int(block, r'"SVType":\s*(\d+)'):
                continue
            if name and idx is not None:
                state_index[idx] = _classify.display_name(wrapper, obj_id, name)
        if has_diagenesis:
            # Deposit feeders' sedimented detritus is the diagenesis bed
            # (animal.inc Diagenesis_Detr; CLAUDE.md 5.61).
            for idx, prey_name in _diagenesis.PREY_NAMES.items():
                state_index.setdefault(idx, prey_name)

        interactions = []
        for animal_block in ScenarioIO._extract_blocks(text, "TAnimal"):
            predator_name = ScenarioIO._find_str(animal_block, r'"PName\^":\s*"([^"]+)"')
            if not predator_name:
                continue
            troph_block = ScenarioIO._extract_named_block(animal_block, "TrophInt")
            if troph_block is None:
                continue
            pref_map, ecoeff_map = ScenarioIO._parse_trophint_block(troph_block)
            for idx, pref in pref_map.items():
                ecoeff = ecoeff_map.get(idx)
                if (pref is None or pref <= 0.0) and (ecoeff is None or ecoeff <= 0.0):
                    continue
                prey_name = state_index.get(idx)
                if not prey_name:
                    continue
                interactions.append(
                    {
                        "predator": predator_name,
                        "prey": prey_name,
                        "pref": pref,
                        "egestion": ecoeff,
                    }
                )

        if not interactions:
            return None

        from .foodweb import FoodWeb, FoodWebInteraction

        return FoodWeb(
            interactions=[
                FoodWebInteraction(
                    predator=item["predator"],
                    prey=item["prey"],
                    observations=0,
                    params=[],
                    diet_percent=item["pref"],
                    habitat_code=None,
                    egestion_coeff=item["egestion"],
                )
                for item in interactions
            ],
            preference_source="diet_percent",
        )

    @staticmethod
    def _extract_blocks(text: str, marker: str) -> list[str]:
        blocks: list[str] = []
        lines = text.splitlines()
        in_block = False
        depth = 0
        buffer: list[str] = []
        tag = f'"{marker}": {{'
        for line in lines:
            if not in_block and tag in line:
                in_block = True
                depth = 0
                buffer = [line]
                depth += line.count("{") - line.count("}")
                continue
            if in_block:
                buffer.append(line)
                depth += line.count("{") - line.count("}")
                if depth <= 0:
                    blocks.append("\n".join(buffer))
                    in_block = False
        return blocks

    @staticmethod
    def _parse_detrital_input(text: str):
        """The water-column detritus input record (CLAUDE.md 5.48), written
        once, in the DissRefrDetr (ObjID 1040) collection entry."""
        block = ScenarioIO._extract_named_block(text, "TDissRefrDetr (has Susp&Diss loadings)")
        return _loadings.parse_detrital_input(block) if block else None

    @staticmethod
    def _extract_named_block(text: str, marker: str) -> str | None:
        lines = text.splitlines()
        in_block = False
        depth = 0
        buffer: list[str] = []
        tag = f'"{marker}": {{'
        for line in lines:
            if not in_block and tag in line:
                in_block = True
                depth = 0
                buffer = [line]
                depth += line.count("{") - line.count("}")
                continue
            if in_block:
                buffer.append(line)
                depth += line.count("{") - line.count("}")
                if depth <= 0:
                    return "\n".join(buffer)
        return None

    @staticmethod
    def _parse_trophint_block(block: str) -> tuple[Dict[int, float], Dict[int, float]]:
        pref_map: Dict[int, float] = {}
        ecoeff_map: Dict[int, float] = {}
        for match in re.finditer(r'"Pref(\d+)":\s*([-\d.E+]+)', block):
            idx = int(match.group(1))
            pref_map[idx] = ScenarioIO._safe_float(match.group(2))
        for match in re.finditer(r'"ECoeff(\d+)":\s*([-\d.E+]+)', block):
            idx = int(match.group(1))
            ecoeff_map[idx] = ScenarioIO._safe_float(match.group(2))
        return pref_map, ecoeff_map

    @staticmethod
    def _extract_state_blocks(text: str) -> list[str]:
        blocks: list[str] = []
        lines = text.splitlines()
        in_block = False
        depth = 0
        buffer: list[str] = []
        for line in lines:
            if not in_block and '"TStateVariable": {' in line:
                in_block = True
                depth = 0
                buffer = [line]
                depth += line.count("{") - line.count("}")
                continue
            if in_block:
                buffer.append(line)
                depth += line.count("{") - line.count("}")
                if depth <= 0:
                    blocks.append("\n".join(buffer))
                    in_block = False
        return blocks

    @staticmethod
    def _apply_tss_initial(state_vars: list[StateVariable], tss_initial: float) -> None:
        for sv in state_vars:
            name = sv.name.lower()
            if name == "tss" or ("susp" in name and "solid" in name) or "total suspended" in name:
                sv.value = tss_initial
                break

    @staticmethod
    def _parse_time_series(series_blob: str) -> Dict[datetime, float]:
        entries = [seg.strip() for seg in series_blob.split(";") if seg.strip()]
        series: Dict[datetime, float] = {}
        for entry in entries:
            if "," not in entry:
                continue
            date_text, value_text = entry.split(",", 1)
            date_text = date_text.strip()
            value_text = value_text.strip()
            timestamp = ScenarioIO._parse_date(date_text)
            if timestamp is None:
                continue
            try:
                value = float(value_text)
            except ValueError:
                continue
            series[timestamp] = value
        return series

    @staticmethod
    def _parse_date(raw: str) -> datetime | None:
        for fmt in ("%d/%m/%Y", "%d.%m.%Y"):
            try:
                return datetime.strptime(raw, fmt)
            except ValueError:
                continue
        return None

    @staticmethod
    def _prompt_series(label: str) -> Dict[datetime, float]:
        _prompts.note(f"Series not found in file ({label}); enter values via CLI.")
        start = ScenarioIO._prompt_date(f"{label} start date (dd/mm/yyyy): ")
        days = ScenarioIO._prompt_int(f"{label} number of days: ")
        value = ScenarioIO._prompt_float(f"{label} value per day (m^3/day): ")
        return {start + timedelta(days=i): value for i in range(days)}

    @staticmethod
    def _prompt_time_series(label: str, value_prompt: str) -> Dict[datetime, float]:
        _prompts.note(f"Series not found in file ({label}); enter values via CLI.")
        start = ScenarioIO._prompt_date(f"{label} start date (dd/mm/yyyy): ")
        days = ScenarioIO._prompt_int(f"{label} number of days: ")
        series: Dict[datetime, float] = {}
        for offset in range(days):
            value = ScenarioIO._prompt_float(value_prompt)
            series[start + timedelta(days=offset)] = value
        return series

    @staticmethod
    def _prompt_text(prompt: str) -> str:
        if not _prompts.INTERACTIVE:
            _prompts.require(prompt)
        while True:
            value = _prompts.ask(prompt).strip()
            if value:
                return value
            _prompts.note("Input cannot be empty.")

    @staticmethod
    def _prompt_float(prompt: str) -> float:
        if not _prompts.INTERACTIVE:
            _prompts.require(prompt)
        while True:
            raw = _prompts.ask(prompt).strip()
            try:
                return float(raw)
            except ValueError:
                _prompts.note("Enter a valid number.")

    @staticmethod
    def _prompt_int(prompt: str) -> int:
        if not _prompts.INTERACTIVE:
            _prompts.require(prompt)
        while True:
            raw = _prompts.ask(prompt).strip()
            try:
                value = int(raw)
            except ValueError:
                _prompts.note("Enter an integer.")
                continue
            if value > 0:
                return value
            _prompts.note("Enter a positive integer.")

    @staticmethod
    def _prompt_date(prompt: str) -> datetime:
        if not _prompts.INTERACTIVE:
            _prompts.require(prompt)
        while True:
            raw = _prompts.ask(prompt).strip()
            try:
                return datetime.strptime(raw, "%d/%m/%Y")
            except ValueError:
                _prompts.note("Enter a date in dd/mm/yyyy format.")

    @staticmethod
    def _find_float(text: str, pattern: str) -> float | None:
        match = re.search(pattern, text)
        if not match:
            return None
        try:
            return float(match.group(1))
        except ValueError:
            return None

    @staticmethod
    def _find_str(text: str, pattern: str) -> str | None:
        match = re.search(pattern, text)
        if not match:
            return None
        return match.group(1)

    @staticmethod
    def _find_int(text: str, pattern: str) -> int | None:
        match = re.search(pattern, text)
        if not match:
            return None
        try:
            return int(match.group(1))
        except ValueError:
            return None

    @staticmethod
    def _safe_float(raw: str) -> float:
        try:
            return float(raw)
        except ValueError:
            return 0.0

    @staticmethod
    def export_state_variables(file: str, json_path: str, csv_path: str) -> list[dict]:
        path = Path(file)
        text = path.read_text(encoding="utf-8", errors="ignore")
        refuse_linked_study(text, path)
        records = ScenarioIO._parse_state_records(text)
        mapping = []
        for record in records:
            obj = ScenarioIO._make_state_var(record)
            mapping.append(
                {
                    "name": record["name"],
                    "initial": record["initial"],
                    "units": record.get("units"),
                    "mapped_class": obj.__class__.__name__,
                }
            )
        json_out = Path(json_path)
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
        csv_out = Path(csv_path)
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        with csv_out.open("w", encoding="utf-8", newline="") as handle:
            import csv

            writer = csv.DictWriter(handle, fieldnames=["name", "initial", "units", "mapped_class"])
            writer.writeheader()
            writer.writerows(mapping)
        return mapping

    @staticmethod
    def load_forcing(file: str) -> dict:
        # Placeholder for later: inflow/load time series, meteorology, etc.
        return {}

    @staticmethod
    def save_output(results, file: str) -> None:
        # Minimal CSV-like writer
        if not results:
            return
        import csv
        times, first = results[0]
        names = sorted(first.keys())
        with open(file, "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["time"] + names)
            for t, snapshot in results:
                w.writerow(
                    [t.isoformat()]
                    + [ScenarioIO._format_excel_cell(snapshot.get(n, "")) for n in names]
                )

    @staticmethod
    def save_waterflow_output(results, file: str) -> None:
        if not results:
            return
        import csv

        with open(file, "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["time", "volume_m3", "inflow_m3_per_day", "outflow_m3_per_day"])
            for t, snapshot in results:
                w.writerow(
                    [
                        t.isoformat(),
                        ScenarioIO._format_excel_cell(snapshot.get("volume_m3", "")),
                        ScenarioIO._format_excel_cell(snapshot.get("inflow_m3_per_day", "")),
                        ScenarioIO._format_excel_cell(snapshot.get("outflow_m3_per_day", "")),
                    ]
                )

    @staticmethod
    def save_inflow_outflow_series(
        inflow_series: Dict[datetime, float],
        outflow_series: Dict[datetime, float],
        file: str,
    ) -> None:
        if not inflow_series and not outflow_series:
            return
        import csv

        keys = sorted(set(inflow_series.keys()) | set(outflow_series.keys()))
        with open(file, "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["time", "inflow_m3_per_day", "outflow_m3_per_day"])
            for t in keys:
                w.writerow(
                    [
                        t.isoformat(),
                        ScenarioIO._format_excel_cell(inflow_series.get(t, "")),
                        ScenarioIO._format_excel_cell(outflow_series.get(t, "")),
                    ]
                )

    @staticmethod
    def save_temperature_series(
        epi_series: Dict[datetime, float],
        hypo_series: Dict[datetime, float],
        file: str,
    ) -> None:
        if not epi_series and not hypo_series:
            return
        import csv

        keys = sorted(set(epi_series.keys()) | set(hypo_series.keys()))
        with open(file, "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["time", "temp_epi_degC", "temp_hypo_degC"])
            for t in keys:
                epi_value = ScenarioIO._format_excel_number(epi_series.get(t))
                hypo_value = ScenarioIO._format_excel_number(hypo_series.get(t))
                w.writerow([t.strftime("%d.%m.%Y"), epi_value, hypo_value])

    @staticmethod
    def save_wind_series(
        wind_series: Dict[datetime, float],
        file: str,
    ) -> None:
        if not wind_series:
            return
        import csv

        keys = sorted(wind_series.keys())
        with open(file, "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["time", "wind_m_s"])
            for t in keys:
                wind_value = ScenarioIO._format_excel_number(wind_series.get(t))
                w.writerow([t.strftime("%d.%m.%Y"), wind_value])

    @staticmethod
    def save_light_series(
        light_series: Dict[datetime, float],
        file: str,
    ) -> None:
        if not light_series:
            return
        import csv

        keys = sorted(light_series.keys())
        with open(file, "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["time", "light_ly_d"])
            for t in keys:
                light_value = ScenarioIO._format_excel_number(light_series.get(t))
                w.writerow([t.strftime("%d.%m.%Y"), light_value])

    @staticmethod
    def save_ph_series(
        ph_series: Dict[datetime, float],
        file: str,
    ) -> None:
        if not ph_series:
            return
        import csv

        keys = sorted(ph_series.keys())
        with open(file, "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["time", "ph"])
            for t in keys:
                ph_value = ScenarioIO._format_excel_number(ph_series.get(t))
                w.writerow([t.strftime("%d.%m.%Y"), ph_value])

    @staticmethod
    def save_tss_series(
        tss_series: Dict[datetime, float],
        file: str,
    ) -> None:
        if not tss_series:
            return
        import csv

        keys = sorted(tss_series.keys())
        with open(file, "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["time", "tss_mg_l"])
            for t in keys:
                tss_value = ScenarioIO._format_excel_number(tss_series.get(t))
                w.writerow([t.strftime("%d.%m.%Y"), tss_value])

    @staticmethod
    def save_all_series(
        rows: list[tuple[datetime, dict]],
        file: str,
        model_mode: str | None = None,
        header_lines: list[str] | None = None,
        extra_columns: list[str] | None = None,
    ) -> None:
        """With ``model_mode`` the file starts with ``# model_mode: <mode>``
        (packet H13; ``regression.read_reference_csv`` reads it back).
        ``header_lines`` adds ``# key: value`` lines after it, and
        ``extra_columns`` columns after the standard ones (packet R2 A1:
        the load factor, the budget columns)."""
        if not rows:
            return
        import csv
        from . import modes as _modes

        header = [
            "time",
            "volume_m3",
            "inflow_m3_per_day",
            "outflow_m3_per_day",
            "temp_epi_degC",
            "temp_hypo_degC",
            "wind_m_s",
            "light_ly_d",
            "ph",
            "tss_mg_l",
            # The four calibration targets (packet G5, aquatox/regression.py's
            # own MODEL_COLUMNS). A caller whose row dicts do not carry these
            # keys (e.g. main.py, which does not compute them -- see
            # CLAUDE.md 5.37) gets empty cells here, the same as tss_mg_l
            # already tolerates for a scenario that produces no TSS.
            "nitrogen_total_mg_l",
            "phosphorus_total_mg_l",
            "oxygen_mg_l",
            "chlorophyll_a_ug_l",
        ] + list(extra_columns or [])
        with open(file, "w", newline="") as f:
            if model_mode is not None:
                f.write(_modes.header_line(model_mode) + "\n")
            for line in header_lines or []:
                f.write(f"# {line}\n")
            w = csv.writer(f, delimiter=";")
            w.writerow(header)
            for t, snapshot in rows:
                w.writerow(
                    [t.strftime("%d.%m.%Y")]
                    + [ScenarioIO._format_excel_cell(snapshot.get(name, "")) for name in header[1:]]
                )

    @staticmethod
    def _format_excel_number(value: float | None) -> str:
        if value is None:
            return ""
        return str(value).replace(".", ",")

    @staticmethod
    def _format_excel_cell(value) -> str:
        if value is None or value == "":
            return ""
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        if isinstance(value, (int, float)):
            return str(value).replace(".", ",")
        return str(value)

class Utils:
    @staticmethod
    def interpolate_series(series, t):
        # Stage-1: exact lookup (same as Environment); real interpolation later
        return series.get(t, 0.0)

    @staticmethod
    def calc_light_penetration():
        # Placeholder; implemented in later stages
        return 1.0
