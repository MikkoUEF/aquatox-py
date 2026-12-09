# Model modes: Aquatox and Corrected

aquatox-py runs every study in one of two model modes:

- **Aquatox mode** (`"aquatox"`, the default) reproduces Windows AQUATOX
  Release 3.2 as closely as possible, including feature interactions that do
  not conserve mass. Results in this mode are meant to be comparable with
  Windows output, and a study calibrated in this mode behaves the same when it
  is returned to Windows.
- **Corrected mode** (`"corrected"`) changes the behaviours listed below so
  that nitrogen and phosphorus are conserved and a few fixed Windows settings
  can be changed. A Corrected-mode result is not comparable with Windows
  output. Windows AQUATOX will not reproduce it when the study is written back.

This page lists every Windows AQUATOX 3.2 behaviour that the two modes treat
differently in release 1.6.1. Each entry was checked against the port's code:
it is listed only if the code branches on the mode. Behaviours that the port
reproduces from Windows in both modes are listed in the last section.

Process equations are described in the AQUATOX Technical Documentation
(Park and Clough 2018). Where the 3.2 source code differs from the printed
equations, Windows follows the source, and so does Aquatox mode. Delphi
locations below refer to the AQUATOX 3.2 source distribution (`PROGRAM`
folder). Line numbers are given only where they were checked against that
source.

## Choosing the mode

The default in every entry point is `aquatox`.

**Command line**

| tool | option |
|---|---|
| `aquatox-py run -i STUDY.txt ...` | `--mode aquatox` / `--mode corrected` |
| `python -m aquatox.curation` | `--mode {aquatox,corrected}` |
| `python -m aquatox.linked_run STUDY.txt --out PREFIX` | `--mode {aquatox,corrected}` |
| scenario files (`python -m aquatox.scenarios run my.toml`) | top-level `mode = "corrected"` |
| calibration campaign spec | top-level `mode = "corrected"` |

`aquatox-py run` refuses any other value. The ice options of entries 7-10
(`--ice-dates`, `--ice-series`, `--ice-light-transmission`,
`--under-ice-algal-depth`) and the dispersion option of entry 11
(`--vertical-dispersion`) are accepted only together with
`--mode corrected`.

**Python API**

```python
from aquatox import modes
from aquatox.core import Simulation

sim = Simulation(env=env, state_vars=state_vars, solver=solver).set_mode(modes.CORRECTED)
sim.model_mode            # "corrected"
```

- `Simulation.set_mode(mode)` (`aquatox.core`) sets `Environment.model_mode`
  on the epilimnion and on the hypolimnion, if there is one. A hypolimnion
  created later copies the epilimnion's mode.
- `aquatox.modes`: the constants `AQUATOX`, `CORRECTED` and `MODES`;
  `check(mode)` (`None` gives `"aquatox"`, an unknown value raises
  `ValueError`); `is_corrected(env)`, which every Corrected rule tests.
- Linked studies: `LinkedStudy.model_mode` (`aquatox.linked`).
- Calibration toolkit: `aquatox.evaluator.evaluate(study, ..., mode="corrected")`.
  The mode is part of the cache key and is stored in `Result.model_mode`.

**Where the mode is recorded.** The CSV that `aquatox-py run` writes starts with
`# model_mode: <mode>`, and `aquatox.regression` reads it back. The regression,
linked-study and curation reports also state the mode. Writing values from a
Corrected-mode run back to a Windows study file
(`scenario_writer.write_scenario`, `write_linked_study` with
`model_mode="corrected"`) raises a `modes.CorrectedModeWarning`.

The diagenesis layer-1 integration method (`--layer1-solver explicit|exponential`)
is a separate option. It is available in both modes and is not covered on
this page.

## Background: the phosphate clamp

Several Windows processes move N or P between two compartments that have
fixed but different nutrient-to-organic-matter ratios. When matter moves into
the richer compartment, the difference is taken from dissolved phosphate,
ammonia or nitrate, however little is left (entries 1-4). In Windows the
derivative guards of phosphate and nitrate are commented out
(`reminerl.inc`, `TPO4Obj.Derivative`, lines 2808-2810;
`TNO3Obj.Derivative`, line 2671). Phosphate can therefore end a step
negative. At the start of the next step, `CheckZeroState` (`Numerical.inc`,
nested in `TAQUATOXSegment.Integrate`, line 376) sets it to zero, and the
deficit becomes phosphorus (or nitrogen) that no flux supplied. Windows'
mass balance does not record this mass, but it shows up as drift in its
`P MB Test` and `N MB Test` outputs.

The clamp itself (`solver.zero_negative_states`) runs in both modes. The
port's budget reports what it adds as "created (clamp)". Corrected mode
removes what feeds the clamp: entries 1-5 keep each transfer within the
nutrients actually available. In the studies tested, Corrected mode creates no
phosphorus through the clamp. In Aquatox mode the amount depends on the study:
it is zero for studies that never run out of phosphate, and in a test study
with heavy draws it exceeded the external P load.

## Entries

### 1. Consumers richer in N or P than their food (consumption and defecation)

- **Windows AQUATOX 3.2.** An animal assimilates a fixed fraction of what it
  eats and keeps its own fixed N:organic and P:organic ratio. If the animal is
  richer in N or P than its food, the difference, `Cons x (PredNutr2Org -
  PreyNutr2Org)`, is taken from dissolved ammonia or phosphate
  (`reminerl.inc`, `TRemineralize.CalcAnimPredn`, from line 567). Faeces are
  booked at the ratio of the sedimented detritus they become: a
  `Def2SedLabDetr` mix of labile and refractory detritus, or the labile ratio
  `P2OrgLab`/`N2OrgLab` when sediment diagenesis is included. The difference
  from the animal's own ratio is also settled with the water, in either
  direction (`reminerl.inc`, `TRemineralize.NutrRelDefecation`, from line
  947; `State.inc`, `TStates.CalcDeposition` for the diagenesis bed). A deposit
  feeder that eats refractory sediment detritus while diagenesis is on is the
  usual case of a large draw.
- **Aquatox mode.** Same as Windows.
- **Corrected mode.** The consumer keeps its composition by homeostasis
  (Sterner and Elser 2002). It assimilates no more organic matter than the N
  and P in its assimilated food can build, `A' = min(A, E_N/r_N, E_P/r_P)`,
  and egests the rest. Faeces going to the fixed-ratio sediment detritus pools
  get a lower labile share until the N and P left over cover them. If even
  all-refractory faeces are not covered, assimilation is reduced further.
  Faeces going to the diagenesis bed carry the labile ratio when enough
  nutrient is left, otherwise all that is left. For every animal,
  eaten − assimilated × body ratio − faeces ≥ 0: the animal releases nutrients
  to the water and never takes them from it.
- **Port.** `corrected.consumer_balance`, called from
  `foodweb.FoodWeb.compute_rates`. The nutrient terms are in
  `nutrient_cycling.biota_rates`, and the faeces' N and P going to the
  diagenesis bed are in `diagenesis.deposition` (via `_deposition_inputs`).
- **Effect.** P and N mass balance (water-column phosphate, ammonia, nitrate),
  and animal growth efficiency. Among the transfers that move nutrients this
  way, consumption and defecation were the largest draws on phosphate in every
  study audited.
- **Caution: check the N and P ratios before using Corrected mode.** In
  Corrected mode an animal assimilates only what the N and P of its
  assimilated food can build. A study file whose prey carry a much lower N or
  P share than their predators therefore starves the predators. In one lake
  study, prey records with an N share of 0.01 (library value 0.09) made every
  fish egest about 90 % of its food and die out within three years. Before
  using Corrected mode, list `N2Org` and `P2Org` of all animals and the
  detritus ratios, and correct outliers.

### 2. Mortality, excretion, respiration, gamete loss and algal sinking

- **Windows AQUATOX 3.2.** Dead organisms, excreta, gametes and sinking algae
  go to labile and refractory detritus in fixed proportions
  (`Mort_To_Detr`, `Excr_To_Diss_Detr`, `PlantSink_To_Detr`, gametes to
  suspended labile detritus). The detritus pools have fixed nutrient ratios.
  The difference between the organism's ratio and the destination's ratio is
  released to the water. It is taken from the water when the destination is
  richer than the organism (`reminerl.inc`, `TRemineralize.NutrRelMortality`,
  `NutrRelGamLoss`, `NutrRelPlantSink`, `CalcAnimResp_Excr`).
- **Aquatox mode.** Same as Windows. As in the rest of the port, animal
  respiration goes to dissolved detritus.
- **Corrected mode.** Each split is routed so that the destinations hold no
  more N or P than the organism carries. The labile shares are scaled down by
  one common factor and the rest goes to the refractory pool of the same phase
  (dissolved, suspended or sedimented). When the organism's own N and P cover
  Windows' split, the split is unchanged. The same split is used for the
  detritus formed and for the nutrient terms.
- **Port.** `corrected.route`, through `nutrient_cycling.routed`. It is used in
  `nutrient_cycling.biota_rates` and `detrital_formation.formation_rates`.
- **Effect.** N and P mass balance, mostly N (mortality). Algal sinking matters
  only without diagenesis. Excretion, respiration and sinking normally release
  nutrients, so the routing changes them only when an organism is poorer than
  the destination pool.

### 3. Colonization of refractory detritus without nutrient limitation

- **Windows AQUATOX 3.2.** Colonization turns refractory detritus into labile
  detritus. The technical documentation limits it by nitrogen (Park and
  Clough 2018, eq. 158-159). In the 3.2 source that limitation is commented
  out and `NLimit := 1.0` (`reminerl.inc`, `TDetritus.Colonization`, from
  line 512; the commented formula is at line 541). Labile detritus is richer
  in N and P than refractory detritus, so the difference `Colonization x
  (Nut2OrgLab - Nut2Org_Refr)` is taken from ammonia and phosphate
  (`reminerl.inc`, `TRemineralize.NutrRelColonization`, from line 915). This
  continues when phosphate is zero.
- **Aquatox mode.** Same as the Windows source (NLimit = 1).
- **Corrected mode.** Colonization is multiplied by `min(NLimit, PLimit)`.
  NLimit is the documentation's eq. 158-159 with the constants still declared
  in the source (MinN = 0.1 g/m3, HalfSatN = 0.15 g/m3, N = NH4 + NO3). PLimit
  is `P / (P + 0.005 mg/L)`. Neither the documentation nor the source gives a
  half-saturation for P, so 0.005 mg/L is a default chosen for the port
  (`corrected.KP_COLONIZATION`), not a fitted or literature value.
- **Port.** `corrected.colonization_limit`, called from
  `state.Detritus.colonization`.
- **Effect.** P and N mass balance. In the test studies with large draws,
  colonization of dissolved refractory detritus was the single largest draw
  on phosphate and ammonia.

### 4. Uptake beyond what the water holds (availability guard)

- **Windows AQUATOX 3.2.** No limit restricts a step's uptake of dissolved
  phosphate, ammonia or nitrate to the amount present. The guards that set the
  derivative to zero for an empty pool are commented out (`reminerl.inc`,
  `TPO4Obj.Derivative`, lines 2808-2810; `TNO3Obj.Derivative`, line 2671).
  When a nutrient's state is exactly zero, its error scale is zero, so the
  adaptive step does not shorten on it. The overdraft is then removed by
  `CheckZeroState` (see the background section).
- **Aquatox mode.** Same as Windows.
- **Corrected mode.** At the end of each rate evaluation the guard checks
  phosphate, ammonia and nitrate. If `S + h x dS/dt < 0` (h the current
  Runge-Kutta step), it scales that pool's uptake U (algal assimilation and
  the N and P immobilised by colonization) by `(S/h + R + U)/U`, with a lower
  bound of 0. A process that draws on several pools takes the smallest
  factor. Its other effects are scaled with it (the alga's photosynthesis,
  O2 and CO2; colonization's refractory-to-labile transfer), so the cut
  creates nothing. Inputs are not limited.
- **Port.** `corrected.availability_guard`, called in the rate function built
  by `solver.ODESolver._make_rate_fn`. The audit books the changes under the
  term "availability guard".
- **Effect.** P and N mass balance, and algal growth when a nutrient is
  exhausted. In the studies audited, entries 1-3 removed most draws, so the
  guard had little left to do (0 kg P).

### 5. Algal nutrient limitation at zero nutrient with a zero half-saturation constant

- **Windows AQUATOX 3.2.** With external nutrients, `PO4Limit` and `NLimit`
  return 1 when the nutrient concentration plus the half-saturation constant
  is exactly zero (`plant.inc`, `TPlant.PO4Limit`, lines 1079-1080;
  `TPlant.NLimit`, same rule). An alga with KPO4 = 0 (or KN = 0) is therefore
  never limited, even when phosphate (nitrogen) is zero. The documentation's
  eq. 52-54 (Park and Clough 2018) has no such special case.
- **Aquatox mode.** Same as Windows.
- **Corrected mode.** The limitation is 0 when the concentration is 0 or
  less, whatever the half-saturation constant.
- **Port.** `photosynthesis.nutrient_limit(..., corrected=)`, used by
  `algae.nutrient_limits`, `algae.after_step` (the per-step limitation that
  other processes read) and `algae.macrophyte_net_rate`.
- **Effect.** Algal growth on an empty pool. Together with entry 4, this
  growth is a source of phosphate overdraft in Aquatox mode.

### 6. Shared sediment mixing coefficients (W12, KL12) in a stratified segment

- **Windows AQUATOX 3.2.** The particle-mixing and diffusion coefficients
  between diagenesis layers 1 and 2, `W12` and `KL12`, are fields of the
  diagenesis parameter record (`Diagenesis.pas`, `Diagenesis_Rec`, line 98).
  When a segment stratifies, the hypolimnion segment gets a pointer to the
  same record (`State.inc`, line 8300). `TStates.CalculateSOD` (`State.inc`,
  from line 901) writes W12 and KL12 into that record. At the start of each
  step it runs for the epilimnion and then for the hypolimnion
  (`Numerical.inc`, `TAQUATOXSegment.Derivs`). As a result, the epilimnion's
  steady-state layer 1 is solved with its own coefficients, but every
  derivative in the step, including the epilimnion bed's, reads the
  hypolimnion's. With a steady-state layer 1 the two disagree: layer 2 of the
  epilimnion bed gains P, N and Si that no flux supplies. Windows' bed
  results include this gain, and it appears as drift in Windows' mass
  balance tests.
- **Aquatox mode.** Same as Windows: after both CalculateSOD calls, the
  epilimnion's `kl12` and `w12` are set to the hypolimnion's.
- **Corrected mode.** Each layer keeps its own coefficients, which conserves
  mass.
- **Port.** `diagenesis.share_mixing`, called from the step-start hook in
  `solver.ODESolver` after `diagenesis.calculate_sod` has run for both
  segments. The budget reports the resulting imbalance as
  `layer1_exchange_kg` (`budget.py`).
- **Effect.** P, N and Si mass balance of stratified studies with sediment
  diagenesis, mainly through the bed. In a test study with a steady layer 1,
  Aquatox mode created P and N equal to about 3 % of the external load over
  two years. Corrected mode created less than 0.05 %. The dynamic layer 1 is
  affected too, but this was not quantified. Unstratified studies, studies
  without diagenesis and linked studies (one record per segment in Windows)
  are not affected.

### 7. Ice cover: the temperature rule

- **Windows AQUATOX 3.2.** There is no ice state. A segment is treated as
  ice-covered whenever its water temperature is below `Ice_Cover_Temp`: 3.0
  °C in standing fresh water, 0.0 °C in streams (`State.inc`,
  `TStates.Ice_Cover_Temp`, lines 405-416). This test switches the light
  reduction (entry 8), wind (set to 0; `State.inc`,
  `TWindLoading.CalculateLoad`, line 7771), reaeration (`KReaer = 0`;
  `reminerl.inc`, `TO2Obj.KReaer`, line 1448), detritus sedimentation
  (doubled; `reminerl.inc`, `TSuspendedDetr.Sedimentation`, line 1763), the
  under-ice algal layer (entry 9) and volatilisation (entry 10).
- **Aquatox mode.** Only the temperature rule is allowed.
- **Corrected mode.** The temperature rule is the default. Optionally, ice
  cover can come from observed ice-on/ice-off dates (`--ice-dates`,
  `ice_dates`) or from a daily ice table (`--ice-series`, `ice_series`; ice
  as 0/1 or a fraction counted as ice at or above `--ice-fraction-threshold`,
  default 0.5). All ice gates then read that one signal. Days or ice years
  that the file does not cover fall back to the temperature rule for all
  gates together, with a warning.
- **Port.** `ice.IceSettings`, `ice.build`, `ice.is_ice`; `ice.set_ice`
  raises `ValueError` for anything other than the Windows rule in Aquatox
  mode. The gates are in the run loop of `core.Simulation` (light, wind),
  `oxygen.site_k_reaer`, `detrital_formation.sedimentation`,
  `algae.depth_bottom` and the toxicant fate terms.
- **Effect.** Timing and length of the ice season, and with it winter
  oxygen (no reaeration), light, sedimentation and the under-ice algal layer.
  Mass balances are not affected.

### 8. Light transmission under ice

- **Windows AQUATOX 3.2.** Under ice, the epilimnion's light is multiplied by
  0.15 (`State.inc`, `TLight.CalculateLoad`, lines 7721-7724; Wetzel 2001).
- **Aquatox mode.** Fixed at 0.15.
- **Corrected mode.** 0.15 by default. It can be set with
  `--ice-light-transmission` / `ice_light_transmission` (0-1), or per day
  through a `light_transmission` column in the ice series.
- **Port.** `ice.light_transmission`, used in `core.Simulation`'s run loop
  (daily light and the maximum-light reference).
- **Effect.** Winter primary production and oxygen.

### 9. Phytoplankton confined to the top 2 m under ice

- **Windows AQUATOX 3.2.** Under ice (the test uses `<=` here, not `<`), when
  the epilimnion's mean thickness is more than 2 m, phytoplankton are placed
  in the top 2 m: the depth used for their light climate is set to 2.0 m
  (`plant.inc`, `TPlant.DepthBottom`, line 961).
- **Aquatox mode.** Fixed at 2 m.
- **Corrected mode.** 2 m by default. It can be set with
  `--under-ice-algal-depth M` / `under_ice_algal_depth_m`, or removed with
  `none`, so that the normal mixing depth applies under ice too.
- **Port.** `ice.algal_depth` and `ice.parse_depth`, used in
  `algae.depth_bottom`.
- **Effect.** Light limitation of phytoplankton in winter, and with it winter
  and early-spring chlorophyll a and surface oxygen. In a test study, the
  2 m confinement alone produced a late-winter algal bloom that the
  observations did not show. Mass balances are not affected.

### 10. Toxicant volatilisation under ice

- **Windows AQUATOX 3.2.** An organic toxicant volatilises only when the water
  temperature is above `Ice_Cover_Temp` and only in the epilimnion
  (`toxprocs.inc`, `TToxics.Volatilization`, line 204).
- **Aquatox mode.** The port does not apply the temperature gate, so
  volatilisation continues under ice. This is a known fidelity difference from
  Windows that affects toxicant studies only. Applying the gate in Aquatox
  mode is planned.
- **Corrected mode.** The same as Aquatox mode on the temperature rule. When
  an ice-dates or ice-series source (entry 7) covers the day and says ice,
  volatilisation is switched off.
- **Port.** `toxicant.volatilization_off_under_ice`, used in the toxicant's
  dissolved fate terms (`toxicant._dissolved_terms`).
- **Effect.** Toxicant mass in the water in winter. Nutrient and organic
  matter budgets are not affected. This is the only entry where neither mode
  reproduces Windows by default.

### 11. Epilimnion-hypolimnion dispersion of a stratified single segment

- **Windows AQUATOX 3.2.** While a single segment is stratified, the
  dispersion between epilimnion and hypolimnion comes from the retention time
  R: Straskraba's empirical `1.37e4 x R^-2.269` m2/d for R up to 180 days,
  otherwise the thermocline equation, which uses the temperature gradient and
  the thermocline area (`State.inc`, `TStates.CalcVertDispersion`, from line
  6531; Park and Clough 2018, eq. 19-20). In a lake segment whose short
  retention time comes from horizontal through-flow, the empirical form gives
  a large dispersion, and the segment is in effect mixed although the
  temperature profile says it is stratified. This is a property of the
  formulation, not a defect of the program.
- **Aquatox mode.** Same as Windows. Any other setting is refused.
- **Corrected mode.** As Windows by default (`aquatox`). With `temperature`,
  the thermocline equation is used whatever the retention time. With a
  positive number, the dispersion is that constant (m2/d) while the segment
  is stratified. While the segment is mixed, the dispersion is 0 in every
  setting, as in Windows.
- **Port.** `hypolimnion.vertical_dispersion` (a dispatch on
  `Environment.vertical_dispersion_setting`), set with
  `Simulation.set_vertical_dispersion` after `set_mode`, the command-line
  option `--vertical-dispersion`, `evaluator.evaluate(vertical_dispersion=)`
  and the campaign spec's `[model] vertical_dispersion`. The setting is
  recorded in the CSV header (`# vertical_dispersion: ...`). Linked studies
  are refused: there the exchange between a linked pair comes from its link
  data.
- **Effect.** Exchange of heat-independent constituents (nutrients, oxygen,
  plankton) across the thermocline, and with it deep-water oxygen and
  phosphorus in summer. Mass balances are not affected.

### 12. A stiff, nearly extinct organism and the adaptive step

- **Windows AQUATOX 3.2.** All state variables go through the same
  error-controlled Cash-Karp Runge-Kutta step (`Numerical.inc`,
  `TAQUATOXSegment.AdaptiveStep`, from line 228). An organism near
  extinction with a very large loss rate (for example the high-temperature
  mortality of an animal above its maximum temperature: Park and Clough
  2018, chapter 4, nonpredatory mortality, eq. 113 ff.) sits close to its quasi-steady value input/loss. Its loss
  rate times the step can reach the stability limit of the explicit method,
  so the step size shrinks to a few minutes for as long as the condition
  lasts. Windows' small-value and extinction rules do not catch such an
  organism when it still receives a loading. The results are correct, but a
  run can take hours.
- **Aquatox mode.** Same as Windows: no special rule, so results are
  comparable step by step.
- **Corrected mode.** An organism below 1e-6 mg/L whose loss rate lambda
  gives `lambda x h >= 2` for the current step h (tested only for an
  organism that limited the previous step) is moved over the step by the
  exact solution of `dB/dt = S - lambda B` with lambda held over the step, and
  left out of the error test. In the Runge-Kutta stages it is held at its mean
  over the step, so the flows other states receive from it equal its change
  less its input: nitrogen and phosphorus stay conserved. A run in which no
  small organism limits the step is unchanged bit for bit.
- **Port.** `solver.quasi_steady_update` and the stiff-organism test in
  `solver.ODESolver` (`STIFF_BIOMASS`, `STIFF_LAMBDA_H`); the counts are in
  `SolverStats.quasi_steady` and `stiff_checks`, and
  `ODESolver.quasi_steady_rule = False` gives the plain solver.
- **Effect.** Run time, by up to two orders of magnitude in the affected
  periods. In the tests, the affected organism stayed within about 2e-10 mg/L
  of the plain error-controlled solver, and the other outputs within the
  study's relative error. In the EPA examples, only Lake George is affected
  (a mysid above its maximum temperature in summer). The other example studies
  give identical results with and without the rule.

## Options that are the same in both modes

### Control-run emulation (`--control-run`)

- **Windows AQUATOX 3.2.** A control run is a second run of the study with
  some inputs changed as the study's control-run options say: zero initial
  conditions, no inflow loads, no point-source, direct-precipitation or
  non-point-source loads, and loading multipliers reset to 1, separately for
  nutrients, detritus, sediments and toxicants (`AQSTUDY.inc`,
  `TAQUATOXSegment.SetupControlRun`, from line 393; `global.pas`,
  `Control_Opt_SubRec` and `Has_Alt_Loadings`). Organisms are not changed.
  Windows stores the control run's results next to the study's own
  ("perturbed") results.
- **aquatox-py, both modes.** `--control-run` applies the study's control-run
  options before running, in the same way, and prints one note per change.
  It does not branch on the mode. Comparisons with stored Windows output
  choose the control run or the perturbed run explicitly
  (`regression.select_reference_run`) and warn when a normal run is compared
  with a control run that changes something the study uses.
- **Port.** `control_run.parse`, `control_run.apply`, `control_run.changes`;
  `evaluator.evaluate(control_run=True)`; `postprocess.from_study(control_run=)`.
  Not emulated, and refused: toxicants carried by other compartments, linked
  studies, sand-silt-clay sediments, and zero initial conditions for solids or
  diagenesis variables.

## Tools that follow the mode

These tools do not change model results, but they report differently by
mode:

- **Curation check `refractory_deposit_feeding`** (`curation.check_refractory_deposit_feeding`).
  In Aquatox mode it fires when an animal prefers refractory sediment
  detritus while diagenesis is on, because that diet draws on phosphate
  (entry 1). In Corrected mode the finding is reported as `informational`
  and does not block, because the draw no longer occurs.
- **The scenario runner's daily diagnostics** (`aquatox.scenarios`) compute
  algal nutrient limitation with the run's mode, using entry 5's rule in
  Corrected mode.
- The evaluation database and calibration results store the mode with each
  study, so runs in different modes are never pooled.

## Candidates not listed as mode differences

These Windows behaviours are known, but the 1.6.1 code does not branch on
them by mode. Both modes reproduce Windows, unless
stated otherwise:

- **The phosphate (and nitrogen) zero clamp itself** (`CheckZeroState`,
  `solver.zero_negative_states`). The clamp runs in both modes, and the
  budget books it as "created (clamp)". Corrected mode only removes what
  feeds it (entries 1-5). See the background section.
- **Denitrification in a steady-state diagenesis layer 1 is not booked in the
  mass balance** (`Diagenesis_Calcs.pas`: denitrification is tracked only for
  layer 2 or a non-steady layer 1). The port does the same in both modes. It
  also reports the amount in a separate diagnostic column,
  `N Denitr. Sed. L1 (not in Windows MB)`. No mode branch.
- **The steady-state layer-1 concentrations set by CalculateSOD at each step
  start** (the layer-1 phosphate "set", which Windows' mass balance does not
  track). The budget reports it as `layer1_kg` in both modes. No mode
  branch. The part of the layer-1 imbalance that depends on the mode is the
  shared W12/KL12 (entry 6).
- **Organic P in an inflow above the Total-P inflow**
  (`reminerl.inc`, `TotNutrient_Dynamic_Inflow`: the dissolved remainder is
  clamped at zero, which adds P). The port does the same in
  `nutrient_cycling.nutrient_loading` in both modes. It can be diagnosed
  with `p_ledger` (term `tp_inflow_clamp`). No mode branch.
- **Colonization's oxygen term without the documented anaerobic floor**
  (source `O2/(0.75 + O2)`, unlike the printed equations). Both modes follow
  the source. Only the nutrient limitation (entry 3) depends on the mode.
- **The epilimnion-only condition of the volatilisation gate.** Neither mode
  implements it. Entry 10 covers the temperature/ice part, which is reachable
  only through Corrected-mode ice options.
- **The body-ratio requirement of entry 1 applies to gross assimilation**,
  not to net growth (assimilation minus respiration). A net-growth form was
  tested as a patch on two lake segments and changed results little, so it is
  not implemented.
- **The dynamic layer-1 integration method** (`--layer1-solver exponential`).
  This option is not a mode. It is available in both modes, and the explicit
  default matches Windows.

## Reference

Park, R.A. and Clough, J.S. (2018). *AQUATOX (Release 3.2) Modeling
Environmental Fate and Ecological Effects in Aquatic Ecosystems. Volume 2:
Technical Documentation.* U.S. Environmental Protection Agency,
Washington, DC.

Sterner, R.W. and Elser, J.J. (2002). *Ecological Stoichiometry.* Princeton
University Press.

Wetzel, R.G. (2001). *Limnology: Lake and River Ecosystems*, 3rd ed.
Academic Press.
