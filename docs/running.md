# Running a study

`aquatox-py` runs a study file (`.txt`) saved by Windows AQUATOX 3.2 and writes
the simulated series. Everything the run needs (period, reporting interval,
solver settings, parameters, loadings, the flags saying how each forcing is
read) comes from the study file, so a run needs no answers and is safe in a
batch job.

```bash
pip install aquatox-py            # Python 3.10 or newer
aquatox-py run -i "Lake George NY.txt"
```

This writes `Lake George NY_series.csv` next to the study. `aquatox-py run`
takes exactly the options of `python main.py` in the source tree.

## Choosing the period and the output

| Option | Effect |
|---|---|
| `-i`, `--input FILE` | The study file (required). A misspelt name gets a "did you mean" hint. |
| `--all-series-csv FILE` | Where to write the series (default `<study>_series.csv`). |
| `--foodweb-excel FILE` | Write the food-web matrices (`.xml` or `.xlsx`) instead of the series. |
| `--start DATE`, `--end DATE` | Run a sub-period. Dates as `15.10.2020`, `15/10/2020` or `2020-10-15`. |
| `--extend` | Allow `--end` after the study's last day; the forcing repeats yearly. |
| `--dt DAYS` | Reporting interval (default: the study's `StoreStepSize`). |
| `--food-web FILE` | Interspecies `.cn` file, used only when the study has no trophic data. |
| `--progress` | One line per simulated month to stderr (date, wall time, solver steps). |
| `--interactive` | Choose forcing modes by hand and confirm before writing. Off by default. |

The start may not be before the study's first day (its initial conditions
belong to that day). A date that looks like month/day/year is refused with
the corrected spelling.

```bash
aquatox-py run -i "Lake Jesup FL.txt" --start 1996-03-13 --end 1997-12-31 \
    --all-series-csv jesup.csv --progress
```

## Model mode

`--mode aquatox` (default) reproduces Windows AQUATOX 3.2, including the way it
keeps each compartment at a fixed N:organic and P:organic ratio by taking the
difference from (or giving it to) the dissolved nutrients.

`--mode corrected` conserves N and P: no process draws dissolved N or P to make
up a ratio difference. Animals egest what their food's N and P cannot build,
organism losses go to refractory detritus when they lack the nutrients for
labile detritus, and nutrient uptake is limited to what the water holds.
Corrected results are not comparable with Windows, and writing them back to a
study for Windows raises a warning (see [study_file_writing.md](study_file_writing.md)).

```bash
aquatox-py run -i "Lake George NY.txt" --mode corrected --all-series-csv george_corrected.csv
```

## Sediment diagenesis: `--layer1-solver`

For a study with a dynamic (non-steady) diagenesis layer 1, `--layer1-solver
exponential` solves each layer-1 equation exactly over the step and evaluates
the fluxes to and from layer 1 at the step-mean value. It conserves mass and
removes layer 1 as the limit on the step size, which can make long runs many
times faster. The default `explicit` integrates layer 1 with everything else,
as Windows does. The option has no effect on a steady layer 1.

```bash
aquatox-py run -i "Onondaga Lake NY Sed Diagenesis.txt" --layer1-solver exponential
```

## Spin-up: `--spinup-years N`

Initial sediment stocks and biomasses are often far from what the forcing
sustains. With `--spinup-years N` the period's own forcing is run for N years
first (water column, hypolimnion, sediment and diagenesis layers, organisms
and volume all carry over), and the reported run starts from that end state.
A pass shorter than the period ends on an anniversary of the start date, so
the season continues. Budgets (`--budget`) cover the reported run only.
Default 0.

## Ice cover (Corrected mode only)

By default ice is assumed whenever the water is below 3 °C (0 °C in streams),
as in Windows. That one test switches six processes: light under ice,
wind, reaeration, detritus sedimentation, the depth of the under-ice
phytoplankton layer, and volatilisation. In Corrected mode the ice signal can
come from data instead:

| Option | Effect |
|---|---|
| `--ice-dates CSV` | `;`-separated, `ice_on;ice_off` per winter (dd.mm.yyyy). An optional header row is skipped. Ice from ice-on (inclusive) to ice-off (exclusive). |
| `--ice-series CSV` | `;`-separated daily table `date;ice[;ice_thickness_m;snow_thickness_m;light_transmission]`. `ice` is 0/1 or a fraction. |
| `--ice-fraction-threshold X` | A fraction in `--ice-series` counts as ice at or above X (default 0.5). |
| `--ice-light-transmission X` | Fraction of light passing the ice (default 0.15, the Windows value). A daily `light_transmission` overrides it. |
| `--under-ice-algal-depth M` | Phytoplankton layer under ice, m (default 2, Windows); `none` = no confinement. |

Give either dates or a series, not both. Winters (1 July - 30 June) or days the
file does not cover fall back to the temperature rule, with a warning.

```text
ice_on;ice_off
05.12.1989;02.04.1990
```

```bash
aquatox-py run -i "Onondaga Lake NY Sed Diagenesis.txt" --mode corrected \
    --ice-dates ice_dates.csv --under-ice-algal-depth none
```

## Load scenarios: `--scale-load`

`--scale-load P=0.8` (or `P=0.8,N=1.0`) scales the external load for the run
without editing your study. P covers phosphate (total P where the study gives
it), the detrital input and organisms' own loadings; N covers nitrate and
ammonia. Every loading slot (inflow, point source, direct precipitation,
non-point source) is scaled, constants and series alike. The scaled copy is
written next to the output (`<study>_P0.8.txt`, a file Windows can open) and
the factors are recorded in the CSV header.

```bash
aquatox-py run -i my_study.txt --scale-load P=0.5 --all-series-csv my_study_P05.csv
```

The scaling reads loading series whose dates are written `dd/mm/yyyy` (e.g.
`08/01/1992`) or `d.m.yyyy` (e.g. `1.1.1972`, as Windows writes them with a
Finnish date format), and the scaled copy writes every series as `dd/mm/yyyy`,
which Windows AQUATOX reads back.

## The output CSV

The file uses `;` between fields and `,` as the decimal mark (it opens
directly in a spreadsheet with a comma-decimal locale). It starts with
comment lines, then a header row:

```text
# model_mode: aquatox
# scale_load: P=0.5            (only when used; also layer1_solver, spinup_years, ice)
time;volume_m3;inflow_m3_per_day;outflow_m3_per_day;temp_epi_degC;...
```

| Columns | Meaning |
|---|---|
| `time` | Day, `dd.mm.yyyy`. |
| `volume_m3`, `inflow_m3_per_day`, `outflow_m3_per_day` | Water balance. |
| `temp_epi_degC`, `temp_hypo_degC`, `wind_m_s`, `light_ly_d`, `ph`, `tss_mg_l` | Forcing as used by the run (wind 0 and light reduced under ice). |
| `nitrogen_total_mg_l`, `phosphorus_total_mg_l`, `oxygen_mg_l`, `chlorophyll_a_ug_l` | The four calibration targets; the epilimnion's while stratified, else the whole column. |
| `P Tot. Mass` ... `N Loss Denitrif.` | Only with `--budget`; see [budgets.md](budgets.md). |
| `ice` | 1 on ice days (from the active ice source), else 0. |
| `secchi_m` | Secchi depth from the light extinction, m (empty without light inputs). |
| `hypo_oxygen_mg_l`, `hypo_phosphorus_total_mg_l`, `hypo_nitrogen_total_mg_l`, `hypo_chlorophyll_a_ug_l`, `hypo_PO4_mg_l`, `hypo_NH4_mg_l`, `hypo_NO3_mg_l` | Hypolimnion values; empty while the lake is mixed. |

## When something is wrong

A command-line mistake (unknown mode, bad date, missing file, a period outside
the study) prints `error: ...` and exits with code 2. A study that lacks a
value the model needs stops with a `MissingScenarioData` error naming it,
instead of silently using a default; `--interactive` lets you enter it by hand.
A run without any inflow or outflow series exits with code 1.

See also [observations_and_indicators.md](observations_and_indicators.md),
[budgets.md](budgets.md) and [linked_studies.md](linked_studies.md).
