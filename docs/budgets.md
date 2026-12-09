# Nitrogen and phosphorus budgets

The engine can keep a complete N and P budget of a run: what entered, what
left, what the sediment held back, and what the model itself created. The
budget only reads the states; a run with it switched on gives exactly the same
results as one without (it takes about 1.7 times as long).

## Budget columns in the series CSV

```bash
aquatox-py run -i "Lake George NY.txt" --budget --all-series-csv george.csv
```

The run prints one line per nutrient and appends daily columns, named as
Windows AQUATOX names its mass-balance outputs (kg, cumulative from the start
of the run):

```text
P budget, kg: load 141.212, losses 93.9508, created 210.255, change 257.51, residual -0.00573
N budget, kg: load 10795, losses 6088.51, created 0, change 4706.45, residual -0.0185
```

| Column (`P ...` and `N ...`) | Meaning |
|---|---|
| `Tot. Mass` | Nutrient mass in the lake: water, organisms, detritus, the diagenesis bed. |
| `Tot. Load` | Cumulative external load (dissolved forms, detritus, organisms; for N also fixation). |
| `Tot. Loss` | Cumulative losses: washout, burial, fishing, insect emergence; for N also denitrification. |
| `Burial` | Burial out of the diagenesis bed or into buried detritus. |
| `Loss Fishing`, `Loss EmergeI` | Fishing and insect emergence. |
| `Created (port)` | Mass the model created by setting negative states to zero (no Windows column). |
| `MB Test` | `Tot. Mass + Tot. Loss - Tot. Load`: constant when the books close. |
| `N Loss Denitrif.` | N only: denitrification in the water and the sediment. |

As in Windows, a day's row holds the totals at the start of that day. The mass
is the whole lake also while stratified (Windows writes only the epilimnion's
then, so compare with Windows on mixed days). With `--spinup-years`, the
budget covers the reported run, not the spin-up.

## Reading the summary line

| Term | Meaning |
|---|---|
| `load` | Everything entering over the run. |
| `losses` | Everything leaving. |
| `created` | Mass added because a state went below zero and was reset to zero at the start of a step. |
| `change` | Mass at the end minus mass at the start. |
| `residual` | `change - (load - losses + layer-1 term + created + other)`: what no term explains. It should be near zero; a large residual means the accounting itself is incomplete. |

**Created phosphorus** is the number to watch. In Aquatox mode some processes
keep fixed nutrient ratios by drawing dissolved phosphate; when the water
holds too little, phosphate goes negative and is reset to zero, which adds
P that never entered the lake. The example above (Lake George, first half of
1971) creates more P than it loads. The same period in Corrected mode:

```text
P budget, kg: load 141.212, losses 178.101, created 0, change -36.8948, residual -0.00546
```

A study that creates a noticeable share of its P load responds weakly or even
in the wrong direction to load scenarios. The calibration tools refuse a study
whose baseline creates more than 1 % of its external P load (configurable).

## Budget in Python

```python
from aquatox.evaluator import evaluate

r = evaluate("Lake George NY.txt", mode="corrected", budget=True)
b = r.output.extras["budget"]                # single-segment study
p = b["P"]
print(p["load_kg"], p["losses_kg"], p["created_kg"], p["change_kg"], p["residual_kg"])
print(p["by_year"])                          # per calendar year: masses, load, losses, terms
print(p["terms_kg"])                         # every named flux, e.g. "washout: ...", "fishing: animals: ..."
```

Fields per nutrient: `load_kg`, `losses_kg`, `created_kg`, `change_kg`,
`residual_kg`, `mass_start_kg`, `mass_end_kg`, `layer1_kg` and
`layer1_exchange_kg` (the steady-state diagenesis layer 1, which Windows
leaves out of its balance), `other_kg` (dilution and concentration at volume
changes, stratification events), `terms_kg` and `by_year`.

The same accounting can wrap any `Simulation` run:

```python
from aquatox import budget
from aquatox.core import Simulation

sim = Simulation.from_parsed(*Simulation.parse_scenario("Lake George NY.txt")).set_mode("aquatox")
b = budget.start()
try:
    sim.run()
finally:
    budget.stop()
summary = b.summary()["budget"]              # {"P": {...}, "N": {...}}
daily = budget.windows_columns(b)            # date -> {"P Tot. Mass": ..., ...}
```

## Where the created phosphorus comes from: the P audit

`aquatox.p_audit` books every change of the P mass at each solver step: the
reset of negative states (`clamp`), work done at a step start
(`step_start_set`), the Runge-Kutta update split into external fluxes and the
rate residual, dilution, and events between days. The phosphate pool's
derivative is split per process, and each clamp that refills phosphate is
charged to the processes that drew it below zero.

```bash
python -m aquatox.p_audit "Lake George NY.txt" 1970-12-30 1971-12-30 p_audit.json corrected
```

Arguments: study, first and last day (`YYYY-MM-DD`), output JSON, and the
model mode (optional, default `aquatox`). The one-line printout gives the P
mass at start and end, load minus loss, the unexplained part and the clamp.
Useful keys in the JSON:

| Key | Content (kg) |
|---|---|
| `categories_kg` | Totals per bookkeeping category (`clamp`, `rk_external`, `rk_residual`, `dilution`, ...). |
| `external_kg` | Loads and losses by name. |
| `clamp_by_state_kg` | Created P per state variable. |
| `po4_process_kg` | Integrated phosphate flux per process. |
| `po4_clamp_attribution_kg` | Created P charged to the processes that drew phosphate negative. |
| `pools_start_kg`, `pools_end_kg`, `daily` | P by pool, and day by day. |

## Linked studies

A linked run keeps a budget per segment, with what each segment receives
from its upstream neighbours (`washin`), and a lake budget built from the
segments: load, outflow through the outlets (all washout minus all washin),
retention (1 - outflow / load), created mass. See
[linked_studies.md](linked_studies.md) (`--budget` of
`python -m aquatox.linked_run`, or `evaluate(..., budget=True)`, which returns
it as `Result.budget`).

## Soundness checks before calibration

`python -m aquatox.curation` runs checks that need only the study (and,
optionally, observations): parameters outside the range of the bundled EPA
studies and the AQUATOX library, half-saturation constants of zero, inflow
organic N or P above the given total, one alga excluding all others, Windows'
`P MB Test` / `N MB Test` drift in the run stored in the study, the water
balance, fishing, and deposit feeders eating refractory sediment detritus
under diagenesis. With `--dynamic` it also runs the model twice: for created P
against the P load, and for the sign of the chlorophyll response to a P-load
cut.

```bash
python -m aquatox.curation -i "Onondaga Lake NY Sed Diagenesis.txt" --embedded \
    --dynamic --mode corrected --report-md curation.md
```

Other options: `--hertta FILE` (an observation table as described in
[observations_and_indicators.md](observations_and_indicators.md)), `--start`
and `--end` (`YYYY-MM-DD`, the window of the dynamic checks), `--eval-years`
(years of the load-response check; default the second half of the window).
The exit code is 1 when any check fires, 0 otherwise.
