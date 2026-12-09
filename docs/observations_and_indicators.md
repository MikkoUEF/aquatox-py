# Observations and performance indicators

The engine compares a run with measured total P (TP), total N (TN),
dissolved oxygen (O2) and chlorophyll a (Chl-a), and reports bias, RMSE and
the usual goodness-of-fit indicators. Observations come either from a table
you supply or from the observation series the study file itself carries.

## Comparing a run from the command line

```bash
aquatox-py run -i "Lake George NY.txt" --mode corrected \
    --all-series-csv george.csv --compare-observations observations.csv
```

This prints a table and writes `george_observations.csv` (next to the series
file, `;`-separated). Only observations inside the run period are used.

| Option | Effect |
|---|---|
| `--compare-observations CSV` | The observation table (format below). |
| `--season LIST` | Comma-separated seasons: `all`, `jja` (June-August), `summer` (same as `jja`), `mjjaso` (May-October). Default `all,jja,mjjaso`. |

The comparison needs a model row on every observation day: keep the
study's daily `StoreStepSize` or add `--dt 1`.

## The observation table

A comma-separated file with a header row and these columns (other columns are
ignored):

| Column | Content |
|---|---|
| `Site` | Sampling site name (free text). |
| `date` | Sampling day, `YYYY-MM-DD`. |
| `depth` | Sampling depth in m; empty for a composite or surface sample. |
| `Value` | The measured value. |
| `Unit` | Unit of `Value`: `ug/l`, `µg/l` or `mg/l` (TP, TN); `mg/l` (O2); `ug/l`, `µg/l` or `mg/m3` (Chl-a). Case does not matter. |
| `Flag` | Empty for a normal value. Any text (e.g. `L` for below the quantification limit) keeps the row but marks it not usable. |
| `AnalyteCode` | `PTOT` = TP, `NTOT` = TN, `O2D` = O2, `CP` = Chl-a. Other codes are skipped. |

Values are converted to the model's units (TP and TN in mg/L, O2 in mg/L,
Chl-a in µg/L). A unit the reader does not know is never guessed: the row is
kept but marked not usable.

```text
Site,date,depth,Value,Unit,Flag,AnalyteCode
Station 1,1971-05-20,1.0,6,ug/l,,PTOT
Station 1,1971-05-20,1.0,10.2,mg/l,,O2D
Station 1,1971-05-20,,2.5,ug/l,,CP
Station 1,1971-05-20,30.0,9.0,mg/l,,O2D
Station 1,1971-06-10,,0.5,ug/l,L,CP
```

**Surface and deep samples.** There is no separate surface column: the depth
decides. A sample with an empty depth or a depth of 2 m or less is a surface
sample; 2-8 m is mid-depth, deeper is deep.

## How observations meet the model

Each usable observation is paired with the model row of the same day.

- While the lake is mixed, every sample meets the whole water column.
- While it is stratified, a sample at or above that day's thermocline depth
  meets the epilimnion, a deeper one the hypolimnion. A sample without depth
  counts as surface (epilimnion); a mid-depth sample without a known depth
  cannot be placed and is left out.
- Concentrations are the layer's own; nothing is recomputed from mass and
  volume.

The printout ends with how many observations were left out and why (`not
usable`, `no model row`, `depth unknown while stratified`).

## The comparison table

One row per season x target x layer (`surface` = the column while mixed and
the epilimnion while stratified; `hypolimnion`):

| Column | Meaning |
|---|---|
| `n`, `first`, `last` | Number of pairs and their first and last day. |
| `obs_mean`, `model_mean`, `unit` | Means in the target's unit. |
| `bias` | model - observed (mean). |
| `rmse`, `mae` | Root mean square and mean absolute error, plain values. |
| `pbias` | Percent bias, 100 x sum(model - obs) / sum(obs). |
| `nse` | Nash-Sutcliffe efficiency: 1 perfect, 0 no better than the observed mean. |
| `kge` | Kling-Gupta efficiency (Gupta et al. 2009). |
| `r` | Pearson correlation. |
| `nse_kge_scale` | `log` for TP and Chl-a (NSE, KGE and r on log values), `plain` for TN and O2. |

An indicator that is undefined (one pair, no spread) is `nan`.

## Observations embedded in a study

A study file may carry observation series (they show in the Windows output
screens). Read them in Python:

```python
from aquatox import objectives as ob

obs = ob.read_embedded_observations("Onondaga Lake NY Sed Diagenesis.txt")
print(len(obs), {o.target for o in obs})        # O2 (epi and hypo) and Chl-a
```

Target, layer and depth are taken from the series name (`TP`, `TN`, `O2`,
`chl...`, `hypo`, `D = 20m`); Secchi and TSS series are read too but are not
targets. The table reader is `ob.read_hertta(path)` (the name is historical;
it reads the table format above). Both return `Observation` records (`site`,
`segment`, `target`, `layer`, `depth`, `date`, `value`, `usable`, `note`, ...);
`ob.write_table(observations, "obs_tidy.csv")` saves them.

## Objectives and indicators in Python

`aquatox.evaluator.evaluate` runs a study once (optionally with changed
parameters) and returns daily outputs; `aquatox.objectives` scores them.

```python
from datetime import datetime
from aquatox.evaluator import evaluate
from aquatox import objectives as ob

r = evaluate("Lake George NY.txt", {"group:phytoplankton.greens:p_max": 1.2},
             window=(datetime(1970, 12, 30), datetime(1971, 6, 30)), mode="corrected")
obs = ob.read_hertta("observations.csv")
cfg = ob.ObjectiveConfig(layers="surface", season="full")
print(ob.objectives(obs, r.output, cfg).vector())     # {'TN': ..., 'TP': ..., ...}
print(ob.target_indicators(obs, r.output, cfg)["O2"])  # nse, kge, r, pbias, mae, rmse, bias
```

- `objectives` gives one score per target, no weights across targets: the
  RMSE of log values for TP and Chl-a, of plain values for TN and O2. A target
  without matched observations, or where the model contributes no signal
  (model RMS below 1 % of the observations'), is `NOT_COMPARED`, never a
  misleading number.
- `ObjectiveConfig` options: `season` (`full`, `growing` = May-October,
  `per_season`), `point_weighting` (`per_point`, `per_variable_mean`),
  `layers` (`surface`, `surface_and_hypolimnion`), `exclude` (target ->
  reason), `log_floor` (default: half the smallest positive observation).
- `target_indicators` adds `growing_*` (May-October) and `winter_*`
  (December-March) RMSE, bias and NSE when a season has at least 3 pairs.
- `ob.scalarise(result)` is the concentrated Gaussian likelihood
  `sum_k n_k ln(sigma_k^2)` used by single-objective calibration.
- `ob.compare_table(obs, r.output, ["all", "jja"])` returns the rows of the
  command-line comparison.

`evaluate` never raises for a failed model run: check `r.status` (`"ok"` or
`"failed"`) and `r.reason`.
