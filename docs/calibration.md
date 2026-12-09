# Calibration and sensitivity analysis

The optional calibration extra runs many model evaluations of one study and
searches its parameters against observations: Morris screening, Latin
hypercube sampling (LHS), NSGA-II (one objective per target) and differential
evolution (DE). Every run is stored in an evaluation database.

```bash
pip install "aquatox-py[calibration]"     # adds NumPy, pandas, SALib, pymoo and cobyqa
```

A campaign is described by one spec file (TOML or JSON) and run with
`python -m aquatox.calibration.batch`.

## Before you start

1. Run the study once and look at its budget (`--budget`, see
   [budgets.md](budgets.md)). A campaign is refused when its baseline run
   creates more P than 1 % of the external P load.
2. Run the soundness checks: `python -m aquatox.curation -i my_study.txt --dynamic`.
3. Have observations: a table as in
   [observations_and_indicators.md](observations_and_indicators.md), or the
   series embedded in the study (`observations = "embedded"`).

## A spec

Morris screening of three parameters of the bundled Lake Jesup study against
its embedded chlorophyll a observations:

```toml
lake = "jesup"                    # evaluation-database family (a-z, 0-9, _ -)
label = "morris-demo"             # optional short name
study = "Lake Jesup FL.txt"       # relative to the spec's folder
observations = "embedded"         # or "observations.csv"
mode = "aquatox"                  # or "corrected"
workers = 4

[fit]                             # steers the search
start = "1996-03-13"
end = "1999-12-31"

[validation]                      # required; must not overlap the fit
start = "2000-01-01"
end = "2002-09-30"

[targets]
names = ["Chl-a"]                 # any of TP, TN, Chl-a, O2

[[parameter]]
name = "pmax_phyto"
keys = ["group:phytoplankton.*:p_max"]
lower = 0.7
upper = 1.2
note = "example bounds; say why you chose yours"

[[parameter]]
name = "kp_phyto"
keys = ["group:phytoplankton.*:kp"]
lower = 0.5
upper = 2.0

[[parameter]]
name = "decay_refr"
keys = ["remin:site:decay_max_refr"]
lower = 0.5
upper = 2.0
scale = "multiplier"

[algorithm]
name = "morris"
evaluations = 17                  # 1 + r x (parameters + 1)
r = 4
seed = 1
```

Each run starts at the study's first day and ends at the later window's end;
it is scored separately on the fit and the validation observations.

## Spec fields

| Field | Meaning |
|---|---|
| `lake`, `label` | Database family and campaign label. |
| `study`, `observations` | Study file; observation table or `"embedded"`. |
| `mode` | `aquatox` (default) or `corrected`. |
| `step` | `file` (default: the study's own step setting) or `fixed` (its FixStepSize forced). |
| `time_limit_hours` | Wall-clock limit of one run (default 24); a run over it fails. |
| `workers` | Parallel model runs. |
| `fit`, `validation` | `start`, `end` as `YYYY-MM-DD`, inside the study period, not overlapping. |
| `targets` | `names`; `layers` = `surface` (default) or `surface_and_hypolimnion`; `season` = `full` (default) or `growing` (May-October). |
| `[model]` | `layer1_solver` (`explicit`/`exponential`), `spinup_years`, and the Corrected-mode ice options `ice_dates`, `ice_series`, `ice_light_transmission`, `under_ice_algal_depth_m`, `ice_fraction_threshold` (as in [running.md](running.md)). |
| `[[parameter]]` | `name`, `keys` (patterns with `*` and `?`; all matched keys get the same value), `lower`, `upper`, `scale` (`multiplier` or `absolute`), `sampling` (`log`, default when lower > 0, or `linear`), `prior` (`{type = "uniform"/"normal"/"lognormal", mean, sd}`), `note`. |
| `[algorithm]` | `name` (`morris`, `lhs`, `nsga2`, `de`), `evaluations` (budget incl. the baseline), `seed` (1); Morris `r`, `levels` (4); LHS `n`; NSGA-II/DE `pop_size`, `generations`; DE `F` (0.5), `CR` (0.7); `sample_from_prior` (draw LHS and initial populations from the priors). |
| `[constraints]` | `created_p_max` (default 0.01 of the P load) and `viability_chla_min` (default 1.0 µg/L fit-window surface mean); `false` switches one off. |
| `[[constraint]]` | Ecological constraints, below. |
| `[segments]` | Linked studies: `sites` (CSV with columns `segment,site`, or a table `{ "1" = ["Site A"] }`), `pooling` (`normalised` or `plain`), `objectives` (`pooled` or `per_segment`). |

**Parameter keys.** `group:<type>.<taxon or guild>:<field>` multiplies a
field of every organism in the group (keeping species differences);
`plant:<name>:<field>`, `animal:<name>:<field>`, `remin:site:<field>`,
`diagenesis:<symbol>` and `site:<field>` address one value; `init:fish`,
`init:sediment_p`, `init:sediment_detritus` and `init:<state name>` multiply
initial values; `structural:fishing:<animal>` sets a fishing fraction. In a
linked study site, remineralization, diagenesis and initial keys take a
segment (`site:<segment>/<field>`, `remin:<segment>:<field>`); without one they
multiply every segment's own value. List what a study offers with:

```python
from aquatox.evaluator import default_vector
print(list(default_vector("Lake Jesup FL.txt").values()))
```

**Ecological constraints** (`[[constraint]]`, repeatable): `name`, `kind`,
`value`, `mode` (`hard` = infeasible, default; `soft` = reported; with
`objective = true` a soft one is an extra NSGA-II objective), and as the kind
needs `group`, `taxon`, `season` (`all`, `growing`, `winter`), `window`
(`both`, `fit`, `validation`), `threshold`, `years` (`all`, `observed`),
`months`. Kinds: `share_max`, `share_min` (a taxon's share of a group's
biomass), `biomass_min`, `biomass_max` (yearly means), `o2_hypo_days_below`,
`o2_hypo_min_max` (deep oxygen per year), `chla_peak_month`.

## Checking and running

```bash
python -m aquatox.calibration.batch check jesup_morris.toml
# ok: morris, 17 evaluations, 4 workers
python -m aquatox.calibration.batch run jesup_morris.toml --out jesup-morris-demo
```

`check` validates the spec against the study without running the model: it
refuses unknown keys (suggesting close names), patterns matching nothing,
bounds that would push a value past its hard limits (a negative rate, a
fraction above 1, a TOpt reaching TMax; `aquatox/data/hard_bounds.csv` cites
the AQUATOX 3.2 Technical Documentation for each limit), overlapping windows,
windows outside the study period and budgets too small for the algorithm.

`run` options: `--out DIR` (required; the folder is the campaign, its name the
campaign id), `--workers N` (overrides the spec), `--db FILE` (default
`DIR/evaldb.sqlite`), and for jobs with a time limit `--time-left` (seconds,
`auto` or `none`; `auto` asks the batch scheduler and means unlimited
elsewhere), `--margin` (300 s), `--factor` (1.3) and `--hard-margin` (60 s).
A generation is started only when it fits in the time left.

The run is resumable: rerun the same command on the same `--out` folder and
only missing evaluations are run (same seed, same design). A different spec on
an existing folder is refused. Exit codes: 0 done (`DONE.json`), 75 stopped
early and resumable, 2 spec error, 3 refused (e.g. the baseline creates P),
1 failed (`error.txt`).

## What a campaign writes

| File | Content |
|---|---|
| `input/` | Copies of the spec, study and observations used. |
| `summary.md` | Run times, the baseline; the Morris ranking (mu*, sigma); reported solutions with fit and validation scores side by side, created P, mass-balance drift, dominant alga; NSE, KGE, pbias; constraint values; deep oxygen per year. |
| `solutions/*.txt` | Each reported solution as a study file for Windows, with a `.json` of the vector and what was written (see [study_file_writing.md](study_file_writing.md)). |
| `evaluations.jsonl` | One line per run: parameters, status, metrics, budget rows, constraints, solver statistics. |
| `manifest.json`, `progress.json`, `result.json` | Provenance; progress; the final result. |
| `state.pkl`, `jobs.jsonl` | NSGA-II/DE checkpoint; one line per job. |

Scores per target: RMSE of log values for TP and Chl-a, plain for TN and O2
(`fit:TP:rmse`, `val:TP:rmse`, ...), plus `nse`, `kge`, `r`, `pbias`, `mae`,
`bias`, `n` and seasonal `growing:` and `winter:` values. `fit:scalar` is the
likelihood `sum n_k ln(sigma_k^2)` that DE and LHS rank by. Reported solutions:
NSGA-II the best per target on the Pareto front and a balanced one; DE the
best; LHS the five best; Morris none (it ranks parameters).

## The evaluation database

```bash
python -m aquatox.evaldb summary jesup-morris-demo/evaldb.sqlite
```

prints each campaign with its counts by status (`ok`, `crash`, `timeout`,
`invalid_input`, `infeasible`). In Python:

```python
from aquatox.evaldb import EvalDB
with EvalDB("jesup-morris-demo/evaldb.sqlite") as db:
    cid = db.campaigns()[-1]["id"]
    best_id, value = db.best(cid, "fit:scalar")
    print(db.evaluation(best_id)["params"])
    df = db.frame(cid, budget=True)     # needs pandas: p:<key>, m:<metric>, b:<budget> columns
```

## Evaluating vectors yourself

`aquatox.evaluator.evaluate(study, vector, window=..., mode=..., budget=...,
spinup_years=..., cache=DIR)` runs one vector; `evaluate_many(study, vectors,
max_workers=N, **same options)` runs many in separate processes and returns
failed results instead of raising. With `cache=` identical runs are read back
from disk.
