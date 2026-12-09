# Linked (multi-segment) studies

A linked study is one Windows AQUATOX file holding several segments (basins,
river reaches) joined by links. Its first line is
`--- LINKED AQUATOX SIMULATION: TEXT BASED I/O FILE ---`. The first segment
block is a template with everything global (run settings, organisms and their
parameters, trophic interactions); each segment block carries its own initial
conditions, loadings, site and remineralization data; the links carry water
flow, diffusion and cross-section series. Cascade links pass water one way,
upstream to downstream; feedback links join segments that exchange both ways
and are integrated together.

The single-segment tools (`aquatox-py run`, `write_scenario`) refuse a linked
file rather than model only its first segment. Use the tools below.

## Running from the command line

```bash
python -m aquatox.linked_run my_linked_study.txt --out results/run1 \
    --mode corrected --layer1-solver exponential --budget
```

| Option | Effect |
|---|---|
| `study` | The linked study file (positional). |
| `--out PREFIX` | Output prefix (required). |
| `--mode aquatox\|corrected` | Model mode (default `aquatox`); see [running.md](running.md). |
| `--layer1-solver explicit\|exponential` | Dynamic diagenesis layer 1 method (default `explicit`). |
| `--spinup-years N` | Run the period's own forcing N years first and start from the end state of every segment (default 0). |
| `--budget` | Keep the N and P budget of the run (not of the spin-up). |
| `--days N` | Stop every segment after N days. |
| `--segments a,b` | Run only these segments and what they need upstream. |
| `--allow-unvalidated` | Also run features implemented but not validated against Windows (diffusion over feedback links, animal migration). |

Outputs:

| File | Content |
|---|---|
| `PREFIX_<segment>.csv` | One per segment, `;`-separated, ISO dates, `.` decimals: volume, flows, epilimnion temperature, `chlorophyll_a_ug_l`, `phosphorus_total_mg_l`, `nitrogen_total_mg_l`, `oxygen_mg_l`, and the phosphate, ammonia, nitrate and detritus states. |
| `PREFIX_budget.json` | With `--budget`: the run's budget; `segments` holds each segment's own (with `washin` from upstream), `lake_from_segments` the lake's (load, outflow through the outlets = all washout minus all washin, retention, created mass). |
| `PREFIX_run.json` | Wall time, period, mode, spin-up and the error, if any. |

If a segment fails, the error is recorded and the partial output is still
written; the exit code is 1.

A study using a feature that no Windows run has validated in this port
(stratified segments, bedload, toxicants carried between segments, and,
without `--allow-unvalidated`, diffusion over feedback links or migration) is
refused with a message naming it.

## Running from Python

```python
from aquatox.linked import load_linked_study, LinkedRun

study = load_linked_study("my_linked_study.txt")
print(study.report())                  # segments, links, feedback set, cascade order, ...
print(study.unvalidated_features())    # what would be refused
study.model_mode = "corrected"
study.layer1_solver = "exponential"

run = LinkedRun(study)
run.run(spinup_years=2)                # or run.run(segments=["3"], end=datetime(...))
sim = run.sims["3"]                    # each segment's Simulation
```

Ice settings apply to every segment through `study.ice` (an
`aquatox.ice.build(...)` result, Corrected mode only) and per segment through
`study.ice_segments[seg_id]`.

`aquatox.evaluator.evaluate` runs a linked study as one evaluation:
`evaluate(path, vector, mode="corrected", segments=[...], budget=True)`;
`Result.segments` holds each segment's daily output and `Result.budget` the
lake's and each segment's budget. Observations for one segment come from
`objectives.read_hertta(path, segment="3")` and are scored with
`objectives.objectives(obs, result.segments["3"], segment="3")` (see
[observations_and_indicators.md](observations_and_indicators.md)).

## Comparing with the results stored by Windows

A linked study saved after a Windows run carries each segment's results. The
port can run the study and compare every segment with them:

```python
from aquatox.linked import compare_linked

report = compare_linked("my_linked_study.txt", mode="aquatox")
print(report.summary_line())           # "...: 5/6 segments within tolerance; FAILED: ..."
open("linked_report.md", "w").write(report.to_markdown())
```

The report gives, per segment and calibration target, the median and 90th
percentile of |model / Windows - 1|.

## Editing a linked study in place

`aquatox.linked_edit` changes a linked file's text and keeps everything else
byte for byte, in the layout Windows writes, so Windows and the port read the
result unchanged.

```python
from datetime import datetime, timedelta
from aquatox import linked_edit as le

text, eol = le.read_text("my_linked_study.txt")     # text with \n, and the file's own line end
text = le.drop_segments(text, ["5", "6"])           # segments and every link touching them
days = [datetime(2020, 1, 1) + timedelta(days=k) for k in range(366)]
text = le.set_link_flow(text, "1", "2", {d: 4.0e5 for d in days})      # m3/d
text = le.set_loading(text, "2", "inflow", pname="Total Soluble P",
                      series={d: 0.02 for d in days})                    # mg/L
text = le.set_loading(text, "2", "inflow", record=le.DETRITAL_INPUT, constant=4.5)
le.write_text("my_linked_study_edited.txt", text, eol)
```

| Function | Does |
|---|---|
| `drop_segments(text, ids)` | Removes segments and the links touching them; both collection counts follow. |
| `set_link_flow(text, from_id, to_id, series)` | Replaces the water-flow series (m3/d) of the one link from `from_id` to `to_id`. |
| `set_loading(text, seg_id, slot, pname=..., series=... or constant=...)` | Sets one loading slot (`inflow`, `point_source`, `direct_precip`, `nonpoint_source`) of a state variable in one segment, or with `record=le.DETRITAL_INPUT` the segment's detrital input. A series switches the slot to the series; a constant alone switches it to the constant. The multiplier is set to 1. |
| `link_spans(text)` | Where each link block is, with its FromID and ToID. |

For the water-volume state (`pname="Water Volume"`) the `point_source` slot is
the segment's inflow and the `direct_precip` slot its discharge (m3/d).
Parameter values (organisms in the template, site values per segment) are
written with `scenario_writer.write_linked_study`; see
[study_file_writing.md](study_file_writing.md).

## Water balance of a linked study

`aquatox.linked_water` (uses NumPy) checks whether each segment's water
budget holds.

```python
from aquatox.linked import load_linked_study
from aquatox import linked_water as lw

inv = lw.inventory(load_linked_study("my_linked_study.txt"))
for seg, r in inv.items():
    print(seg, r["volume_method"], round(r["net"], 3), r["links_in"], r["links_out"])
```

Per segment `inventory` reports the volume, area, volume method and the
run-mean flows in m3/s: `inflow`, `discharge`, `evaporation`, `links_in` and
`links_out` (by the other segment's id), and `net`, the mean rate of volume
change they imply. A segment whose `net` is far from its natural level change
drifts; a cascade segment whose outgoing link exceeds its inflow drains.

`reconcile_day(segments, links, q0, target)` finds non-negative link flows as
close as possible (least squares) to prior flows `q0` (for example the border
fluxes of a hydrodynamic model) such that each segment's net link inflow equals
its `target` (its volume change minus its external inflow, outflow,
evaporation and rain). The targets must sum to zero over the lake; otherwise,
or when no non-negative solution exists, it raises `ValueError`.
`reconcile(segments, links, q0, targets)` does the same for every day
(`q0` as links x days). The result can be written back with `set_link_flow`.

```python
q = lw.reconcile_day(["1", "2", "3"], [("1", "2"), ("2", "3")],
                     q0=[5.0, 4.0], target={"1": -4.5, "2": 0.5, "3": 4.0})
```
