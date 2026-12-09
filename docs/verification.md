# Verification against Windows AQUATOX

aquatox-py is checked against output exported from Windows AQUATOX 3.2 for the same study files. This
page says what is compared, on which public studies, with which tolerances, and how you can rerun the
comparisons when you have Windows reference outputs of your own.

## What is compared

Two kinds of comparison are made.

1. **Process tests** in the test suite run one of the EPA example studies, or a part of it, and compare
   named outputs with a Windows export of the same study, day by day. Each test states its tolerance.
2. **Whole-study comparisons** with `aquatox.regression` run a study and compare every output column
   that both sides have, per date, against a tolerance set. The report lists the columns that match,
   fail or could not be paired, and the index of agreement for the calibration targets.

Comparisons are made in **Aquatox mode**, which reproduces Windows. Corrected-mode results are not
comparable with Windows output by design (see [modes.md](modes.md)).

## Public studies and tolerances in the test suite

The reference outputs are Windows AQUATOX 3.2 exports of the EPA example studies distributed with the
package (the study file with its stored results). They are not distributed; see below.

| study | what is compared | tolerance |
|---|---|---|
| Onondaga Lake NY Sed Diagenesis | layer-1 ammonia, nitrate and phosphate on the first day (the steady-state layer 1) | 0.1 % relative |
| Onondaga Lake NY Sed Diagenesis | layer-1 and layer-2 nutrients, organic carbon and nitrogen, SOD, days 7-11 | 2 % relative |
| Onondaga Lake NY Sed Diagenesis | diagenesis fluxes and deposition, days 7-11 | 5 % relative |
| Onondaga Lake NY Sed Diagenesis | *Tubifex tubifex* biomass, days 7-11 and at the end of 1989 | 3 % and 1 % relative |
| Onondaga Lake NY Sed Diagenesis | layer-2 states as interval means from the second day | 2 % relative |
| Lake Ontario PCBs | calculated pH on the first day | 1e-4 absolute |
| Lake Ontario PCBs | sediment bed depth, density and porosity, every day | 0.02 % relative |
| Lake Ontario PCBs | layer-1 pore water; sedimented labile and refractory detritus | 1e-6 and 1 % relative |
| Lake Ontario PCBs | daily gain of dissolved organic matter in pore water | 5 % relative |
| Lake Jesup FL, Onondaga | driver loading multipliers as Windows stores them in the exported study | as stored |
| Skensved Denmark TCE | water volume by Manning's stream method, days 5-10 | 2 % relative |

The tests that need a reference output skip, naming the file, when it is absent.

## Whole-study tolerances (`aquatox.regression`)

`aquatox.regression.compare_scenario` uses `ToleranceSet.for_windows_comparison`:

- **integrated state variables:** the study's own `RelativeError` (the Runge-Kutta error tolerance in
  the study file, typically 1e-3), relative;
- **forcing variables** (read from the study, not integrated): 1e-12 relative, with documented
  per-variable exceptions where Windows and the port differ for understood reasons;
- **anything else:** 1e-9 relative.

A variable passes when every compared date is within `atol + rtol x |reference|`. Results are compared
with tolerances, never byte for byte: the same code gives results that differ in the last digits on
different platforms (for example `math.cos` in the Windows C runtime and in glibc).

## Results so far

- On the EPA example studies, the process tests above pass in Aquatox mode with the stated tolerances.
- On a 12-year lake study (4 384 days) compared with Windows' stored run, the daily index of agreement was
  0.99964 for total nitrogen (bias +0.00002 mg/L), 0.99926 for total phosphorus, 1.00000 for oxygen and
  0.99967 for chlorophyll a. That study is not distributed.

## Rerunning the comparisons

You need Windows AQUATOX 3.2 and the study files.

1. In Windows AQUATOX, open the study, run it, and save it (the `.txt` text format keeps the stored
   results in the file). This file is the reference output.
2. List the reference files the tests look for:

   ```
   python scripts/list_reference_files.py --missing
   ```

3. Put each file at the path listed (relative to the repository root), or put them in one folder (same
   relative path, or the bare file name) and point `AQUATOX_PY_REFERENCES` to it:

   ```
   export AQUATOX_PY_REFERENCES=/path/to/windows_references        # Windows: set AQUATOX_PY_REFERENCES=...
   pytest -n auto
   ```

   `conftest.py` links the files in when a test asks for them. The tests that were skipped now run.

4. For a whole-study comparison of your own study:

   ```python
   from aquatox import regression

   report = regression.compare_scenario("my_study.txt", "my_study_windows_run.txt")
   print(report.summary_line())
   print(report.to_markdown())
   ```

   If the reference file stores both a normal run and a control run, the control run is used by default;
   `regression.read_reference_aquatox_txt(path, span="perturbed")` reads the normal run instead. To
   compare a control run, run the port with `--control-run` (see [modes.md](modes.md)).
