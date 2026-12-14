# aquatox-py

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25189434.svg)](https://doi.org/10.5281/zenodo.25189434)
[![License: CPL-1.0](https://img.shields.io/badge/License-CPL--1.0-blue.svg)](https://github.com/MikkoUEF/aquatox-py/blob/main/LICENSE)

A Python re-implementation of the US EPA **AQUATOX Release 3.2** aquatic ecosystem model, for running
lake studies unattended and repeatedly: load scenarios, sensitivity screening and calibration.

AQUATOX simulates the water balance, nutrients, oxygen, plankton, macrophytes, invertebrates, fish,
detritus, sediment diagenesis and toxicants of a water body as one system of differential equations.
The original is a Windows (Delphi) program. aquatox-py runs the same study files: build a study in
Windows AQUATOX, save it as text (`.txt`), and run it here. You can write calibrated parameter values
back into the file and open it again in Windows.

## What aquatox-py is, and is not

- It **is** a re-implementation of the part of AQUATOX 3.2 that runs a model, in large part a translation
  of the AQUATOX 3.2 Delphi source. The process equations follow the AQUATOX Technical Documentation
  (Park and Clough 2018). Where the 3.2 source differs from the printed equations, aquatox-py follows the
  source, as Windows does.
- It is **not** EPA software. It is not developed, reviewed or endorsed by the US EPA or by the authors of
  AQUATOX, and its results are not results of AQUATOX. See [NOTICE](NOTICE).
- It has **no model-building interface**. Studies are built and edited in Windows AQUATOX. aquatox-py
  reads and runs them, and writes parameter values and loadings back into them.
- The **estuarine submodel** (chapter 10 of the Technical Documentation) is not implemented.

## Install

Python 3.10 or newer. The model itself needs only the standard library.

From a source checkout:

```
git clone https://github.com/MikkoUEF/aquatox-py
cd aquatox-py
pip install .                                   # the model and the command line
pip install ".[calibration]"                    # + screening, NSGA-II, DE, LHS, evaluation database
pip install ".[excel]"                          # + Excel output of the food-web matrices
```

From PyPI: `pip install aquatox-py`, with the same extras (for
example `pip install "aquatox-py[calibration]"`).

## Five-minute quick start: Lake George, New York

The EPA example studies are in the repository root. Run the first three months of Lake George:

```
aquatox-py run -i "Lake George NY.txt" --end 31.03.1971
```

This writes `Lake George NY_series.csv` next to the study, with one column per output series and one
row per reporting step. The CSV uses `;` as separator and `,` as decimal mark. Its first lines record the
model mode and every option that changes results.

The whole study period (three years, 1 097 reporting steps) takes a few minutes:

```
aquatox-py run -i "Lake George NY.txt"
```

The run period, reporting step and solver settings come from the study file. `--start`, `--end` and
`--dt` override them. `aquatox-py run --help` lists every option. Some of them:

```
aquatox-py run -i "Lake George NY.txt" --mode corrected --budget     # mass-conserving mode, P/N budget columns
aquatox-py run -i "Lake George NY.txt" --spinup-years 2              # start from the end state of 2 years
aquatox-py run -i "Lake George NY.txt" --scale-load P=0.8            # external P load -20 %
aquatox-py run -i my_study.txt --compare-observations observations.csv
```

From Python:

```python
from aquatox.core import Simulation

sim = Simulation.load_scenario("Lake George NY.txt")
sim.run()
results = dict(sim.output_results())          # {date: {series name: value}}
```

## Two model modes

- **Aquatox mode** (the default) reproduces Windows AQUATOX 3.2, including how its features interact.
  Results are comparable with Windows output.
- **Corrected mode** (`--mode corrected`) changes the behaviours that do not conserve nitrogen and
  phosphorus, and makes some fixed Windows settings choosable: ice cover, under-ice light and algal
  depth, and the epilimnion-hypolimnion dispersion. Its results are not comparable with Windows output.

[docs/modes.md](docs/modes.md) lists every behaviour the two modes treat differently, with its place in
the AQUATOX 3.2 source. These are fidelity choices and feature interactions, documented so that users can
choose. Aquatox mode stays the reference for comparisons with Windows.

## Spin-up

A study's initial conditions are often far from the state the lake settles into. `--spinup-years N`
first runs the start of the study's own forcing for N years and starts the reported run from the end
state. The spin-up is recorded in the CSV header. See [docs/running.md](docs/running.md).

## Epilimnion-hypolimnion dispersion (`--vertical-dispersion`)

For a dynamically stratified single segment, Windows AQUATOX computes the dispersion between epilimnion
and hypolimnion from the retention time: an empirical formula for short retention times, the thermocline
equation otherwise. In a lake whose short retention time comes from through-flow, the formula can keep a
stratified segment practically mixed. In Corrected mode, `--vertical-dispersion temperature` uses the
thermocline equation whatever the retention time, and `--vertical-dispersion 1.0` sets a constant (m2/d
while stratified). Aquatox mode keeps Windows' rule. See [docs/modes.md](docs/modes.md), entry 11.

## The Windows round trip

```python
from aquatox.scenario_writer import write_scenario

write_scenario("Lake George NY.txt", "Lake George NY calibrated.txt",
               {"plant:Phyto, Green:p_max": 1.6})
```

Only the requested values change. Every other byte of the file is kept, so Windows AQUATOX opens the new
file as before. Loading series that aquatox-py writes use Windows' `dd/mm/yyyy` dates; the reader also
accepts `d.m.yyyy`, as Windows writes them with a Finnish date format. See
[docs/study_file_writing.md](docs/study_file_writing.md).

`--control-run` runs the study as a Windows control run would, with the study's control-run options
applied, for comparison with a control run stored by Windows.

## Calibration (optional extra)

`pip install ".[calibration]"` adds Morris screening, Latin hypercube sampling, NSGA-II, differential
evolution and local least squares, an evaluation database of every run, campaign specifications (TOML,
checked against a JSON schema) and a resumable batch runner, `aquatox-py-calibrate`. The hard limits a
campaign's parameter bounds are checked against (for example, no negative rates) come from the AQUATOX
Technical Documentation. Each limit cites its equation or page in `aquatox/data/hard_bounds.csv`. See
[docs/calibration.md](docs/calibration.md).

## How results were checked against Windows AQUATOX

Every change is tested, and the model is compared with output exported from Windows AQUATOX 3.2:

- **Process by process**, on the EPA example studies. For example, the sediment-diagenesis states of
  Onondaga Lake follow Windows within 0.1 % on the first day and within 2-5 % in the following days. The
  sediment bed of Lake Ontario PCBs follows it within 0.02 % (depth, density, porosity) and 1 %
  (sedimented detritus).
- **Whole studies**, with the daily index of agreement (IA; 1 means identical) against Windows output. On
  a 12-year lake study (4 384 days), the port reached IA 0.99964 for total nitrogen, 0.99926 for total
  phosphorus, 1.00000 for oxygen and 0.99967 for chlorophyll a.

[docs/verification.md](docs/verification.md) describes what is compared, with which tolerances, and how
to rerun the comparisons with your own Windows reference outputs.

## Limits

- The estuarine submodel (Technical Documentation chapter 10) is not implemented.
- Linked (multi-segment) studies run without dynamic stratification of their segments, apart from linked
  epilimnion-hypolimnion pairs. `--vertical-dispersion` and `--control-run` apply to single segments only.
- Toxicant volatilisation is not switched off under ice in Aquatox mode, unlike Windows
  ([docs/modes.md](docs/modes.md), entry 10).
- Floating-point results differ between platforms in the last digits. Compare with tolerances, not byte
  for byte.
- Tests that compare with Windows output need reference files that are not distributed. They skip and
  name the file. `python scripts/list_reference_files.py` lists them.

## Documentation

| page | content |
|---|---|
| [docs/running.md](docs/running.md) | the command line, run periods, output, spin-up, ice options, load scenarios |
| [docs/modes.md](docs/modes.md) | Aquatox and Corrected mode |
| [docs/verification.md](docs/verification.md) | comparisons with Windows AQUATOX, and how to rerun them |
| [docs/observations_and_indicators.md](docs/observations_and_indicators.md) | comparing with measurements; fit indicators |
| [docs/budgets.md](docs/budgets.md) | phosphorus and nitrogen budgets and the mass audit |
| [docs/study_file_writing.md](docs/study_file_writing.md) | changing parameters and loadings in a study file |
| [docs/linked_studies.md](docs/linked_studies.md) | linked (multi-segment) studies |
| [docs/calibration.md](docs/calibration.md) | screening and calibration campaigns (`[calibration]` extra) |

## Tests and contributing

```
pip install -e ".[dev]"
pytest -n auto
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Contributions are accepted under the Common Public License 1.0.
Please read the [Code of Conduct](CODE_OF_CONDUCT.md), and report security issues as
[SECURITY.md](SECURITY.md) describes.
Comments that cite `CLAUDE.md 5.x` or a `packet` refer to the private development notes, which are not
shipped; [CONTRIBUTING.md](CONTRIBUTING.md) explains them.

## How to cite

[CITATION.cff](CITATION.cff) gives the citation; GitHub shows it as "Cite this repository":

- Kolehmainen, M. and Savolainen, A. (2026). *aquatox-py: a Python re-implementation of US EPA AQUATOX
  Release 3.2.* Zenodo. https://doi.org/10.5281/zenodo.25189434

This DOI covers all versions; each release also has its own DOI on the Zenodo record (1.6.1.post1:
10.5281/zenodo.25189435). Cite the version you used.

Please also cite AQUATOX:

- Park, R.A. and Clough, J.S. (2018). *AQUATOX (Release 3.2) Modeling Environmental Fate and Ecological
  Effects in Aquatic Ecosystems. Volume 2: Technical Documentation.* US EPA, Office of Water.
- Clough, J.S. (2018). *AQUATOX (Release 3.2) Modeling Environmental Fate and Ecological Effects in
  Aquatic Ecosystems. Volume 1: User's Manual.* US EPA, Office of Water.

[AUTHORS.md](AUTHORS.md) says who did what.

## Acknowledgements

We thank the researchers at the University of Eastern Finland who tested aquatox-py on their lake models,
among them Lake Kallavesi and Lake Sulkavanjärvi, and provided observation data. Special thanks to
Saara-Maria Muurinen for advice and data on ice cover and light under ice.

## Licence, in plain words

aquatox-py is distributed under the **Common Public License 1.0** ([LICENSE](LICENSE)), the licence of
the AQUATOX 3.2 source it follows. In plain words (this summary is neither the licence nor legal advice):

- You may use, copy, change and redistribute aquatox-py, also commercially.
- If you distribute it in source form, changed or not, it stays under CPL-1.0 and you keep the licence and
  the copyright notices ([NOTICE](NOTICE)).
- If you distribute it in object form, you may use your own licence terms if they comply with CPL-1.0,
  and you must say where the source code can be obtained.
- It comes without warranty.

The AQUATOX copyright notice and the AQUATOX 3.2 licence file are kept unchanged in [NOTICE](NOTICE) and
`licenses/AQUATOX_License.txt`.
