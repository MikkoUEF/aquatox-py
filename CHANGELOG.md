# Changelog

## 1.6.1.post2 (2026-12-14)

Documentation only: DOI added to the citation file, README and package metadata. Code and model results are
identical to 1.6.1.post1.

## 1.6.1.post1 (2026-12-14)

First public release, built from release 1.6.1 of the development code with one fix outside the
model: `aquatox-py-calibrate` (and `aquatox.calibration.batch`) failed on import on Windows, which has no
SIGUSR1 signal. Model results are the same as in release 1.6.1. Changes since the package's 1.5.0:

- **Corrected mode:** the epilimnion-hypolimnion dispersion of a stratified single segment can be chosen
  (`--vertical-dispersion aquatox|temperature|<m2/d>`; docs/modes.md entry 11).
- **Corrected mode:** a stiff, nearly extinct organism no longer forces the adaptive step down to minutes;
  it is moved by the exact solution of its own equation over the step, conserving N and P
  (docs/modes.md entry 12). Aquatox mode is unchanged.
- **Corrected mode:** ammonium and nitrate are one nitrogen supply for the algae in the availability guard.
  Before this, algae could stop growing when ammonium ran out although nitrate was left. Rerun
  Corrected-mode results made with 1.5.0 that you intend to use. Aquatox mode was not affected.
- **Control runs:** `--control-run` emulates a Windows control run; comparisons with Windows output state
  whether the stored run used was the control run or the normal (perturbed) run, and choose it explicitly.
- **Study files written for Windows:** every time series is written with `dd/mm/yyyy` dates, which Windows
  reads back, including series a writer did not change; `d.m.yyyy` (as Windows writes on a computer with a
  Finnish date format) is still read. `--scale-load` therefore works on all EPA example studies (it failed
  on them in 1.5.0).
- **Example studies:** the five EPA example studies carried `d.m.yyyy` dates in their time series, which
  Windows AQUATOX on a `dd/mm/yyyy` computer refuses (`' 30.12.1970' is not a valid date and time`). Their
  dates are now `dd/mm/yyyy`; nothing else in them changed.
- **Load scenarios:** a `PO4_load` driver that scales dissolved phosphate only, next to `P_load`.
- **Calibration:** local least squares (Levenberg-Marquardt) with an identifiability report; a lost run is
  retried in its own worker pool, so a worker that keeps dying can no longer make healthy runs fail;
  observations stored in a linked study file are used when a linked study is scored.
- **Calibration:** the hard limits on parameter values now cite the AQUATOX 3.2 Technical Documentation
  (`aquatox/data/hard_bounds.csv`, column `source`). Limits that cannot be cited were dropped; the
  remaining ones are non-negativity and fractions at most 1.
- **Post-processing:** predicted-versus-observed figures with fit indicators (`aquatox.postprocess`).
- **Documentation:** docs/verification.md; AUTHORS.md, CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md;
  `.zenodo.json`.

## 1.5.0

First release of aquatox-py as a package, built from release 1.5 of the development repository.

- The model: study-file reader (Windows AQUATOX 3.2 `.txt`), the adaptive Cash-Karp solver, the
  process equations of chapters 2-9 of the Technical Documentation, sediment diagenesis, toxicants,
  linked (multi-segment) studies.
- Aquatox mode (Windows fidelity) and Corrected mode (N and P conserved; ice options); see
  `docs/modes.md`.
- Spin-up (`--spinup-years`), phosphorus and nitrogen budgets and the mass audit, comparison with
  observations and fit indicators.
- Writing parameter values back into a study file for Windows (byte-preserving).
- Linked studies: runner, in-place editing, water-balance tools.
- Optional `[calibration]` extra: Morris screening, Latin hypercube, NSGA-II, differential evolution,
  an evaluation database, campaign specs and a resumable batch runner (`aquatox-py-calibrate`).
- Licence: Common Public License 1.0, as the AQUATOX 3.2 source.
