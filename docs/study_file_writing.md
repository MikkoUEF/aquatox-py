# Writing study files for Windows AQUATOX

Models are built in the Windows AQUATOX GUI and run here. To take a changed or
calibrated model back to Windows, `aquatox.scenario_writer` writes new values
into a copy of the study `.txt`. It edits only the bytes of the values it is
asked to change; everything else (comments, other fields, stored results,
CRLF line ends) stays byte for byte. With no changes the output is identical
to the input.

The written file is meant to be opened in Windows AQUATOX 3.2. Re-open it
there once before relying on it; that is the only full check of the round
trip.

## Changing parameters

```python
from aquatox import scenario_writer as sw

sw.write_scenario(
    "Lake George NY.txt", "Lake George NY_new.txt",
    {
        "plant:Phyto, Green:p_max": 1.8,             # PlantRecord of "Phyto, Green"
        "animal:Daphnia:c_max": 1.1,                 # AnimalRecord of "Daphnia"
        "remin:site:k_nitri": 0.05,                  # the site's remineralization record
        "initial:Total Ammonia as N:initial_cond": 0.05,
    },
)
```

Keys are `family:instance:field`. Values are absolute (not multipliers) and
written in the file's own number format (`1.80000000000000E+0000`).

| Family | Instance | Fields |
|---|---|---|
| `plant` | the `PlantName` in the study's plant record | `p_max`, `kp`, `kn`, `kco2`, `light_sat`, `min_light_sat`, `max_light_sat`, `q10`, `t_opt`, `t_max`, `t_ref`, `resp20`, `kresp`, `kmort`, `emort`, `ksed`, `esed`, `ecoeff_phyto`, `red_still_water`, `n_half_sat_internal`, `p_half_sat_internal`, `max_n_uptake`, `max_p_uptake`, `min_n_ratio`, `min_p_ratio`, `f_crit`, `k_cap`, `macro_vel_max` |
| `animal` | the `AnimalName` | `c_max`, `f_half_sat`, `b_min`, `q10`, `t_opt`, `t_max`, `t_ref`, `endog_resp`, `k_resp`, `k_excr`, `pct_gamete`, `g_mort`, `k_mort`, `k_cap`, `mean_weight`, `life_span`, `ave_drift`, `ca`, `cb`, `ra`, `rb`, `rq`, `rto`, `rtm`, `rtl`, `rk1`, `rk4`, `act`, `bact`, `frac_in_water_col`, `pref_riffle`, `pref_pool`, `vel_max`, `fishing_frac`, `p2org`, `n2org`, `wet2dry`, `burrow_index` |
| `chemical` | 1-based chemical index | `mol_weight`, `solubility`, `henry`, `vapor_pressure`, `log_kow` |
| `chemical_params` | 1-based chemical index | `pka`, `k_uncat`, `k_acid`, `k_base`, `en`, `photolysis_rate`, `km_degrdn`, `km_degr_anaerobic`, `k_p_sed`, `k1_detritus` |
| `remin` | `site` | `k_denitri_wat`, `k_denitri_bot`, `k_nitri`, `decay_max_lab`, `decay_max_refr`, `k_sed`, `p2org_refr` |
| `initial` | the state variable's name (`PName`, e.g. `Total Ammonia as N`) | `initial_cond` |

A plant or animal name is the record's own name (`"Phyto, Green"`), not the
state-variable label (`"Greens1: [Phyto, Green]"`). The plant field
`frac_sloughed` is not writable (the file stores it as a percentage).

Every key is resolved before anything is written: an unknown family, field or
name raises `ScenarioWriteError` and no file is produced. `apply_changes(text,
changes)` does the same on a string.

## Diagenesis parameters

The sediment diagenesis constants (`TParameter` blocks) are set by symbol:

```python
from pathlib import Path
from aquatox import scenario_writer as sw

text = Path("Onondaga Lake NY Sed Diagenesis.txt").read_bytes().decode("latin-1")
text = sw.set_diagenesis(text, {"w2": 0.0005, "Dd": 0.002})
Path("Onondaga_new.txt").write_bytes(text.encode("latin-1"))
```

Read and write as `latin-1` bytes, as above, so that line ends and special
characters pass through unchanged.

## Loadings and the run period

| Function | Does |
|---|---|
| `scale_loads(text, load_targets(study_path, "P"), 0.5)` | Multiplies every slot of the P loadings (constants and series) by 0.5; `"N"` for nitrate and ammonia. This is what `--scale-load` uses. |
| `map_loading(text, slot, fn, pname=...)` | Applies `fn` to one loading slot of one state variable: `slot` is `inflow`, `point_source`, `direct_precip` or `nonpoint_source`. Without `pname`, `record=sw.DETRITAL_INPUT_RECORD` addresses the detrital input. |
| `loading_slots(text, pname)` | The slots a loading record holds. |
| `set_last_day(text, datetime(...))` | Sets the study's `LastDay`, so Windows runs to that day. |
| `add_state_variables(text, template_text, {nstate: initial})` | Copies state variables (by `nState`) from another study into this one, with the given initial conditions. |

```python
from datetime import datetime
from pathlib import Path
from aquatox import scenario_writer as sw

src = "my_study.txt"
text = Path(src).read_bytes().decode("latin-1")
text = sw.scale_loads(text, sw.load_targets(src, "P"), 0.5)
text = sw.map_loading(text, "inflow", lambda v: v * 1.2, pname="Nitrate as N")
text = sw.set_last_day(text, datetime(2022, 12, 31))
Path("my_study_scenario.txt").write_bytes(text.encode("latin-1"))
```

The scaled study written by `aquatox-py run --scale-load` is produced the same
way and can be opened in Windows directly.

`map_loading` and `scale_loads` read loading series whose dates are written
`dd/mm/yyyy` (`08/01/1992`) or `d.m.yyyy` (`1.1.1972`, as Windows AQUATOX
writes them on a computer with a Finnish date format), and write every series
they change as `dd/mm/yyyy`, the form Windows AQUATOX reads back (it fails on
dot dates). Every study writer (`write_scenario`, `write_linked_study`,
`--scale-load`, the calibration write-back) also rewrites any other series
that holds a `d.m.yyyy` date to `dd/mm/yyyy`, so a written study never holds
a dot date. A date with a time of day,
or in any other form, raises `ScenarioWriteError`, and the input is not
changed. `set_last_day` changes the study's last day only:

```python
text = Path("Lake George NY.txt").read_bytes().decode("latin-1")
text = sw.set_last_day(text, datetime(1972, 12, 30))
Path("Lake George NY_1972.txt").write_bytes(text.encode("latin-1"))
```

## Corrected mode and Windows

Pass the mode the values were obtained in:

```python
sw.write_scenario(src, out, changes, model_mode="corrected")
```

With `"corrected"` the writer warns (`CorrectedModeWarning`): Windows will
run the file in its own mode and will not reproduce a Corrected-mode result.
The file is still written.

## Linked studies

`write_scenario` refuses a linked (multi-segment) study. Use
`write_linked_study(source, output, changes, model_mode=None)`:

- organism and chemical values (`plant`, `animal`, `chemical`,
  `chemical_params`) are written once, in the study's template, which Windows
  applies to every segment;
- site values are written in their own segment only, addressed by the
  segment number: `initial:<SegNumber>/<PName>:initial_cond` and
  `remin:<SegNumber>:<field>`.

For segments, link flows and loading series of a linked study see
[linked_studies.md](linked_studies.md).

## Calibration results

A calibration campaign writes each reported solution as a study file with the
same writer (`solutions/*.txt`, with a `.json` listing what was written). Group
multipliers are expanded to each organism's value, `init:` multipliers to
each state variable's initial condition, and `diagenesis:` keys go through
`set_diagenesis`. Keys without a writer (`site:` fields) are listed as not
written. For linked studies only the vector is saved. See
[calibration.md](calibration.md).
