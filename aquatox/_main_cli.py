# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
import argparse
import difflib
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

from aquatox.core import Simulation, ODESolver
from aquatox.excel_utils import write_excel
from aquatox.io_utils import ScenarioIO
from aquatox.state import Biota
from aquatox import light as _light

class UsageError(ValueError):
    """A mistake on the command line, reported without a traceback."""


#: Accepted date forms: Finnish/European Windows locales (15.10.2020,
#: 15/10/2020, with or without a time) and ISO (2020-10-15).
_DATE_FORMS = ("%d.%m.%Y", "%d/%m/%Y", "%Y-%m-%d", "%d.%m.%Y %H:%M", "%d.%m.%Y %H:%M:%S",
               "%d/%m/%Y %H:%M", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S")


def _parse_date(raw: str) -> datetime:
    text = raw.strip()
    for fmt in _DATE_FORMS:
        try:
            t = datetime.strptime(text, fmt)
            return datetime(t.year, t.month, t.day)
        except ValueError:
            continue
    m = re.fullmatch(r"(\d{1,2})[/.](\d{1,2})[/.](\d{4})(?:\s.*)?", text)
    if m and int(m.group(2)) > 12 and int(m.group(1)) <= 12:
        day, month = m.group(2), m.group(1)
        raise UsageError(f"date {raw!r} looks like month/day/year (a US Windows locale); "
                         f"write day.month.year, {int(day)}.{int(month)}.{m.group(3)}, "
                         f"or {m.group(3)}-{int(month):02d}-{int(day):02d}")
    raise UsageError(f"date {raw!r} not understood; write day.month.year (15.10.2020) "
                     "or year-month-day (2020-10-15)")


def _check_study(path: str) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    where = p.parent if str(p.parent) else Path(".")
    hint = ""
    if where.is_dir():
        names = [x.name for x in where.iterdir() if x.suffix.lower() == ".txt"]
        close = difflib.get_close_matches(p.name, names, n=3, cutoff=0.5)
        if close:
            hint = "; did you mean " + ", ".join(repr(str(where / c)) for c in close) + "?"
    elif not where.exists():
        hint = f"; the folder {str(where)!r} does not exist either"
    raise UsageError(f"study file not found: {path}{hint}")


def _check_mode(raw: str) -> str:
    from aquatox import modes
    mode = raw.strip().lower()
    if mode not in modes.MODES:
        raise UsageError(f"unknown mode {raw!r}: use {' or '.join(modes.MODES)}")
    return mode


def _check_layer1_solver(raw: str) -> str:
    from aquatox import modes
    name = raw.strip().lower()
    if name not in modes.LAYER1_SOLVERS:
        raise UsageError(f"unknown layer-1 solver {raw!r}: use {' or '.join(modes.LAYER1_SOLVERS)}")
    return name


def _check_vertical_dispersion(raw: str, mode: str):
    """Packet VD1: aquatox, temperature or a positive number of m2/d;
    anything but aquatox needs --mode corrected."""
    from aquatox import modes
    try:
        value = modes.check_vertical_dispersion(raw)
    except ValueError:
        raise UsageError(f"unknown vertical dispersion {raw!r}: use aquatox, temperature or a positive "
                         "number of m2/d") from None
    if value != modes.VD_AQUATOX and mode != modes.CORRECTED:
        raise UsageError(f"--vertical-dispersion {modes.vertical_dispersion_text(value)} is Corrected mode "
                         "only: add --mode corrected (Aquatox mode keeps Windows' CalcVertDispersion)")
    return value


def _as_date(t):
    return t.date() if isinstance(t, datetime) else t


def _ice_settings(args):
    """Packet W1: IceSettings from the --ice-* options, or None when none
    is given (Windows' temperature rule). Corrected mode only."""
    given = (args.ice_dates, args.ice_series, args.ice_light_transmission, args.under_ice_algal_depth,
             args.ice_fraction_threshold)
    if all(v is None for v in given):
        return None
    if args.mode != "corrected":
        raise UsageError("--ice-dates, --ice-series, --ice-light-transmission and --under-ice-algal-depth "
                         "are Corrected mode only: add --mode corrected")
    from aquatox import ice as _ice
    try:
        return _ice.build(args.ice_dates, args.ice_series, args.ice_light_transmission,
                          args.under_ice_algal_depth, args.ice_fraction_threshold)
    except (ValueError, OSError) as exc:
        raise UsageError(str(exc)) from None


def default_output(study: Path) -> Path:
    """``<study>_series.csv`` next to the study."""
    return study.with_name(study.stem + "_series.csv")


def _parse_scale_load(raw: str) -> dict:
    """``P=0.8`` or ``P=0.8,N=1.0`` -> {"P": 0.8, "N": 1.0}; ``PO4=0.8``
    scales phosphate only (not together with P)."""
    out = {}
    for part in raw.split(","):
        key, sep, value = part.partition("=")
        key = key.strip().upper()
        if not sep or key not in ("P", "PO4", "N"):
            raise UsageError(f"--scale-load {raw!r}: write P=0.8, PO4=0.8 or P=0.8,N=1.0")
        try:
            out[key] = float(value)
        except ValueError:
            raise UsageError(f"--scale-load {raw!r}: {value.strip()!r} is not a number") from None
        if not out[key] >= 0:
            raise UsageError(f"--scale-load {raw!r}: a factor must be 0 or more")
    if "P" in out and "PO4" in out:
        raise UsageError(f"--scale-load {raw!r}: give P (all P loads) or PO4 (phosphate only), not both")
    return out


def _factor_text(x: float) -> str:
    return f"{x:g}"


def scaled_study(study: Path, factors: dict, folder: Path) -> Path:
    """The study with its external P and/or N load scaled, written to
    ``folder`` as ``<study>_P0.8_N1.txt`` (packet R2 A1): every slot of the
    loadings the scenario runner's ``P_load`` / ``N_load`` drivers scale
    (``scenario_writer.load_targets``), nothing else changed except that
    series dates written ``d.m.yyyy`` become ``dd/mm/yyyy`` (Windows' form)."""
    from aquatox import scenario_writer as sw
    text = study.read_bytes().decode("latin-1")
    for nut in ("P", "PO4", "N"):
        f = factors.get(nut)
        if f is not None and f != 1.0:
            text = sw.scale_loads(text, sw.load_targets(study, nut), f)
    tag = "_".join(f"{k}{_factor_text(v)}" for k, v in sorted(factors.items()))
    out = folder / f"{study.stem}_{tag}.txt"
    if out.resolve() == study.resolve():
        raise UsageError(f"the scaled study would overwrite {study}")
    out.write_bytes(sw.windows_study_text(text).encode("latin-1"))   # P2 addendum 3: no dot dates
    return out


#: Packet W1.4: columns appended to --all-series-csv. The hypolimnion's are
#: empty while the lake is mixed (no hypolimnion segment).
W1_HYPO = (("hypo_oxygen_mg_l", "oxygen_mg_l"), ("hypo_phosphorus_total_mg_l", "phosphorus_total_mg_l"),
           ("hypo_nitrogen_total_mg_l", "nitrogen_total_mg_l"), ("hypo_chlorophyll_a_ug_l", "chlorophyll_a_ug_l"),
           ("hypo_PO4_mg_l", "phosphorus"), ("hypo_NH4_mg_l", "ammonia"), ("hypo_NO3_mg_l", "nitrate"))
W1_COLUMNS = ("ice", "secchi_m") + tuple(c for c, _ in W1_HYPO)


def _w1_day(sim, t) -> dict:
    """The day's ice flag (from the run's active ice source) and Secchi
    depth (eq. as the scenario runner's, from the day's starting state)."""
    from aquatox import algae as _al
    from aquatox import ice as _ice
    from aquatox.photosynthesis import secchi_depth
    temp = sim._find_driver("temperature", "temperature")
    row = {"ice": 1 if _ice.is_ice(sim.env, temp.value if temp is not None else None) else 0}
    try:
        row["secchi_m"] = secchi_depth(_al._water_column_extinction(None, t, sim.env, sim.state_vars))
    except Exception:                       # no light-climate inputs: no Secchi
        row["secchi_m"] = None
    return row


def _w1_columns(sim, hook) -> dict:
    """date -> the W1.4 columns: the hook's ice/Secchi and the
    hypolimnion's states on the days it existed."""
    from aquatox.regression import TargetContext
    from aquatox.state import _find_by_kind
    out = {d: dict(v) for d, v in getattr(hook, "daily", {}).items()}
    if sim.hypo_outputs:
        hvars = sim.hypo_vars or sim.state_vars
        ctx = TargetContext(hvars, sim.env)
        names = {kind: getattr(_find_by_kind(hvars, kind), "name", None)
                 for kind in ("phosphorus", "ammonia", "nitrate")}
        for t, snap in sim.hypo_outputs:
            vals = ctx.values(snap)
            row = out.setdefault(_as_date(t), {})
            for col, key in W1_HYPO:
                row[col] = vals[key] if key in vals else (snap.get(names[key]) if names.get(key) else None)
    return out


class _RunHook:
    """``Simulation.on_day``: MaxEpiThick on stratified days (for
    --compare-observations) and, with --progress, one line per simulated
    month to stderr."""

    def __init__(self, progress: bool):
        from aquatox.evaluator import _DayHook, _Deadline
        self.inner = _DayHook(_Deadline(None))
        self.progress = progress
        self.daily = {}             # packet W1.4: date -> ice flag, Secchi
        self.started = None
        self.month = None

    @property
    def thermocline(self):
        return self.inner.thermocline

    def __call__(self, sim, t):
        import time
        self.inner(sim, t)
        self.daily[_as_date(t)] = _w1_day(sim, t)
        if not self.progress:
            return
        if self.started is None:
            self.started = time.monotonic()
        if (t.year, t.month) != self.month:
            self.month = (t.year, t.month)
            wall = time.monotonic() - self.started
            st = getattr(getattr(sim, "solver", None), "stats", None)
            steps = ""
            if st is not None and st.accepted:
                # packet R3.5: steps so far and their size
                steps = (f"  steps {st.accepted} (+{st.rejected} rejected), median h {st.quantile(0.5):.3g} d, "
                         f"min {st.min_h:.3g} d")
            print(f"progress: {t:%Y-%m-%d}  wall {int(wall // 3600)}:{int(wall % 3600 // 60):02d}:"
                  f"{int(wall % 60):02d}{steps}", file=sys.stderr, flush=True)


def compare_observations(sim, hook, csv_path: str, seasons, out_path: Path, window) -> Path:
    """Per-target n, bias and RMSE against a HERTTA-format file (packet R2
    A1), printed and written to ``out_path``."""
    import csv as _csv
    from aquatox import objectives as ob
    from aquatox.evaluator import TARGETS, _collect
    obs_file = Path(csv_path)
    if not obs_file.is_file():
        raise UsageError(f"observation file not found: {csv_path}")
    try:
        observations = ob.read_hertta(obs_file)
    except (KeyError, ValueError) as exc:
        raise UsageError(f"{csv_path} is not a HERTTA-format file ({exc}); see "
                         "aquatox/objectives.py read_hertta for the columns") from None
    sim.on_day = hook.inner                 # _collect reads the thermocline from it
    output = _collect(sim, TARGETS, None)
    rows, left = ob.compare_table(observations, output, seasons, window=window)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=ob.COMPARE_COLUMNS, delimiter=";")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Comparison with {obs_file.name} ({window[0]:%d.%m.%Y} - {window[1]:%d.%m.%Y}; "
          f"bias = model - observed):")
    print(f"  {'season':7} {'target':6} {'layer':11} {'n':>4} {'obs mean':>10} {'model mean':>10} "
          f"{'bias':>10} {'RMSE':>10} {'pbias %':>8} {'NSE':>7} {'KGE':>7}  unit")
    for r in rows:
        print(f"  {r['season']:7} {r['target']:6} {r['layer']:11} {r['n']:4d} {r['obs_mean']:10.4g} "
              f"{r['model_mean']:10.4g} {r['bias']:10.4g} {r['rmse']:10.4g} {r['pbias']:8.3g} {r['nse']:7.3g} "
              f"{r['kge']:7.3g}  {r['unit']}")
    print("  NSE and KGE on log values for TP and chl-a (column nse_kge_scale in the file).")
    in_window = sum(1 for o in observations if window[0] <= o.date <= window[1]
                    and o.target in ob.TARGET_COLUMNS)
    if left:
        reasons = {}
        for _, why in left:
            key = "no model row" if why.startswith("no model row") else why
            reasons[key] = reasons.get(key, 0) + 1
        print(f"  {len(left)} of {in_window} observations in the period left out: "
              + ", ".join(f"{v} {k}" for k, v in sorted(reasons.items())))
    print(f"Wrote observation comparison to: {out_path}")
    return out_path


def _build_matrix_table(names, matrix):
    header = ["predator \\ prey"] + list(names)
    rows = [header]
    for pred, row in zip(names, matrix):
        rows.append([pred] + ["" if value is None else value for value in row])
    return rows


def _normalize_matrix(matrix):
    normalized = []
    for row in matrix:
        positives = [value for value in row if isinstance(value, (int, float)) and value > 0]
        total = sum(positives)
        if total > 0:
            normalized.append(
                [
                    None
                    if value is None
                    else (value / total if isinstance(value, (int, float)) and value > 0 else 0.0)
                    for value in row
                ]
            )
        else:
            normalized.append([None if value is None else 0.0 for value in row])
    return normalized


def _print_state_variables_initialized(state_vars) -> None:
    print("State variables initialized:")
    if not state_vars:
        print("  (none)")
        return
    for sv in state_vars:
        print(f"  {sv.name} = {sv.value} [{sv.units}]")


def main(argv=None, prog=None) -> int:
    """``prog``: the command name in ``--help`` (``aquatox-py run`` from the console script; default
    the script's file name)."""
    try:
        return _main(argv, prog)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _main(argv=None, prog=None) -> int:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Simulate AQUATOX and export either all variables to CSV or the food web to Excel."
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Scenario .txt exported from the Windows AQUATOX GUI.",
    )
    parser.add_argument(
        "--start",
        help="Override the start date (15.10.2020, 15/10/2020 or 2020-10-15). "
        "Default: FirstDay from the scenario file.",
    )
    parser.add_argument(
        "--end",
        help="Override the end date (same forms). Default: LastDay from the scenario file.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        help="Override the reporting interval in days. Default: StoreStepSize from the scenario file.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Choose forcing modes by hand and confirm before writing output. "
        "Off by default: the scenario file already specifies them.",
    )
    parser.add_argument(
        "--food-web",
        help="Optional interspecies CSV (.cn). Defaults to AQ_Species_Models.cn in cwd.",
    )
    parser.add_argument(
        "--extend",
        action="store_true",
        help="Allow --end after the study's LastDay: the forcing repeats yearly past its end "
        "(as Windows does). For long runs see python -m aquatox.scenarios.",
    )
    parser.add_argument(
        "--mode",
        default="aquatox",
        help="Model mode (packet H13): aquatox reproduces Windows AQUATOX (the default); "
        "corrected conserves N and P. Written to the first line of the CSV.",
    )
    parser.add_argument(
        "--control-run",
        action="store_true",
        help="Run Windows' control run of the study instead of the study as written (packet MW1): "
        "its Control_Opt_Rec applied as AQUATOX does before a control run (by default nutrient, "
        "detritus and sediment multipliers 1 and their point-source, nonpoint and direct-"
        "precipitation loads off; organisms untouched). Compare it with Windows' ControlResults.",
    )
    parser.add_argument(
        "--layer1-solver",
        default="explicit",
        help="How a dynamic (unsteady) diagenesis layer 1 is integrated (packet R4): explicit "
        "(the default, with everything else, as Windows) or exponential (exact for the step's "
        "coefficients, mass-conserving, ~100x faster for lake A). No effect on a steady "
        "layer 1. Written to the CSV header when not explicit.",
    )
    parser.add_argument(
        "--vertical-dispersion",
        default="aquatox",
        help="Epilimnion-hypolimnion dispersion of a dynamically stratified single segment "
        "(packet VD1): aquatox (the default, as Windows: Straskraba's retention-time formula "
        "up to 180 d, else the temperature-based eq. 19), temperature (eq. 19 whatever the "
        "retention time) or a positive constant in m2/d while stratified. Corrected mode only "
        "when not aquatox; choose a constant from measured deep oxygen, never from chlorophyll. "
        "No effect on linked studies. Written to the CSV header when not aquatox.",
    )
    parser.add_argument(
        "--ice-dates",
        metavar="CSV",
        help="Ice cover from dates (packet W1; Corrected mode only): a ';' CSV with ice_on;ice_off "
        "(dd.mm.yyyy) per winter. Every ice gate (light, wind, reaeration, sedimentation, the "
        "under-ice algal layer, volatilisation) then uses these dates instead of Windows' "
        "temperature test (< 3 deg C); ice years (1 July-30 June) without a row fall back to it, "
        "with a warning.",
    )
    parser.add_argument(
        "--ice-series",
        metavar="CSV",
        help="Ice cover from a daily table (packet W1.2b; Corrected mode only): ';' CSV with "
        "date;ice[;ice_thickness_m;snow_thickness_m;light_transmission]. ice is 0/1 or a fraction "
        "(ice when >= --ice-fraction-threshold); light_transmission overrides "
        "--ice-light-transmission on that day. Missing days use the temperature rule.",
    )
    parser.add_argument(
        "--ice-fraction-threshold",
        type=float,
        default=None,
        help="An --ice-series fraction counts as ice at or above this (default 0.5).",
    )
    parser.add_argument(
        "--ice-light-transmission",
        type=float,
        default=None,
        help="Fraction of light under ice (Corrected mode only; default 0.15 = Windows).",
    )
    parser.add_argument(
        "--under-ice-algal-depth",
        default=None,
        metavar="M|none",
        help="Depth of the phytoplankton layer under ice, m (Corrected mode only; default 2 = "
        "Windows; 'none' = no confinement, the normal mixing depth).",
    )
    parser.add_argument(
        "--scale-load",
        metavar="P=0.8[,N=1.0]",
        help="Scale the study's external P and/or N load for this run without editing the study: "
        "P = phosphate (total P where the file gives it), the detrital input and organisms' own "
        "loadings; PO4 = phosphate only (dissolved P, e.g. wastewater P removal; refused with "
        "Total-P flags); N = nitrate and ammonia (as the scenario runner's P_load/PO4_load/N_load). "
        "The scaled "
        "copy is written beside the output (<study>_P0.8.txt, a file Windows can open) and the "
        "factors are recorded in the CSV header.",
    )
    parser.add_argument(
        "--compare-observations",
        metavar="CSV",
        help="Compare the run with a HERTTA-format observation file (columns as "
        "observations.csv: Site, date, depth, Value, Unit, Flag, AnalyteCode): per target "
        "and layer n, observed and model mean, bias (model - observed) and RMSE, printed and "
        "written to <output>_observations.csv. Needs daily rows (StoreStepSize 1 or --dt 1).",
    )
    parser.add_argument(
        "--season",
        default="all,jja,mjjaso",
        help="Seasons of --compare-observations, comma-separated: all, summer (= jja, June-August), "
        "jja, mjjaso (May-October). Default: %(default)s.",
    )
    parser.add_argument(
        "--budget",
        action="store_true",
        help="Add P and N budget columns to --all-series-csv, named as Windows names them (kg, "
        "cumulative): Tot. Mass, Tot. Load, Tot. Loss, Burial, Loss Fishing, Loss EmergeI, "
        "MB Test (= mass + loss - load), N Loss Denitrif., and Created (port), which Windows does "
        "not write. A day's row holds the totals at its start, as in Windows. Whole lake also "
        "while stratified (Windows then writes the epilimnion's mass). Run time ~1.7x.",
    )
    parser.add_argument(
        "--spinup-years",
        type=float,
        default=0,
        metavar="N",
        help="Spin-up (aquatox.spinup): run the period's own forcing for N years first and start the run "
        "from the end state (water, sediment and diagenesis layers, organisms). A pass shorter than the "
        "period ends on an anniversary of the start. Default 0 (none). The budget covers the run only. "
        "Written to the CSV header when > 0.",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Print one line per simulated month (date, wall time) to stderr.",
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--all-series-csv",
        help="CSV output path for all simulation variables. "
        "Default (no output option): <study>_series.csv next to the study.",
    )
    output_group.add_argument(
        "--foodweb-excel",
        help="Excel output path (.xml or .xlsx) for 2D food web matrices.",
    )
    args = parser.parse_args(argv)
    study = _check_study(args.input)
    args.mode = _check_mode(args.mode)
    args.layer1_solver = _check_layer1_solver(args.layer1_solver)
    args.vertical_dispersion = _check_vertical_dispersion(args.vertical_dispersion, args.mode)
    from aquatox.modes import VD_AQUATOX, vertical_dispersion_text
    start_arg = _parse_date(args.start) if args.start else None
    end_arg = _parse_date(args.end) if args.end else None
    factors = _parse_scale_load(args.scale_load) if args.scale_load else None
    seasons = [x.strip().lower() for x in args.season.split(",") if x.strip()]
    from aquatox.objectives import COMPARE_SEASONS
    bad = [x for x in seasons if x not in COMPARE_SEASONS]
    if bad:
        raise UsageError(f"--season {', '.join(bad)}: use {', '.join(COMPARE_SEASONS)}")
    if args.budget and args.foodweb_excel:
        raise UsageError("--budget adds columns to the series CSV, not to --foodweb-excel")
    header_lines = []
    if factors:
        folder = Path(args.all_series_csv).parent if args.all_series_csv else study.parent
        original = study
        study = scaled_study(study, factors, folder)
        args.input = str(study)
        header_lines += [f"scale_load: {', '.join(f'{k}={_factor_text(v)}' for k, v in sorted(factors.items()))}",
                         f"study: {original.name} (scaled copy {study.name})"]
        print(f"Scaled load ({header_lines[0][12:]}): wrote {study}")
    if args.layer1_solver != "explicit":
        header_lines.append(f"layer1_solver: {args.layer1_solver}")
    if args.vertical_dispersion != VD_AQUATOX:
        header_lines.append(f"vertical_dispersion: {vertical_dispersion_text(args.vertical_dispersion)}"
                            + (" m2/d" if not isinstance(args.vertical_dispersion, str) else ""))
    if args.control_run:
        header_lines.append("control_run: Windows' control run (Control_Opt_Rec applied)")
    if args.spinup_years < 0:
        raise UsageError(f"--spinup-years {args.spinup_years}: must be >= 0")
    if args.spinup_years:
        header_lines.append(f"spinup_years: {args.spinup_years:g}")
    ice_settings = _ice_settings(args)
    if ice_settings is not None:
        header_lines.append(ice_settings.describe())
    if not args.all_series_csv and not args.foodweb_excel:
        args.all_series_csv = str(default_output(study))

    print(f"Starting scenario load from file: {args.input}")
    env, state_vars = ScenarioIO.load_initial_conditions(
        args.input,
        food_web_path=args.food_web,
        interactive=args.interactive,
    )
    print("Environment values initialized:")
    print(f"  volume = {env.volume}")
    print(f"  area = {env.area}")
    print(f"  depth_mean = {env.depth_mean}")
    print(f"  depth_max = {env.depth_max}")
    print(f"  inflow_series entries = {len(env.inflow_series)}")
    print(f"  outflow_series entries = {len(env.outflow_series)}")
    print(f"  temp_epi_series entries = {len(env.temp_epi_series)}")
    print(f"  temp_hypo_series entries = {len(env.temp_hypo_series)}")
    print(f"  temp_forcing_mode = {env.temp_forcing_mode}")
    print(f"  wind_series entries = {len(env.wind_series)}")
    print(f"  wind_forcing_mode = {env.wind_forcing_mode}")
    print(f"  light_series entries = {len(env.light_series)}")
    print(f"  light_forcing_mode = {env.light_forcing_mode}")
    print(f"  ph_series entries = {len(env.ph_series)}")
    print(f"  ph_forcing_mode = {env.ph_forcing_mode}")
    print(f"  tss_series entries = {len(env.tss_series)}")
    print(f"  tss_forcing_mode = {env.tss_forcing_mode}")
    print(f"  inorganic_solids_mode = {env.inorganic_solids_mode}")
    print(f"  food_web loaded = {env.food_web is not None}")
    setup = env.setup
    if setup is not None:
        print("Run control from the scenario file (SetupRecord):")
        print(f"  first_day = {setup.first_day}")
        print(f"  last_day = {setup.last_day}")
        print(f"  store_step_size = {setup.store_step_size} d (reporting interval)")
        print(f"  relative_error = {setup.relative_error}")
        print(f"  use_fix_step_size = {setup.use_fix_step_size}"
              f" (fix_step_size = {setup.fix_step_size} d)")
        print(f"  min_step_size = {setup.min_step_size} d")
    _print_state_variables_initialized(state_vars)

    series_keys = set(env.inflow_series.keys()) | set(env.outflow_series.keys())
    if not series_keys:
        print("No inflow/outflow series found; cannot run waterflow simulation.")
        return 1

    # The scenario file states the period and the reporting interval; the
    # command line only overrides them.
    if start_arg is not None:
        start = start_arg
    elif setup is not None and setup.first_day is not None:
        start = setup.first_day
    else:
        start = min(series_keys)
    if end_arg is not None:
        end = end_arg
    elif setup is not None and setup.last_day is not None:
        end = setup.last_day
    else:
        end = max(series_keys)
    if args.dt is not None:
        dt_days = args.dt
    elif setup is not None:
        dt_days = setup.store_step_size
    else:
        dt_days = 1.0
    if start > end:
        raise UsageError(f"the start {start:%d.%m.%Y} is after the end {end:%d.%m.%Y}")
    first = setup.first_day if setup is not None else None
    last = setup.last_day if setup is not None else None
    period = f"{first:%d.%m.%Y} - {last:%d.%m.%Y}" if first and last else "?"
    if first is not None and start < first:
        raise UsageError(f"the start {start:%d.%m.%Y} is before the study period ({period}): "
                         "its initial conditions are for the first day")
    if last is not None and end > last and not args.extend:
        raise UsageError(f"the end {end:%d.%m.%Y} is after the study period ({period}); add --extend "
                         "to repeat its forcing yearly past the end, or use python -m aquatox.scenarios "
                         "for long runs")

    solver = ODESolver.from_setup(setup) if setup is not None else ODESolver()
    print(f"Integrating with {solver.method}"
          f" (relative_error = {solver.relative_error})"
          f" from {start:%d.%m.%Y} to {end:%d.%m.%Y},"
          f" reporting every {dt_days} d")
    simulation = (Simulation(env=env, state_vars=state_vars, solver=solver).set_mode(args.mode)
                  .set_layer1_solver(args.layer1_solver)
                  .set_vertical_dispersion(args.vertical_dispersion))
    print(f"Model mode: {args.mode}")
    if args.control_run:
        from aquatox import control_run as _cr
        try:
            notes = _cr.apply(simulation, _cr.read(args.input))
        except _cr.ControlRunError as exc:
            raise UsageError(f"--control-run: {exc}") from None
        print("Control run (Control_Opt_Rec applied): "
              + (f"{len(notes)} change(s)" if notes else "it changes nothing this study uses"))
        for line in notes:
            print(f"  {line}")
    if args.layer1_solver != "explicit":
        print(f"Layer-1 solver: {args.layer1_solver}")
    if args.vertical_dispersion != VD_AQUATOX:
        print(f"Vertical dispersion: {vertical_dispersion_text(args.vertical_dispersion)}"
              + (" m2/d while stratified" if not isinstance(args.vertical_dispersion, str) else " (eq. 19)"))
    if ice_settings is not None:
        from aquatox import ice as _ice
        _ice.set_ice(simulation, ice_settings)
        print(ice_settings.describe()[0].upper() + ice_settings.describe()[1:])
        ice_settings.warn_uncovered(_as_date(start), _as_date(end))
    # Before the day hook and the budget: they see the run only.
    if args.spinup_years:
        from aquatox.spinup import spin_up
        ends = spin_up(simulation, args.spinup_years, last_day=end, first_day=start)
        print(f"Spin-up: {args.spinup_years:g} years in {len(ends)} pass(es) of {start:%d.%m.%Y} - {end:%d.%m.%Y}")
    hook = _RunHook(args.progress)
    simulation.on_day = hook
    audit = None
    if args.budget:
        from aquatox import budget as _bd
        audit = _bd.start()
    try:
        simulation.run(time_end=end, dt_days=dt_days, time_start=start)
    finally:
        if audit is not None:
            _bd.stop()
    results = simulation.output_results()
    print("Final volume (m^3):", env.volume)
    print(f"Simulated steps: {len(results)}")

    if args.interactive:
        confirm = input("Export outputs now? [y/N] ").strip().lower()
        if confirm not in ("y", "yes"):
            print("Export skipped by user.")
            return 0

    if args.all_series_csv:
        from aquatox.regression import TargetContext
        from aquatox import ice as _ice_mod
        targets = TargetContext(simulation.state_vars, env)
        w1 = _w1_columns(simulation, hook)
        rows = []
        for t, snapshot in results:
            temp_epi = None
            temp_hypo = None
            if env.temp_epi_series:
                temp_epi = env._get_series_value(env.temp_epi_series, t)
                if env.temp_hypo_series:
                    temp_hypo = env._get_series_value(env.temp_hypo_series, t)
                else:
                    temp_hypo = temp_epi
            elif env.temp_forcing_mode in ("series", "series_interpolate", "mean_range", "constant"):
                epi_value, hypo_value, _ = env.get_temperature_pair(t)
                temp_epi = epi_value
                temp_hypo = hypo_value
            ph_value = (
                env._get_series_value(env.ph_series, t) if env.ph_series else env.get_ph(t)
            )
            # Ice cover (manual 3.6-3.7): mirrors the gate Simulation.run
            # applies internally, since this export re-derives wind/light
            # independently rather than reading back what the run used --
            # see the matching comment in aquatox/regression.py.
            under_ice, ice_transmission = _ice_mod.state_on(env, t, temp_epi)
            wind_value = env.get_wind(t)
            if wind_value is not None and under_ice:
                wind_value = 0.0
            light_value = env.get_light(t)
            if light_value is not None:
                light_value *= ice_transmission
            tss_value = env.get_tss(t)
            # The run's own row holds the interval's forcings (CLAUDE.md
            # 5.68; the same in aquatox/regression.py).
            if snapshot.get("Temperature_Epilimnion") is not None:
                temp_epi = snapshot["Temperature_Epilimnion"]
            if snapshot.get("wind_m_s") is not None:
                wind_value = snapshot["wind_m_s"]
            if snapshot.get("light_ly_d") is not None:
                light_value = snapshot["light_ly_d"]
            if snapshot.get("ph") is not None:
                ph_value = snapshot["ph"]
            if snapshot.get("tss_mg_l") is not None:
                tss_value = snapshot["tss_mg_l"]
            rows.append(
                (
                    t,
                    {
                        "volume_m3": snapshot.get("volume_m3", env.volume),
                        "inflow_m3_per_day": snapshot.get("inflow_m3_per_day"),
                        "outflow_m3_per_day": snapshot.get("outflow_m3_per_day"),
                        "temp_epi_degC": temp_epi,
                        "temp_hypo_degC": temp_hypo,
                        "wind_m_s": wind_value,
                        "light_ly_d": light_value,
                        "ph": ph_value,
                        "tss_mg_l": tss_value,
                        **targets.values(snapshot),
                    },
                )
            )
        extra_columns = None
        for t, values in rows:
            values.update(w1.get(_as_date(t), {}))
        if audit is not None:
            from aquatox import budget as _bd
            daily = _bd.windows_columns(audit)
            extra_columns = [f"{nut} {c}" for nut in ("P", "N") for c in _bd.WINDOWS_COLUMNS] + ["N Loss Denitrif."]
            for t, values in rows:
                values.update(daily.get(datetime(t.year, t.month, t.day), {}))
            summary = audit.summary()["budget"]
            for nut in ("P", "N"):
                b = summary[nut]
                print(f"{nut} budget, kg: load {b['load_kg']:.6g}, losses {b['losses_kg']:.6g}, "
                      f"created {b['created_kg']:.6g}, change {b['change_kg']:.6g}, "
                      f"residual {b['residual_kg']:.3g}")
        # Packet W1.4: appended after every existing column (budget too).
        extra_columns = (extra_columns or []) + list(W1_COLUMNS)
        ScenarioIO.save_all_series(rows, args.all_series_csv, model_mode=env.model_mode,
                                   header_lines=header_lines, extra_columns=extra_columns)
        print(f"Wrote all series output to: {args.all_series_csv}")

    if args.compare_observations:
        base = Path(args.all_series_csv) if args.all_series_csv else default_output(study)
        compare_observations(simulation, hook, args.compare_observations, seasons,
                             base.with_name(base.stem + "_observations.csv"), (start, end))

    if args.foodweb_excel:
        if env.food_web is None:
            print("Food web not available; skipping food web export.")
        else:
            organisms = [sv for sv in state_vars if isinstance(sv, Biota)]
            names, preferences, egestion = env.food_web.build_foodweb_matrices(organisms)
            if not names:
                print("No biota initialized; skipping food web export.")
            else:
                pref_table_raw = _build_matrix_table(names, preferences)
                pref_table_norm = _build_matrix_table(names, _normalize_matrix(preferences))
                egestion_table = _build_matrix_table(names, egestion)
                write_excel(
                    args.foodweb_excel,
                    {
                        "Preferences (Raw)": pref_table_raw,
                        "Preferences (Normalized)": pref_table_norm,
                        "Egestion Coefficients": egestion_table,
                    },
                )
                print(f"Wrote food web Excel XML to: {args.foodweb_excel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
