# aquatox/linked_run.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Run a linked study from the command line and write each segment's series.

    python -m aquatox.linked_run STUDY.txt --out PREFIX [--mode corrected]
        [--layer1-solver exponential] [--spinup-years N] [--budget]
        [--days N] [--segments a,b] [--allow-unvalidated]

Writes ``PREFIX_<segment>.csv`` (';'-separated, one row per reporting day:
volume, flows, epilimnion temperature, the four calibration targets and the
nutrient and detritus states), ``PREFIX_budget.json`` with ``--budget``
(``aquatox.budget`` summary; ``segments``: each segment's own budget with
the washin over its links booked, ``lake_from_segments``: the lake's, its
outflow = all washout - all washin; ``budget.SegmentBook``)
and ``PREFIX_run.json`` (wall time, period, spin-up, error).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

COLUMNS = ["volume_m3", "inflow_m3_per_day", "outflow_m3_per_day", "temp_epi_degC", "chlorophyll_a_ug_l",
           "phosphorus_total_mg_l", "nitrogen_total_mg_l", "oxygen_mg_l"]


def segment_rows(sim):
    """(column names, [(date, {column: value})]) of one segment's run."""
    from .regression import run_model_on_simulation
    m = run_model_on_simulation(sim, already_run=True)
    extra = [n for n in m.series if n not in COLUMNS
             and any(k in n for k in ("Phosph", "Ammonia", "Nitrate", "Detr"))]
    names = [c for c in COLUMNS if c in m.series] + extra
    dates = sorted(set().union(*[set(m.series.get(c, {})) for c in names])) if names else []
    return names, [(d, {c: m.series.get(c, {}).get(d) for c in names}) for d in dates]


def write_segment_csv(path: Path, sim) -> None:
    names, rows = segment_rows(sim)
    with open(path, "w", newline="") as fh:
        fh.write("date;" + ";".join(names) + "\n")
        for d, row in rows:
            fh.write(d.date().isoformat() + ";" + ";".join(
                "" if row[c] is None else repr(row[c]) for c in names) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m aquatox.linked_run", description=__doc__.split("\n\n")[0])
    ap.add_argument("study")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--mode", default="aquatox", choices=["aquatox", "corrected"])
    ap.add_argument("--layer1-solver", default="explicit", choices=["explicit", "exponential"])
    ap.add_argument("--spinup-years", type=float, default=0.0,
                    help="run the period's own forcing N years first and start from the end state "
                         "(aquatox.spinup); default 0")
    ap.add_argument("--budget", action="store_true", help="N and P budget of the run (not the spin-up)")
    ap.add_argument("--days", type=int, help="stop after N days")
    ap.add_argument("--segments", help="comma-separated segments (and what they need)")
    ap.add_argument("--allow-unvalidated", action="store_true")
    a = ap.parse_args(argv)
    if a.spinup_years < 0:
        ap.error("--spinup-years must be >= 0")

    from .linked import LinkedRun, load_linked_study
    study = load_linked_study(a.study)
    study.model_mode = a.mode
    study.layer1_solver = a.layer1_solver
    first_seg = next(iter(study.segments))
    env, _ = study.load_segment(first_seg)
    first, last = env.setup.first_day, env.setup.last_day
    end = first + timedelta(days=a.days) if a.days else None
    run = LinkedRun(study, allow_unvalidated=a.allow_unvalidated)
    audit = None
    if a.budget:
        from . import budget as _bd
        audit = _bd.start()
    t0 = time.time()
    err = None
    try:
        run.run(segments=a.segments.split(",") if a.segments else None, end=end, spinup_years=a.spinup_years)
    except Exception as exc:          # recorded, then the run's partial output is still written
        err = "".join(traceback.format_exception(exc))
        print(err, file=sys.stderr)
    wall = time.time() - t0
    prefix = Path(a.out)
    if audit is not None:
        from . import budget as _bd
        _bd.stop()
        try:
            summary = audit.summary()
            summary["period"] = {"first": str(audit.days[0]["t"]) if audit.days else None,
                                 "last": str(audit.days[-1]["t"]) if audit.days else None,
                                 "days": len(audit.days)}
            with open(f"{prefix}_budget.json", "w") as fh:
                json.dump(summary, fh, indent=1, default=str)
        except Exception as exc:
            print("budget summary failed:", exc, file=sys.stderr)
    for seg_id, sim in run.sims.items():
        try:
            write_segment_csv(Path(f"{prefix}_{seg_id}.csv"), sim)
        except Exception as exc:
            print(seg_id, "no output:", exc, file=sys.stderr)
    with open(f"{prefix}_run.json", "w") as fh:
        json.dump({"wall_s": wall, "error": err, "first_day": str(first), "last_day": str(end or last),
                   "mode": a.mode, "layer1_solver": a.layer1_solver, "spinup_years": a.spinup_years}, fh, indent=1)
    print(f"done {prefix} wall {wall:.0f} s {'error' if err else 'ok'}", file=sys.stderr)
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main())
