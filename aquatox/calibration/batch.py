# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""One calibration campaign, run or resumed in a folder: in one go, or as a
chain of batch jobs (e.g. Slurm), each continuing where the last stopped.

    python -m aquatox.calibration.batch check SPEC [--workers N]
    python -m aquatox.calibration.batch run SPEC --out DIR [--workers N] [--db DB]
           [--time-left auto|SECONDS] [--margin 300] [--factor 1.3]

``run`` is the service's ``run_one`` without the queue: the folder ``DIR``
is the campaign (its name is the campaign id). The first job copies the
spec, study and observations into ``DIR/input`` (as a submission does); a
later job on the same folder uses those copies, and refuses a SPEC that
differs from them, so a chain cannot change its campaign half way.

Checkpoint and resume are the engine's (``evaluations.jsonl`` per finished
run, ``state.pkl`` per pymoo generation, CLAUDE.md 5.113). This module adds
only the time limit (``slurm.Deadline``): before each generation it checks
that the generation fits in the job's time left; inside a generation a
signal or the hard margin stops the workers (finished runs are kept).

Exit codes (``slurm``): 0 done (``DONE.json`` written; a rerun is a no-op),
75 stopped early, resubmit; 2 spec error; 3 refused (e.g. the baseline
creates P); 1 failed (``error.txt``). Every job appends one line to
``DIR/jobs.jsonl``.

``--workers`` may exceed the service's 32 (one whole node); the default is
the spec's value. pymoo's population defaults to the worker count, so
choose ``workers`` before the first job; a resumed job may use fewer or more
workers without changing any result (each run is independent of the pool).
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import socket
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

from . import MAX_WORKERS
from . import engine
from .slurm import (EXIT_DONE, EXIT_FAILED, EXIT_REFUSED, EXIT_RESUME, EXIT_SPEC, Deadline,
                    slurm_time_left)
from .spec import SpecError, check, input_files, load, rewrite_inputs, sha256_of


def _cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:                    # pragma: no cover - not Linux
        return os.cpu_count() or 1


def _log(msg: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {msg}", flush=True)


def prepare(spec_path: Path, out: Path, workers: Optional[int]) -> dict:
    """The campaign's spec with its inputs copied into ``out/input`` (first
    job) or read back from there (later jobs). Returns the spec as stored."""
    inp = out / "input"
    stored = inp / "spec.json"
    raw = load(spec_path)
    if workers:
        raw["workers"] = int(workers)
    if stored.exists():
        old = json.loads(stored.read_text(encoding="utf-8"))
        meta = json.loads((inp / "source.json").read_text(encoding="utf-8"))
        if meta["spec_sha256"] != sha256_of({k: v for k, v in raw.items() if k != "workers"}):
            raise SpecError([f"{spec_path}: differs from the spec this campaign started with "
                             f"({stored}); use a new --out folder for a new campaign"])
        old["workers"] = raw.get("workers", old.get("workers"))
        return old
    camp = check(raw, base_dir=spec_path.parent, max_workers=max(MAX_WORKERS, int(raw.get("workers", 0) or 0)))
    inp.mkdir(parents=True, exist_ok=True)
    files = {"study": "study" + camp.study.suffix.lower()}
    shutil.copyfile(camp.study, inp / files["study"])
    # the ice file (packet W1) and a linked study's segment-site table travel with it
    for name, source in input_files(camp).items():
        shutil.copyfile(source, inp / name)
    copy = rewrite_inputs(raw, camp)
    copy["study"] = files["study"]
    # the resolved algorithm (pop_size, generations, r, seed ...) is frozen
    # here: a later job with another worker count must not change it
    copy["algorithm"] = {k: v for k, v in camp.algorithm.items()
                         if k in ("name", "evaluations", "seed", "r", "levels", "n", "pop_size", "generations",
                                  "F", "CR", "sample_from_prior",
                                  # packet LM1
                                  "start", "mu", "fd_step", "central", "lambdas", "max_iterations", "ftol",
                                  "xtol", "weights")}
    if camp.algorithm["name"] == "lm" and camp.algorithm["start"] != "file":
        # the start travels as values (a later job must not look for another
        # campaign's solution or the user's file)
        (inp / "lm_start.json").write_text(json.dumps(
            {"parameters": {p.name: v for p, v in zip(camp.parameters, camp.lm_start)},
             "source": camp.lm_start_source}, indent=1), encoding="utf-8")
        copy["algorithm"]["start"] = "lm_start.json"
    if camp.observations != "embedded":
        shutil.copyfile(camp.observations, inp / "observations.csv")
        copy["observations"] = "observations.csv"
    from ..evaluator import file_sha256
    (inp / "source.json").write_text(json.dumps({
        "spec_file": str(spec_path.resolve()),
        "spec_sha256": sha256_of({k: v for k, v in raw.items() if k != "workers"}),
        "study_source": str(camp.study.resolve()), "study_sha256": file_sha256(camp.study),
        "observations_source": camp.observations if camp.observations == "embedded"
        else str(Path(camp.observations).resolve()),
        "prepared": datetime.now().isoformat(timespec="seconds")}, indent=1), encoding="utf-8")
    stored.write_text(json.dumps(copy, indent=1), encoding="utf-8")
    return copy


def run(spec_path: Path, out: Path, *, workers: Optional[int] = None, db: Optional[Path] = None,
        deadline: Optional[Deadline] = None, log=_log) -> int:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    job = {"job_id": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(),
           "started": datetime.now().isoformat(timespec="seconds"), "cpus": _cpus()}
    t0 = time.time()
    deadline = deadline or Deadline(None, log=log)
    code, message, runner = EXIT_FAILED, "", None

    def finish(code_: int, msg: str) -> int:
        n = 0
        if (out / "evaluations.jsonl").exists():
            n = sum(1 for _ in open(out / "evaluations.jsonl", encoding="utf-8"))
        rec = {**job, "ended": datetime.now().isoformat(timespec="seconds"),
               "wall_seconds": round(time.time() - t0, 1), "exit": code_, "message": msg,
               "evaluations_total": n, "generation_durations": [round(d, 1) for d in deadline.durations]}
        with open(out / "jobs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"exit {code_}: {msg}")
        return code_

    if (out / "DONE.json").exists():
        return finish(EXIT_DONE, "already done (DONE.json)")
    try:
        raw = prepare(Path(spec_path), out, workers)
        inp = out / "input"
        camp = check(raw, base_dir=inp, max_workers=max(MAX_WORKERS, int(raw.get("workers", 0) or 0)))
    except SpecError as exc:
        return finish(EXIT_SPEC, "; ".join(exc.problems))
    cid = out.name
    runner = engine.Runner(camp, out, campaign_id=cid, user=getpass.getuser(),
                           db_path=Path(db) if db else out / "evaldb.sqlite",
                           should_stop=deadline.should_stop, may_start_generation=deadline.may_start, log=log,
                           study_name=Path(json.loads((inp / "source.json").read_text())["study_source"]).name)
    log(f"{cid}: {camp.algorithm['name']}, {camp.evaluations_planned()} evaluations planned, "
        f"{runner.workers} workers, time left {deadline.left() if deadline.end else 'unlimited'}")
    try:
        result = runner.run()
        code, message = EXIT_DONE, f"{result['evaluations']} evaluations"
        (out / "DONE.json").write_text(json.dumps({"campaign": cid, "ended": datetime.now().isoformat(
            timespec="seconds"), "evaluations": result["evaluations"]}, indent=1), encoding="utf-8")
    except engine.Paused as exc:
        code, message = EXIT_RESUME, f"{exc} ({deadline.stopped_for})"
    except engine.Cancelled:
        code, message = EXIT_RESUME, f"stopped inside a generation ({deadline.stopped_for}); finished runs kept"
    except engine.CampaignRefused as exc:
        code, message = EXIT_REFUSED, str(exc)
        (out / "STATUS.txt").write_text(f"refused: {exc}\n", encoding="utf-8")
    except Exception as exc:
        code, message = EXIT_FAILED, f"{type(exc).__name__}: {exc}"
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        if runner is not None and runner.db is not None:
            try:
                runner.db.close()
            except Exception:
                pass
    return finish(code, message)


def deadline_from_args(args, log=_log) -> Deadline:
    if args.time_left == "auto":
        left = slurm_time_left()
    elif args.time_left in ("", "none"):
        left = None
    else:
        left = float(args.time_left)
    d = Deadline.from_time_left(left, margin=args.margin, factor=args.factor, hard_margin=args.hard_margin, log=log)
    d.install_signal_handlers()
    return d


def add_deadline_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--time-left", default="auto",
                    help="seconds this job may run, 'auto' (Slurm's squeue %%L; unlimited outside Slurm) or 'none'")
    ap.add_argument("--margin", type=float, default=300.0, help="seconds kept free at the end of a job")
    ap.add_argument("--factor", type=float, default=1.3, help="a generation is budgeted at factor x the longest "
                                                               "of the last three")
    ap.add_argument("--hard-margin", type=float, default=60.0, help="stop the workers when fewer seconds are left")


def console_main(argv=None) -> int:
    """The ``aquatox-py-calibrate`` console script (packet P2 addendum 5: its ``--help`` names the
    command, not ``python -m``)."""
    return main(argv, prog="aquatox-py-calibrate")


def main(argv=None, prog: str = "python -m aquatox.calibration.batch") -> int:
    ap = argparse.ArgumentParser(prog=prog, description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate a spec for a batch run")
    c.add_argument("spec")
    c.add_argument("--workers", type=int)
    r = sub.add_parser("run", help="run or resume a campaign in --out")
    r.add_argument("spec")
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int)
    r.add_argument("--db", help="evaluation database (default OUT/evaldb.sqlite)")
    add_deadline_args(r)
    args = ap.parse_args(argv)
    if args.cmd == "check":
        raw = load(args.spec)
        if args.workers:
            raw["workers"] = args.workers
        try:
            camp = check(raw, base_dir=Path(args.spec).parent,
                         max_workers=max(MAX_WORKERS, int(raw.get("workers", 0) or 0)))
        except SpecError as exc:
            print("\n".join(exc.problems), file=sys.stderr)
            return EXIT_SPEC
        a = camp.algorithm
        print(f"ok: {a['name']}, {camp.evaluations_planned()} evaluations, {camp.workers} workers"
              + (f", pop {a['pop_size']} x {a['generations']} generations" if "pop_size" in a else ""))
        for w in camp.warnings:
            print(f"warning: {w}")
        return 0
    return run(Path(args.spec), Path(args.out), workers=args.workers, db=Path(args.db) if args.db else None,
               deadline=deadline_from_args(args))


if __name__ == "__main__":
    sys.exit(main())
