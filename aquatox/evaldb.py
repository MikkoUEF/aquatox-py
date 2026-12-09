# aquatox/evaldb.py
# This file is part of aquatox-py, licensed under the Common Public License 1.0 (see LICENSE and NOTICE).
# Copyright (c) 2026 University of Eastern Finland and contributors.
"""Packet CAL1.4a: one queryable store for every model run of every
calibration (DE, NSGA-II, LHS, Morris, ...), so no run is thrown away and the
rows can later train surrogate models (CAL2).

    db = EvalDB("evaldb/my_lake.sqlite")
    cid = db.campaign(packet="CAL1", algorithm="de", settings={...}, seed=1, ...)
    db.add_evaluations(cid, rows)            # one transaction per generation
    db.best(cid, "i_f")                      # (evaluation id, value)
    db.frame(cid)                            # pandas DataFrame, one row per run

    python -m aquatox.evaldb summary DB
    python -m aquatox.evaldb import-cal13 DB DIR [DIR ...]

SQLite (stdlib), WAL mode, one file per campaign family. One writer: the
process that owns the worker pool writes, batched per generation; readers
may run alongside. Long tables (``param_value``, ``metric``, ``budget``)
key on integer ids from ``name`` (each parameter, metric or budget term
name stored once), WITHOUT ROWID, so a row costs a few tens of bytes.

**Status** of an evaluation: ``ok``; ``crash`` (the run raised);
``timeout``; ``invalid_input`` (a vector the model cannot take: some
TOpt >= that organism's TMax, CLAUDE.md 5.105 -- run and crashed in
CAL1.3, rejected before running since); ``infeasible`` (outside a hard
bound, never run). **Viability** is a metric, not a status: ``collapsed``
= 1 when the surface chl-a model mean on the observation days is below
1 ug/L. Collapsed and invalid rows are
kept: they are training data for a feasibility classifier.

**Budgets** (``budget`` table) are the port's closed N and P budget
(``aquatox.budget``, R1.6) over the run window, kg: per nutrient load,
losses, created (clamp), change, residual, ``mb_drift`` = residual / load
(the port's equivalent of Windows' P/N MB Test drift; the port does not
write those columns), ``retention`` = 1 - washout / load, the washout,
fishing, emergence, burial and denitrification sums, and every named term
as ``<nut>:term:<name>``.

**Series** (optional, ``series`` table): the run's daily target series,
zlib-compressed JSON, so a new objective can be scored later without
rerunning.

**Ontology** (CAL1-close C4): ``parameter.aqo_iri`` is the AQO parameter
of the row's port key, ``name.aqo_iri`` the AQO calibration target of a
``<selection>:<target>:<stat>`` metric (``aqo_build.target_mappings()``),
and every campaign's settings carry ``ontology`` (IRI, versionInfo, SHA-256
of the Turtle files). All read from ``ontology/aqo_index.json``, which
``ontology/aqo_build.py`` writes, so nothing here imports rdflib.
``link-ontology DB`` fills the rows written before (and older campaigns).
A campaign is matched on its settings without ``ontology``, so a run
resumes into its campaign whatever the ontology version.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sqlite3
import sys
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

DEFAULT_DIR = Path("evaldb")
ONTOLOGY_INDEX = Path(__file__).resolve().parents[1] / "ontology" / "aqo_index.json"

STATUSES = ("ok", "crash", "timeout", "invalid_input", "infeasible")

SCHEMA = """
CREATE TABLE IF NOT EXISTS campaign (
    id INTEGER PRIMARY KEY, packet TEXT, algorithm TEXT, label TEXT,
    settings TEXT, seed INTEGER, started TEXT, code_commit TEXT,
    code_version TEXT, host TEXT, workers INTEGER, source TEXT
);
CREATE TABLE IF NOT EXISTS study (
    id INTEGER PRIMARY KEY, file TEXT, sha256 TEXT, model_mode TEXT,
    window_start TEXT, window_end TEXT, step TEXT,
    UNIQUE (sha256, model_mode, window_start, window_end, step)
);
CREATE TABLE IF NOT EXISTS obsset (
    id INTEGER PRIMARY KEY, file TEXT, sha256 TEXT, selection TEXT, norm TEXT,
    UNIQUE (sha256, selection, norm)
);
CREATE TABLE IF NOT EXISTS name (
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, aqo_iri TEXT,
    UNIQUE (kind, name)
);
CREATE TABLE IF NOT EXISTS parameter (
    campaign INTEGER NOT NULL REFERENCES campaign(id), key_id INTEGER NOT NULL REFERENCES name(id),
    position INTEGER, unit TEXT, baseline REAL, hard_min REAL, soft_min REAL,
    soft_max REAL, hard_max REAL, source TEXT, aqo_iri TEXT,
    PRIMARY KEY (campaign, key_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS evaluation (
    id INTEGER PRIMARY KEY, campaign INTEGER NOT NULL REFERENCES campaign(id),
    study INTEGER REFERENCES study(id), obsset INTEGER REFERENCES obsset(id),
    generation INTEGER, idx INTEGER, status TEXT NOT NULL, error TEXT,
    seconds REAL, cache_hit INTEGER, created TEXT,
    UNIQUE (campaign, generation, idx)
);
CREATE TABLE IF NOT EXISTS param_value (
    evaluation INTEGER NOT NULL, key_id INTEGER NOT NULL, value REAL,
    PRIMARY KEY (evaluation, key_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS metric (
    evaluation INTEGER NOT NULL, name_id INTEGER NOT NULL, value REAL,
    PRIMARY KEY (evaluation, name_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS budget (
    evaluation INTEGER NOT NULL, name_id INTEGER NOT NULL, value REAL,
    PRIMARY KEY (evaluation, name_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS series (
    evaluation INTEGER PRIMARY KEY, data BLOB
);
CREATE INDEX IF NOT EXISTS evaluation_campaign ON evaluation (campaign, status);
CREATE INDEX IF NOT EXISTS metric_name ON metric (name_id, value);
"""


def _finite(v) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None if v is None else float(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


#: columns added after the first schema: (table, column, type)
_ADDED_COLUMNS = (("name", "aqo_iri", "TEXT"), ("parameter", "aqo_iri", "TEXT"))


def load_ontology_index(path: str | Path = ONTOLOGY_INDEX) -> Optional[dict]:
    """``ontology/aqo_index.json`` (written by ``aqo_build.py``), or None."""
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def metric_target_iri(name: str, index: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The AQO target IRI of a ``<selection>:<target>:<stat>`` metric."""
    parts = name.split(":")
    if index is None or len(parts) != 3:
        return None
    t = (index.get("targets") or {}).get(parts[1])
    return t["iri"] if t else None


def _identity(settings: Mapping[str, Any]) -> str:
    """A campaign's settings as matched on resume: without ``ontology``."""
    return json.dumps({k: v for k, v in settings.items() if k != "ontology"}, sort_keys=True)


class EvalDB:
    """One SQLite file. Not shared between processes for writing."""

    def __init__(self, path: str | Path, ontology: Optional[str | Path] = ONTOLOGY_INDEX):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(self.path), timeout=60)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("PRAGMA synchronous=NORMAL")
        self.con.execute("PRAGMA foreign_keys=ON")
        self.con.executescript(SCHEMA)
        for table, col, typ in _ADDED_COLUMNS:
            if col not in {r[1] for r in self.con.execute(f"PRAGMA table_info({table})")}:
                with self.con:
                    self.con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
        #: the AQO lookup tables (None: no ontology index, nothing linked)
        self.ontology = load_ontology_index(ontology) if ontology else None
        self._names: Dict[Tuple[str, str], int] = {
            (k, n): i for i, k, n in self.con.execute("SELECT id, kind, name FROM name")}

    def close(self) -> None:
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- ids ---------------------------------------------------------------
    def name_id(self, kind: str, name: str) -> int:
        key = (kind, name)
        i = self._names.get(key)
        if i is None:
            iri = metric_target_iri(name, self.ontology) if kind == "metric" else None
            self.con.execute("INSERT OR IGNORE INTO name (kind, name, aqo_iri) VALUES (?, ?, ?)", key + (iri,))
            i = self.con.execute("SELECT id FROM name WHERE kind = ? AND name = ?", key).fetchone()[0]
            self._names[key] = i
        return i

    def campaign(self, *, packet: str, algorithm: str, settings: Mapping[str, Any], seed: Optional[int],
                 code_commit: str = "", code_version: str = "", workers: Optional[int] = None,
                 label: str = "", started: Optional[str] = None, host: Optional[str] = None,
                 source: str = "") -> int:
        """A new campaign, or the existing one with the same label, packet,
        algorithm and settings (so a resumed run writes on). A new one
        records the ontology version in its settings; matching ignores it."""
        want = _identity(settings)
        for cid, stored in self.con.execute(
                "SELECT id, settings FROM campaign WHERE packet = ? AND algorithm = ? AND label = ? ORDER BY id",
                (packet, algorithm, label)):
            if _identity(json.loads(stored)) == want:
                return cid
        if self.ontology is not None and "ontology" not in settings:
            settings = {**settings, "ontology": self.ontology["ontology"]}
        s = json.dumps(settings, sort_keys=True)
        with self.con:
            cur = self.con.execute(
                "INSERT INTO campaign (packet, algorithm, label, settings, seed, started, code_commit, "
                "code_version, host, workers, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (packet, algorithm, label, s, seed, started or _now(), code_commit, code_version,
                 host or socket.gethostname(), workers, source))
        return cur.lastrowid

    def study(self, *, file: str, sha256: str, model_mode: str = "aquatox", window=None,
              step: str = "file") -> int:
        ws, we = (str(window[0]), str(window[1])) if window else ("", "")
        key = (sha256, model_mode, ws, we, step)
        with self.con:
            self.con.execute("INSERT OR IGNORE INTO study (file, sha256, model_mode, window_start, window_end, "
                             "step) VALUES (?, ?, ?, ?, ?, ?)", (file,) + key)
        return self.con.execute("SELECT id FROM study WHERE sha256 = ? AND model_mode = ? AND window_start = ? "
                                "AND window_end = ? AND step = ?", key).fetchone()[0]

    def obsset(self, *, file: str, sha256: str, selection: str, norm: str) -> int:
        with self.con:
            self.con.execute("INSERT OR IGNORE INTO obsset (file, sha256, selection, norm) VALUES (?, ?, ?, ?)",
                             (file, sha256, selection, norm))
        return self.con.execute("SELECT id FROM obsset WHERE sha256 = ? AND selection = ? AND norm = ?",
                                (sha256, selection, norm)).fetchone()[0]

    def parameters(self, campaign: int, params: Sequence[Mapping[str, Any]]) -> None:
        """``params``: dicts with key and optionally unit, baseline, the four
        bounds and source, in vector order; ``aqo_iri`` from the ontology
        index by port key."""
        iris = (self.ontology or {}).get("parameters") or {}
        with self.con:
            for pos, p in enumerate(params):
                self.con.execute(
                    "INSERT OR REPLACE INTO parameter (campaign, key_id, position, unit, baseline, hard_min, "
                    "soft_min, soft_max, hard_max, source, aqo_iri) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (campaign, self.name_id("param", p["key"]), pos, p.get("unit", ""),
                     _finite(p.get("baseline")), _finite(p.get("hard_min")), _finite(p.get("soft_min")),
                     _finite(p.get("soft_max")), _finite(p.get("hard_max")), p.get("source", ""),
                     iris.get(p["key"])))

    def link_ontology(self) -> dict:
        """Fill ``aqo_iri`` on every parameter and metric name and add the
        ontology version to campaigns that have none (rows written before
        C4). Returns counts; a port key the ontology does not know is
        listed, not guessed."""
        if self.ontology is None:
            raise ValueError("no ontology index (run ontology/aqo_build.py)")
        iris = self.ontology.get("parameters") or {}
        out = {"parameters": 0, "unknown_keys": [], "metric_names": 0, "campaigns": 0}
        with self.con:
            for cid, key in self.con.execute(
                    "SELECT p.campaign, n.name FROM parameter p JOIN name n ON n.id = p.key_id").fetchall():
                iri = iris.get(key)
                if iri is None:
                    out["unknown_keys"].append(key)
                    continue
                self.con.execute("UPDATE parameter SET aqo_iri = ? WHERE campaign = ? AND key_id = ?",
                                 (iri, cid, self._names[("param", key)]))
                out["parameters"] += 1
            for nid, name in self.con.execute("SELECT id, name FROM name WHERE kind = 'metric'").fetchall():
                iri = metric_target_iri(name, self.ontology)
                if iri is not None:
                    self.con.execute("UPDATE name SET aqo_iri = ? WHERE id = ?", (iri, nid))
                    out["metric_names"] += 1
            for cid, stored in self.con.execute("SELECT id, settings FROM campaign").fetchall():
                st = json.loads(stored)
                if "ontology" not in st:
                    st["ontology"] = self.ontology["ontology"]
                    self.con.execute("UPDATE campaign SET settings = ? WHERE id = ?",
                                     (json.dumps(st, sort_keys=True), cid))
                    out["campaigns"] += 1
        out["unknown_keys"] = sorted(set(out["unknown_keys"]))
        return out

    def keys(self, campaign: int) -> List[str]:
        return [r[0] for r in self.con.execute(
            "SELECT n.name FROM parameter p JOIN name n ON n.id = p.key_id WHERE p.campaign = ? "
            "ORDER BY p.position", (campaign,))]

    # -- rows --------------------------------------------------------------
    def add_evaluations(self, campaign: int, rows: Iterable[Mapping[str, Any]], *,
                        study: Optional[int] = None, obsset: Optional[int] = None) -> int:
        """Write a batch in one transaction. Each row: generation, index,
        status, and optionally error, seconds, cache_hit, created, params
        (key -> value), metrics, budget (name -> value), series (any
        JSON-able, stored compressed). A row already there (same campaign,
        generation, index: a resumed generation) is left as it is.
        Returns the number written."""
        n = 0
        with self.con:
            for r in rows:
                status = r["status"]
                if status not in STATUSES:
                    raise ValueError(f"status {status!r} is not one of {STATUSES}")
                cur = self.con.execute(
                    "INSERT OR IGNORE INTO evaluation (campaign, study, obsset, generation, idx, status, error, "
                    "seconds, cache_hit, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (campaign, r.get("study", study), r.get("obsset", obsset), r.get("generation"),
                     r.get("index"), status, r.get("error", "") or "", _finite(r.get("seconds")),
                     int(bool(r.get("cache_hit"))), r.get("created") or _now()))
                if not cur.rowcount:
                    continue
                eid = cur.lastrowid
                n += 1
                for table, kind, col in (("param_value", "param", "params"), ("metric", "metric", "metrics"),
                                         ("budget", "budget", "budget")):
                    vals = r.get(col) or {}
                    if vals:
                        self.con.executemany(
                            f"INSERT INTO {table} VALUES (?, ?, ?)",
                            [(eid, self.name_id(kind, k), _finite(v)) for k, v in vals.items()])
                if r.get("series") is not None:
                    self.con.execute("INSERT INTO series VALUES (?, ?)",
                                     (eid, zlib.compress(json.dumps(r["series"], default=str).encode(), 6)))
        return n

    def discard_after(self, campaign: int, generation: int) -> int:
        """Delete the campaign's rows of generations after ``generation``
        (with their params, metrics, budget and series). A resumed run calls
        it with the last generation its checkpoint holds: rows of a
        generation that was written but not checkpointed (the job was killed
        in between, e.g. scancel during the generation: workers die and the
        rows say "crash") would otherwise stay, because ``add_evaluations``
        keeps a row already there, and the rerun's results would be lost
        (RO1, 23.11.2026: 84 crash rows in generation 66 of ro13-pyha-cal14).
        Returns the number of evaluations deleted."""
        ids = [r[0] for r in self.con.execute(
            "SELECT id FROM evaluation WHERE campaign = ? AND generation > ?", (campaign, generation))]
        if not ids:
            return 0
        with self.con:
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                q = ",".join("?" * len(chunk))
                for table in ("param_value", "metric", "budget"):
                    self.con.execute(f"DELETE FROM {table} WHERE evaluation IN ({q})", chunk)
                self.con.execute(f"DELETE FROM series WHERE evaluation IN ({q})", chunk)
                self.con.execute(f"DELETE FROM evaluation WHERE id IN ({q})", chunk)
        return len(ids)

    def series(self, evaluation: int):
        row = self.con.execute("SELECT data FROM series WHERE evaluation = ?", (evaluation,)).fetchone()
        return json.loads(zlib.decompress(row[0])) if row else None

    # -- queries -----------------------------------------------------------
    def campaigns(self) -> List[dict]:
        cols = [d[0] for d in self.con.execute("SELECT * FROM campaign LIMIT 0").description]
        return [dict(zip(cols, r)) for r in self.con.execute("SELECT * FROM campaign ORDER BY id")]

    def best(self, campaign: int, metric: str = "i_f", *, status: str = "ok",
             where: Optional[Mapping[str, float]] = None) -> Optional[Tuple[int, float]]:
        """(evaluation id, value) of the smallest ``metric`` among the
        campaign's rows with ``status``; ``where`` = {metric: value} adds
        equality filters, e.g. {"collapsed": 0}."""
        mid = self._names.get(("metric", metric))
        if mid is None:
            return None
        sql = ("SELECT e.id, m.value FROM evaluation e JOIN metric m ON m.evaluation = e.id AND m.name_id = ? "
               "WHERE e.campaign = ? AND e.status = ? AND m.value IS NOT NULL")
        args: List[Any] = [mid, campaign, status]
        for k, v in (where or {}).items():
            wid = self._names.get(("metric", k))
            if wid is None:
                return None
            sql += " AND EXISTS (SELECT 1 FROM metric w WHERE w.evaluation = e.id AND w.name_id = ? AND w.value = ?)"
            args += [wid, v]
        row = self.con.execute(sql + " ORDER BY m.value, e.id LIMIT 1", args).fetchone()
        return (row[0], row[1]) if row else None

    def evaluation(self, evaluation: int) -> dict:
        """One row with its params, metrics and budget as dicts."""
        cols = [d[0] for d in self.con.execute("SELECT * FROM evaluation LIMIT 0").description]
        out = dict(zip(cols, self.con.execute("SELECT * FROM evaluation WHERE id = ?", (evaluation,)).fetchone()))
        for table, col, idcol in (("param_value", "params", "key_id"), ("metric", "metrics", "name_id"),
                                  ("budget", "budget", "name_id")):
            out[col] = {n: v for n, v in self.con.execute(
                f"SELECT n.name, t.value FROM {table} t JOIN name n ON n.id = t.{idcol} WHERE t.evaluation = ?",
                (evaluation,))}
        return out

    def frame(self, campaign: Optional[int] = None, *, metrics: Optional[Sequence[str]] = None,
              params: bool = True, budget: bool = False, status: Optional[str] = None):
        """A pandas DataFrame, one row per evaluation: the evaluation
        columns, then the parameters (``p:<key>``), metrics (``m:<name>``;
        all, or the ``metrics`` listed) and optionally the budget
        (``b:<name>``)."""
        import pandas as pd

        where, args = [], []
        if campaign is not None:
            where.append("e.campaign = ?"); args.append(campaign)
        if status is not None:
            where.append("e.status = ?"); args.append(status)
        w = (" WHERE " + " AND ".join(where)) if where else ""
        base = pd.read_sql_query(f"SELECT e.* FROM evaluation e{w} ORDER BY e.id", self.con, params=args)
        parts = [base.set_index("id")]
        specs = []
        if params:
            specs.append(("param_value", "key_id", "p:", None))
        specs.append(("metric", "name_id", "m:", metrics))
        if budget:
            specs.append(("budget", "name_id", "b:", None))
        for table, idcol, prefix, only in specs:
            extra = ""
            eargs = list(args)
            if only:
                extra = " AND n.name IN (%s)" % ",".join("?" * len(only))
                eargs += list(only)
            long = pd.read_sql_query(
                f"SELECT t.evaluation AS id, n.name AS name, t.value AS value FROM {table} t "
                f"JOIN name n ON n.id = t.{idcol} JOIN evaluation e ON e.id = t.evaluation{w or ' WHERE 1'}{extra}",
                self.con, params=eargs)
            if len(long):
                wide = long.pivot(index="id", columns="name", values="value")
                wide.columns = [prefix + c for c in wide.columns]
                parts.append(wide)
        return pd.concat(parts, axis=1).reset_index()

    def summary(self) -> str:
        lines = [f"{self.path}  ({self.path.stat().st_size / 1e6:.1f} MB)", ""]
        lines.append("| id | packet | algorithm | label | evaluations | ok | collapsed | invalid_input | "
                     "infeasible | crash | timeout | best i_f | best i_f viable |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        cid_col = self._names.get(("metric", "collapsed"))
        for c in self.campaigns():
            counts = dict(self.con.execute("SELECT status, COUNT(*) FROM evaluation WHERE campaign = ? "
                                           "GROUP BY status", (c["id"],)))
            collapsed = 0
            if cid_col is not None:
                collapsed = self.con.execute(
                    "SELECT COUNT(*) FROM metric m JOIN evaluation e ON e.id = m.evaluation "
                    "WHERE e.campaign = ? AND m.name_id = ? AND m.value = 1", (c["id"], cid_col)).fetchone()[0]
            b = self.best(c["id"], "i_f")
            bv = self.best(c["id"], "i_f", where={"collapsed": 0})
            lines.append(
                f"| {c['id']} | {c['packet']} | {c['algorithm']} | {c['label']} | {sum(counts.values())} | "
                f"{counts.get('ok', 0)} | {collapsed} | {counts.get('invalid_input', 0)} | "
                f"{counts.get('infeasible', 0)} | {counts.get('crash', 0)} | {counts.get('timeout', 0)} | "
                f"{'—' if b is None else f'{b[1]:.5f}'} | {'—' if bv is None else f'{bv[1]:.5f}'} |")
        return "\n".join(lines)



def budget_rows(budget: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    """``aquatox.budget`` summary()["budget"] -> flat ``budget`` rows."""
    out: Dict[str, float] = {}
    for nut, b in (budget or {}).items():
        if not b:
            continue
        for k in ("load_kg", "losses_kg", "layer1_kg", "created_kg", "other_kg", "change_kg", "residual_kg",
                  "mass_start_kg", "mass_end_kg"):
            if b.get(k) is not None:
                out[f"{nut}:{k}"] = b[k]
        terms = b.get("terms_kg") or {}
        for name, v in terms.items():
            out[f"{nut}:term:{name}"] = v
        for group in ("washout", "fishing", "emergence", "burial", "denitrification"):
            out[f"{nut}:{group}_kg"] = -sum(v for k, v in terms.items() if k.startswith(group + ":"))
        load = b.get("load_kg")
        if load:
            if b.get("residual_kg") is not None:
                out[f"{nut}:mb_drift"] = b["residual_kg"] / load
            out[f"{nut}:retention"] = 1.0 - out[f"{nut}:washout_kg"] / load
    return out


def cal1_status(row: Mapping[str, Any], invalid: Optional[callable] = None) -> Tuple[str, str]:
    """(status, error) of a CAL1 jsonl row or score dict: ok / infeasible
    pass through; a failure is invalid_input when ``invalid(x)`` says so (the
    TOpt >= TMax crash), timeout when the evaluator stalled, else crash."""
    s, reason = row.get("status"), row.get("reason", "") or ""
    if s in ("ok", "infeasible", "invalid_input", "timeout", "crash"):
        return s, reason
    if invalid is not None and row.get("x") is not None and invalid(row["x"]):
        return "invalid_input", reason
    if reason.startswith("stalled"):
        return "timeout", reason
    return "crash", reason


def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def size_per_1000(db: EvalDB) -> float:
    """MB per 1000 evaluations (the whole file over all rows)."""
    n = db.con.execute("SELECT COUNT(*) FROM evaluation").fetchone()[0]
    db.con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return db.path.stat().st_size / 1e6 / n * 1000 if n else math.nan


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m aquatox.evaldb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary", help="campaigns, counts and best values")
    s.add_argument("db")
    o = sub.add_parser("link-ontology", help="fill AQO IRIs and ontology versions on existing rows (C4)")
    o.add_argument("db")
    args = ap.parse_args(argv)
    with EvalDB(args.db) as db:
        if args.cmd == "link-ontology":
            r = db.link_ontology()
            print(json.dumps(r, indent=1))
            return 0 if not r["unknown_keys"] else 1
        print(db.summary())
        print(f"\n{size_per_1000(db):.2f} MB per 1000 evaluations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
