"""SQLite job store. Evidence is append-only: versions and revisions are never updated
in place; a new revision supersedes the previous one (spec P4)."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, tenant TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL,
  idempotency_key TEXT, spec_json TEXT NOT NULL, state TEXT NOT NULL, stages_json TEXT NOT NULL,
  error TEXT, UNIQUE(tenant, idempotency_key));
CREATE TABLE IF NOT EXISTS job_chips (
  job_id TEXT NOT NULL, chip_ref TEXT NOT NULL, sha TEXT NOT NULL, aoi_fraction REAL NOT NULL,
  accepted_version_id TEXT, PRIMARY KEY(job_id, chip_ref));
CREATE TABLE IF NOT EXISTS versions (
  id TEXT PRIMARY KEY, job_id TEXT NOT NULL, chip_ref TEXT NOT NULL, source TEXT NOT NULL,
  variant TEXT, run_id TEXT, created_at REAL NOT NULL, record_path TEXT NOT NULL,
  provenance_json TEXT NOT NULL, result_json TEXT);
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, job_id TEXT NOT NULL, tenant TEXT NOT NULL, kind TEXT NOT NULL,
  created_at REAL NOT NULL, updated_at REAL NOT NULL, state TEXT NOT NULL,
  stages_json TEXT NOT NULL, spec_json TEXT NOT NULL, error TEXT);
CREATE TABLE IF NOT EXISTS revisions (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL, created_at REAL NOT NULL,
  reason TEXT NOT NULL, summary_json TEXT NOT NULL, manifest_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, tenant TEXT, action TEXT NOT NULL,
  target TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS events (
  job_id TEXT NOT NULL, seq INTEGER NOT NULL, ts REAL NOT NULL, kind TEXT NOT NULL, title TEXT NOT NULL,
  body_json TEXT, PRIMARY KEY(job_id, seq));
CREATE INDEX IF NOT EXISTS ix_jobs_tenant ON jobs(tenant, created_at);
CREATE INDEX IF NOT EXISTS ix_jobs_state ON jobs(state, created_at);
CREATE INDEX IF NOT EXISTS ix_versions_job ON versions(job_id, chip_ref);
CREATE INDEX IF NOT EXISTS ix_runs_job ON runs(job_id);
CREATE INDEX IF NOT EXISTS ix_revisions_job ON revisions(job_id);
"""
# A project in one of these states has a worker executing it; deleting it then would race the worker.
BUSY_STATES = ("running", "planning_running")

JOB_STAGES = [
    ("submitted", "Project submitted"),
    ("coverage", "Imagery coverage check"),
    ("subnet", "SN498 crown labelling"),
    ("validation", "Validation against independent reference"),
    ("measurement", "Scientific measurement"),
    ("packaging", "Evidence package"),
]
# Contracts start with a description; the agent plans, the developer confirms, then the pipeline runs.
CONTRACT_STAGES = [
    ("submitted", "Contract submitted"),
    ("agent", "Contract agent planning"),
    ("confirmation", "Developer confirms area and scope"),
    ("acquisition", "High-resolution imagery acquisition"),
    ("coverage", "Imagery coverage check"),
    ("staging", "Imagery staged to subnet storage"),
    ("subnet", "SN498 crown labelling"),
    ("validation", "Validation against independent reference"),
    ("measurement", "Scientific measurement"),
    ("packaging", "Evidence package"),
]
# A job's pipeline state machine. 'planning' and 'awaiting_confirmation' exist only for contracts.
JOB_STATES = ("planning", "awaiting_confirmation", "queued", "running", "complete", "failed", "insufficient_evidence", "cancelled")
RUN_STAGES = [
    ("queued", "Relabel request queued"),
    ("inference", "Reference miners labelling"),
    ("validation", "Validation against independent reference"),
    ("measurement", "Scientific measurement"),
]


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


def initial_stages(spec: list[tuple[str, str]]) -> list[dict]:
    return [{"key": k, "label": label, "status": "pending", "started_at": None, "finished_at": None, "detail": None}
            for k, label in spec]


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self.conn() as c:
            c.executescript(SCHEMA)
        # Project data is per-tenant and private: only the service account may read the database and job files.
        for f in (path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
            if f.exists():
                f.chmod(0o600)
        path.parent.chmod(0o700)

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            c = sqlite3.connect(self.path, timeout=30)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")   # durable across process crashes in WAL mode
            c.execute("PRAGMA secure_delete=ON")     # deleted project rows are overwritten, not left in free pages
            c.execute("PRAGMA trusted_schema=OFF")
            try:
                yield c
                c.commit()
            finally:
                c.close()

    def audit(self, tenant: Optional[str], action: str, target: str, detail: Any = None) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO audit(ts, tenant, action, target, detail) VALUES (?,?,?,?,?)",
                      (time.time(), tenant, action, target, json.dumps(detail) if detail is not None else None))

    # ---------------------------------------------------------------- jobs
    def create_job(self, tenant: str, spec: dict, idem: Optional[str], *, state: str = "queued",
                   stages: Optional[list[tuple[str, str]]] = None) -> tuple[dict, bool]:
        with self.conn() as c:
            if idem:
                row = c.execute("SELECT * FROM jobs WHERE tenant=? AND idempotency_key=?", (tenant, idem)).fetchone()
                if row:
                    return self._job(row), False
            jid, now = new_id("job"), time.time()
            c.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?)",
                      (jid, tenant, now, now, idem, json.dumps(spec), state, json.dumps(initial_stages(stages or JOB_STAGES)), None))
            return self._job(c.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()), True

    def delete_job(self, jid: str, tenant: str) -> bool:
        """Delete a tenant's project and all its rows in one transaction. False if it is executing right now.

        Runs under the store lock, so a worker cannot claim the job between the state check and the delete.
        """
        with self.conn() as c:
            row = c.execute("SELECT state FROM jobs WHERE id=? AND tenant=?", (jid, tenant)).fetchone()
            if not row:
                return True
            busy_run = c.execute("SELECT 1 FROM runs WHERE job_id=? AND state='running' LIMIT 1", (jid,)).fetchone()
            if row["state"] in BUSY_STATES or busy_run:
                return False
            for table in ("events", "versions", "job_chips", "runs", "revisions"):
                c.execute(f"DELETE FROM {table} WHERE job_id=?", (jid,))
            c.execute("DELETE FROM jobs WHERE id=? AND tenant=?", (jid, tenant))
            return True

    def find_by_idempotency(self, tenant: str, idem: str) -> Optional[dict]:
        with self.conn() as c:
            row = c.execute("SELECT * FROM jobs WHERE tenant=? AND idempotency_key=?", (tenant, idem)).fetchone()
            return self._job(row) if row else None

    @staticmethod
    def _job(row: sqlite3.Row) -> dict:
        return {"id": row["id"], "tenant": row["tenant"], "created_at": row["created_at"], "updated_at": row["updated_at"],
                "spec": json.loads(row["spec_json"]), "state": row["state"], "stages": json.loads(row["stages_json"]),
                "error": row["error"]}

    def get_job(self, jid: str) -> Optional[dict]:
        with self.conn() as c:
            row = c.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
            return self._job(row) if row else None

    def list_jobs(self, tenant: str) -> list[dict]:
        with self.conn() as c:
            return [self._job(r) for r in c.execute("SELECT * FROM jobs WHERE tenant=? ORDER BY created_at DESC", (tenant,))]

    def next_queued_job(self) -> Optional[dict]:
        return self._claim("queued", "running")

    def next_planning_job(self) -> Optional[dict]:
        """Contracts waiting for the agent. Claimed by moving to 'planning_running'."""
        return self._claim("planning", "planning_running")

    def _claim(self, from_state: str, to_state: str) -> Optional[dict]:
        with self.conn() as c:
            row = c.execute("SELECT * FROM jobs WHERE state=? ORDER BY created_at LIMIT 1", (from_state,)).fetchone()
            if not row:
                return None
            c.execute("UPDATE jobs SET state=?, updated_at=? WHERE id=? AND state=?", (to_state, time.time(), row["id"], from_state))
            return self._job(c.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone())

    def set_job(self, jid: str, *, state: Optional[str] = None, stages: Optional[list] = None, error: Optional[str] = None,
                spec: Optional[dict] = None, expect_state: Optional[str] = None) -> bool:
        """Update a job. With ``expect_state`` the update is a compare-and-set (returns False if the state moved)."""
        with self.conn() as c:
            cur = c.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
            if expect_state is not None and cur["state"] != expect_state:
                return False
            c.execute("UPDATE jobs SET state=?, stages_json=?, error=?, spec_json=?, updated_at=? WHERE id=?",
                      (state or cur["state"], json.dumps(stages) if stages is not None else cur["stages_json"],
                       error if error is not None else cur["error"],
                       json.dumps(spec) if spec is not None else cur["spec_json"], time.time(), jid))
            return True

    # ---------------------------------------------------------------- activity thread
    def add_event(self, jid: str, kind: str, title: str, body: Any = None) -> int:
        with self.conn() as c:
            seq = (c.execute("SELECT COALESCE(MAX(seq), 0) FROM events WHERE job_id=?", (jid,)).fetchone()[0]) + 1
            c.execute("INSERT INTO events VALUES (?,?,?,?,?,?)",
                      (jid, seq, time.time(), kind, title[:300], json.dumps(body) if body is not None else None))
            return seq

    def events(self, jid: str, after: int = 0, limit: int = 500) -> list[dict]:
        with self.conn() as c:
            return [{"seq": r["seq"], "ts": r["ts"], "kind": r["kind"], "title": r["title"],
                     "body": json.loads(r["body_json"]) if r["body_json"] else None}
                    for r in c.execute("SELECT * FROM events WHERE job_id=? AND seq>? ORDER BY seq LIMIT ?", (jid, after, limit))]

    def count_jobs_since(self, tenant: Optional[str], since: float, entry: str) -> int:
        """Jobs created since ``since`` with this entry point; ``tenant=None`` counts across all tenants."""
        with self.conn() as c:
            if tenant is None:
                rows = c.execute("SELECT spec_json FROM jobs WHERE created_at>=?", (since,)).fetchall()
            else:
                rows = c.execute("SELECT spec_json FROM jobs WHERE tenant=? AND created_at>=?", (tenant, since)).fetchall()
            return sum(1 for r in rows if json.loads(r["spec_json"]).get("entry") == entry)

    def requeue_interrupted(self) -> int:
        """Jobs/runs left 'running' by a crash are re-queued; their stages restart (idempotent work)."""
        with self.conn() as c:
            n = c.execute("UPDATE jobs SET state='queued' WHERE state='running'").rowcount
            n += c.execute("UPDATE jobs SET state='planning' WHERE state='planning_running'").rowcount
            n += c.execute("UPDATE runs SET state='queued' WHERE state='running'").rowcount
            return n

    # ---------------------------------------------------------------- chips & versions
    def add_job_chip(self, jid: str, ref: str, sha: str, frac: float) -> None:
        with self.conn() as c:
            c.execute("INSERT OR IGNORE INTO job_chips VALUES (?,?,?,?,NULL)", (jid, ref, sha, frac))

    def job_chips(self, jid: str) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM job_chips WHERE job_id=? ORDER BY chip_ref", (jid,))]

    def accept_version(self, jid: str, ref: str, vid: str) -> None:
        with self.conn() as c:
            c.execute("UPDATE job_chips SET accepted_version_id=? WHERE job_id=? AND chip_ref=?", (vid, jid, ref))

    def add_version(self, jid: str, ref: str, source: str, variant: Optional[str], run_id: Optional[str],
                    record_path: str, provenance: dict) -> str:
        vid = new_id("ver")
        with self.conn() as c:
            c.execute("INSERT INTO versions VALUES (?,?,?,?,?,?,?,?,?,NULL)",
                      (vid, jid, ref, source, variant, run_id, time.time(), record_path, json.dumps(provenance)))
        return vid

    def set_version_result(self, vid: str, result: dict) -> None:
        with self.conn() as c:
            # result is written once; a version is immutable after measurement
            c.execute("UPDATE versions SET result_json=? WHERE id=? AND result_json IS NULL", (json.dumps(result), vid))

    def versions(self, jid: str, ref: Optional[str] = None) -> list[dict]:
        q, a = ("SELECT * FROM versions WHERE job_id=? AND chip_ref=? ORDER BY created_at", (jid, ref)) if ref else \
               ("SELECT * FROM versions WHERE job_id=? ORDER BY created_at", (jid,))
        with self.conn() as c:
            out = []
            for r in c.execute(q, a):
                d = dict(r)
                d["provenance"] = json.loads(d.pop("provenance_json"))
                d["result"] = json.loads(d.pop("result_json")) if d["result_json"] else None
                out.append(d)
            return out

    def get_version(self, vid: str) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM versions WHERE id=?", (vid,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["provenance"] = json.loads(d.pop("provenance_json"))
        d["result"] = json.loads(d.pop("result_json")) if d["result_json"] else None
        return d

    # ---------------------------------------------------------------- relabel runs
    def create_run(self, jid: str, tenant: str, spec: dict) -> dict:
        rid, now = new_id("run"), time.time()
        with self.conn() as c:
            c.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,NULL)",
                      (rid, jid, tenant, "relabel", now, now, "queued", json.dumps(initial_stages(RUN_STAGES)), json.dumps(spec)))
        return self.get_run(rid)

    def get_run(self, rid: str) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
        if not r:
            return None
        return {"id": r["id"], "job_id": r["job_id"], "tenant": r["tenant"], "created_at": r["created_at"],
                "updated_at": r["updated_at"], "state": r["state"], "stages": json.loads(r["stages_json"]),
                "spec": json.loads(r["spec_json"]), "error": r["error"]}

    def runs(self, jid: str) -> list[dict]:
        with self.conn() as c:
            ids = [r["id"] for r in c.execute("SELECT id FROM runs WHERE job_id=? ORDER BY created_at DESC", (jid,))]
        return [self.get_run(i) for i in ids]

    def next_queued_run(self) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT id FROM runs WHERE state='queued' ORDER BY created_at LIMIT 1").fetchone()
            if not r:
                return None
            c.execute("UPDATE runs SET state='running', updated_at=? WHERE id=?", (time.time(), r["id"]))
        return self.get_run(r["id"])

    def set_run(self, rid: str, *, state: Optional[str] = None, stages: Optional[list] = None, error: Optional[str] = None) -> None:
        with self.conn() as c:
            cur = c.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
            c.execute("UPDATE runs SET state=?, stages_json=?, error=?, updated_at=? WHERE id=?",
                      (state or cur["state"], json.dumps(stages) if stages is not None else cur["stages_json"],
                       error if error is not None else cur["error"], time.time(), rid))

    # ---------------------------------------------------------------- revisions
    def add_revision(self, jid: str, reason: str, summary: dict, manifest: dict) -> int:
        with self.conn() as c:
            cur = c.execute("INSERT INTO revisions(job_id, created_at, reason, summary_json, manifest_json) VALUES (?,?,?,?,?)",
                            (jid, time.time(), reason, json.dumps(summary), json.dumps(manifest)))
            return int(cur.lastrowid)

    def revisions(self, jid: str) -> list[dict]:
        with self.conn() as c:
            # "revision" is the per-job number (1, 2, ...) used for evidence-pack directories;
            # "seq" is the global insertion order and must not be used to address packs.
            return [{"revision": i, "seq": r["seq"], "created_at": r["created_at"], "reason": r["reason"],
                     "summary": json.loads(r["summary_json"]), "manifest": json.loads(r["manifest_json"])}
                    for i, r in enumerate(c.execute("SELECT * FROM revisions WHERE job_id=? ORDER BY seq", (jid,)), start=1)]
