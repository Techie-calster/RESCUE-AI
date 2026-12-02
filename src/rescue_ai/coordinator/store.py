"""
Persistence for the OperationsCenter: an append-only SQLite event log.

Why an event log (not a snapshot of every object)?
  * The system is deterministic: the same trained model, the same starting world
    and the same ordered events always produce the same plans. So storing
    "what happened" is enough to rebuild everything on restart.
  * It is also an audit trail, and it lets several server processes share one
    database: before each write a process replays any entries the others added,
    and SQLite's write lock (BEGIN IMMEDIATE) keeps writers in order.

Safety nets
  * An operation is logged only if it succeeded, in the same transaction.
  * The model and the starting world are fingerprinted. If either changed since
    the log was written, replayed plans may differ from what operators saw at the
    time; a warning is recorded (see `PersistentOperations.warnings`). The
    original plans stay available verbatim in the `plans` audit table.
  * An entry that can no longer be replayed is skipped and reported, never fatal.

Limits: SQLite suits a prototype or a single site, not a high-write or
multi-machine deployment. Replay cost grows with the log (no snapshots yet).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .agent import CoordinatorAgent
from .operations import OperationsCenter, OperationsUpdate
from .replanning import Event, event_to_dict, parse_event

log = logging.getLogger(__name__)

SCHEMA_VERSION = "1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS log (
    seq         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    kind        TEXT NOT NULL,          -- open | event | close
    incident_id TEXT,
    payload     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS plans (        -- exactly what each operation returned
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    seq         INTEGER NOT NULL,
    incident_id TEXT NOT NULL,
    revision    INTEGER NOT NULL,
    ts          TEXT NOT NULL,
    update_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS plans_incident ON plans (incident_id, revision);
"""


def default_db_path() -> str:
    """Where incidents are stored: $RESCUE_AI_DB, else <repo>/data/rescue_ai.sqlite.

    The API and the Streamlit app both use this, so they share incidents.
    """
    return os.environ.get("RESCUE_AI_DB") or str(
        Path(__file__).resolve().parents[3] / "data" / "rescue_ai.sqlite")


@dataclass(frozen=True)
class LogEntry:
    seq: int
    ts: str
    kind: str
    incident_id: Optional[str]
    payload: dict[str, Any]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class _Tx:
    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn

    def append(self, kind: str, incident_id: Optional[str], payload: dict) -> int:
        cur = self._conn.execute(
            "INSERT INTO log (ts, kind, incident_id, payload) VALUES (?, ?, ?, ?)",
            (_now(), kind, incident_id, json.dumps(payload)),
        )
        return int(cur.lastrowid)

    def save_plans(self, seq: int, updates: dict) -> None:
        for incident_id, update in updates.items():
            self._conn.execute(
                "INSERT INTO plans (seq, incident_id, revision, ts, update_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (seq, incident_id, update.revision, _now(),
                 json.dumps(update.to_dict(), default=str)),
            )


class IncidentStore:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None -> we control transactions explicitly.
        self._conn = sqlite3.connect(
            self.path, isolation_level=None, check_same_thread=False, timeout=10.0)
        self._conn.execute("PRAGMA busy_timeout = 10000")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.executescript(_SCHEMA)
        self._io = threading.RLock()
        self.set_meta_default("schema_version", SCHEMA_VERSION)

    # ------------------------------------------------------------------ meta
    def get_meta(self, key: str) -> Optional[str]:
        with self._io:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta_default(self, key: str, value: str) -> None:
        with self._io:
            self._conn.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)", (key, value))

    # ------------------------------------------------------------------- log
    def read_log_after(self, seq: int) -> list[LogEntry]:
        with self._io:
            rows = self._conn.execute(
                "SELECT seq, ts, kind, incident_id, payload FROM log "
                "WHERE seq > ? ORDER BY seq", (seq,)).fetchall()
        return [LogEntry(r[0], r[1], r[2], r[3], json.loads(r[4])) for r in rows]

    def log_length(self) -> int:
        with self._io:
            return int(self._conn.execute("SELECT COUNT(*) FROM log").fetchone()[0])

    def audit(self, incident_id: str) -> list[dict[str, Any]]:
        with self._io:
            rows = self._conn.execute(
                "SELECT seq, revision, ts, update_json FROM plans "
                "WHERE incident_id = ? ORDER BY id", (incident_id,)).fetchall()
        return [{"seq": r[0], "revision": r[1], "ts": r[2], "update": json.loads(r[3])}
                for r in rows]

    @contextmanager
    def write_transaction(self):
        """Exclusive write transaction: commits on success, rolls back on error."""
        with self._io:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield _Tx(self._conn)
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def clear(self) -> None:
        """Delete every incident and plan (demo reset). Keeps the schema.

        Other processes using the same file must be restarted afterwards: they
        have already replayed entries that no longer exist.
        """
        with self.write_transaction() as tx:
            for table in ("log", "plans"):
                tx._conn.execute(f"DELETE FROM {table}")
            tx._conn.execute("DELETE FROM sqlite_sequence")
            tx._conn.execute("DELETE FROM meta WHERE key IN "
                             "('model_fingerprint', 'world_fingerprint')")

    def close(self) -> None:
        with self._io:
            self._conn.close()


# ---------------------------------------------------------------- fingerprints
def world_fingerprint(resource_agent) -> str:
    """Id of the starting world (fleet, hospitals, roads) a log was written against."""
    edges = sorted(
        (min(u, v), max(u, v), d["distance_m"], d["travel_time_s"])
        for u, v, d in resource_agent.route_agent.road_map.edges(data=True)
    )
    blob = json.dumps({"a": resource_agent.ambulances, "h": resource_agent.hospitals,
                       "e": edges}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# ----------------------------------------------------------- persistent wrapper
class PersistentOperations:
    """An OperationsCenter whose every change survives restarts.

    Same operations as OperationsCenter (open_incident / handle_event /
    close_incident) plus read helpers. Safe to use from several threads and
    several processes sharing one database file.
    """

    def __init__(
        self,
        store: IncidentStore,
        coordinator: Optional[CoordinatorAgent] = None,
        make_center: Optional[Callable[[CoordinatorAgent], OperationsCenter]] = None,
    ):
        self.store = store
        self.coordinator = coordinator or CoordinatorAgent()
        self._make_center = make_center or (
            lambda coord: OperationsCenter(coordinator=coord))
        self._lock = threading.RLock()
        self.warnings: list[str] = []
        self.center = self._make_center(self.coordinator)
        self.applied_seq = 0
        self._check_fingerprints()
        self._replay_new()

    # ------------------------------------------------------------- fingerprints
    def _check_fingerprints(self) -> None:
        current = {
            "model_fingerprint": self.coordinator.fingerprint(),
            "world_fingerprint": world_fingerprint(self.center.resource_agent),
        }
        has_history = self.store.log_length() > 0
        for key, value in current.items():
            self.store.set_meta_default(key, value)
            stored = self.store.get_meta(key)
            if has_history and stored != value:
                what = "model" if key.startswith("model") else "starting world"
                msg = (f"The {what} differs from the one this database was written "
                       f"with ({stored} -> {value}). Replayed plans may differ from "
                       "what operators saw at the time; see the stored audit trail.")
                log.warning(msg)
                self.warnings.append(msg)

    # ------------------------------------------------------------------- replay
    def _replay_new(self) -> None:
        for entry in self.store.read_log_after(self.applied_seq):
            try:
                self._apply_entry(entry)
            except Exception as exc:                       # never fatal
                msg = f"Log entry {entry.seq} ({entry.kind}) could not be replayed: {exc}"
                log.error(msg)
                self.warnings.append(msg)
            self.applied_seq = entry.seq

    def _apply_entry(self, entry: LogEntry) -> None:
        p = entry.payload
        if entry.kind == "open":
            self.center.open_incident(
                p["model2_result"], p["node"], incident_id=p["incident_id"],
                fire_reported=p.get("fire_reported", False),
                traffic_level=p.get("traffic_level", 0.0))
        elif entry.kind == "event":
            self.center.handle_event(parse_event(p["event"]), p.get("incident_id"))
        elif entry.kind == "close":
            self.center.close_incident(p["incident_id"])
        else:
            raise ValueError(f"unknown log kind {entry.kind!r}")

    def _rebuild(self) -> None:
        """Throw away in-memory state and replay the log (after an unexpected error)."""
        self.center = self._make_center(self.coordinator)
        self.applied_seq = 0
        self._replay_new()

    # -------------------------------------------------------------------- writes
    def _write(self, kind: str, incident_id: Optional[str], build_payload,
               operation) -> OperationsUpdate:
        with self._lock:
            try:
                with self.store.write_transaction() as tx:
                    self._replay_new()               # entries written by other processes
                    payload = build_payload()
                    json.dumps(payload)              # fail early on non-JSON input
                    result = operation()             # may raise ValueError: nothing logged
                    seq = tx.append(kind, incident_id, payload)
                    tx.save_plans(seq, result.updates)
                    self.applied_seq = seq
                return result
            except (ValueError, TypeError):
                raise
            except Exception:
                self._rebuild()                      # memory may be ahead of the log
                raise

    def open_incident(
        self,
        model2_result: dict[str, Any],
        incident_node: str,
        *,
        incident_id: Optional[str] = None,
        fire_reported: bool = False,
        traffic_level: float = 0.0,
    ) -> OperationsUpdate:
        holder: dict[str, str] = {}

        def payload():
            # Chosen under the write lock, so ids are unique across processes.
            holder["id"] = incident_id or f"INC-{incident_node}-{self.applied_seq + 1}"
            return {"incident_id": holder["id"], "node": incident_node,
                    "model2_result": model2_result, "fire_reported": fire_reported,
                    "traffic_level": traffic_level}

        def operation():
            return self.center.open_incident(
                model2_result, incident_node, incident_id=holder["id"],
                fire_reported=fire_reported, traffic_level=traffic_level)

        return self._write("open", incident_id, payload, operation)

    def handle_event(self, event: Event, incident_id: Optional[str] = None) -> OperationsUpdate:
        return self._write(
            "event", incident_id,
            lambda: {"event": event_to_dict(event), "incident_id": incident_id},
            lambda: self.center.handle_event(event, incident_id))

    def close_incident(self, incident_id: str) -> OperationsUpdate:
        return self._write(
            "close", incident_id, lambda: {"incident_id": incident_id},
            lambda: self.center.close_incident(incident_id))

    def reset(self) -> None:
        """Forget every incident (demo reset) and start from the pristine world."""
        with self._lock:
            self.store.clear()
            self.warnings = []
            self.center = self._make_center(self.coordinator)
            self.applied_seq = 0
            self._check_fingerprints()

    # --------------------------------------------------------------------- reads
    def sync(self) -> None:
        """Pick up changes made by other processes."""
        with self._lock:
            self._replay_new()

    def get(self, incident_id: str):
        with self._lock:
            self._replay_new()
            return self.center.get(incident_id)

    def incident_ids(self, status: Optional[str] = None) -> list[str]:
        with self._lock:
            self._replay_new()
            return [c.incident_id for c in self.center.controllers.values()
                    if status is None or (c.closed == (status == "closed"))]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._replay_new()
            snap = self.center.snapshot()
            snap["store"] = {
                "path": self.store.path,
                "log_entries": self.store.log_length(),
                "model_fingerprint": self.store.get_meta("model_fingerprint"),
                "world_fingerprint": self.store.get_meta("world_fingerprint"),
                "warnings": list(self.warnings),
            }
            return snap

    def audit(self, incident_id: str) -> list[dict[str, Any]]:
        return self.store.audit(incident_id)
