"""SQLite persistence (stdlib, WAL mode). One connection per thread; writes are
serialised with a process-wide lock so concurrent sessions/workers don't collide.
SQLite was chosen deliberately: the workload is a single-node support bot and it
needs no extra infrastructure. The schema is plain SQL and ports to Postgres."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS kb_documents (
    doc_id TEXT NOT NULL, version INTEGER NOT NULL, path TEXT NOT NULL,
    content_hash TEXT NOT NULL, file_hash TEXT NOT NULL, metadata TEXT NOT NULL,
    status TEXT NOT NULL, created_at TEXT NOT NULL,
    PRIMARY KEY (doc_id, version));
CREATE INDEX IF NOT EXISTS ix_kb_documents_hash ON kb_documents(content_hash);
CREATE TABLE IF NOT EXISTS kb_files (path TEXT PRIMARY KEY, file_hash TEXT NOT NULL,
    mtime REAL NOT NULL, doc_id TEXT, status TEXT NOT NULL, last_seen TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS kb_versions (
    version_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
    created_by TEXT NOT NULL, status TEXT NOT NULL, parent_version INTEGER,
    snapshot_path TEXT NOT NULL, quality TEXT, notes TEXT, activated_at TEXT,
    health_deadline TEXT);
CREATE TABLE IF NOT EXISTS kb_quarantine (
    id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL, reason TEXT NOT NULL,
    stored_path TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS kb_jobs (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, status TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0, run_at TEXT NOT NULL, last_error TEXT,
    candidate_version INTEGER, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS unanswered (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, status TEXT NOT NULL,
    question TEXT NOT NULL, language TEXT, top_score REAL, detail TEXT);
CREATE TABLE IF NOT EXISTS qa_log (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, session_id TEXT,
    question TEXT, status TEXT, retrieved TEXT, cited TEXT, top_score REAL, evidence TEXT, generator TEXT, answer TEXT);
CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, customer_id TEXT NOT NULL,
    session_id TEXT, solved INTEGER NOT NULL, flow TEXT, cause TEXT, sources TEXT, question TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, actor TEXT NOT NULL,
    action TEXT NOT NULL, allowed INTEGER NOT NULL, detail TEXT);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, name TEXT NOT NULL,
    value REAL NOT NULL, labels TEXT);
CREATE INDEX IF NOT EXISTS ix_metrics_name_ts ON metrics(name, ts);
CREATE TABLE IF NOT EXISTS uploads (
    upload_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, stored_path TEXT,
    mime TEXT, sha256 TEXT, status TEXT NOT NULL, result TEXT, created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL, deleted_at TEXT);
CREATE TABLE IF NOT EXISTS background_jobs (
    job_id TEXT PRIMARY KEY, kind TEXT NOT NULL, session_id TEXT, status TEXT NOT NULL,
    payload TEXT, result TEXT, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, message TEXT NOT NULL,
    created_at TEXT NOT NULL, delivered INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY, session_id TEXT, customer_key TEXT, customer_id TEXT, status TEXT NOT NULL,
    priority TEXT NOT NULL, priority_score REAL NOT NULL, category TEXT NOT NULL,
    data TEXT NOT NULL, assigned_to TEXT, queue TEXT NOT NULL, group_id TEXT,
    duplicate_of TEXT, created_at TEXT NOT NULL, sla_due TEXT, sla_warned INTEGER NOT NULL DEFAULT 0,
    sla_breached INTEGER NOT NULL DEFAULT 0, sla_hours REAL, summary TEXT, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ticket_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT NOT NULL, ts TEXT NOT NULL,
    event TEXT NOT NULL, detail TEXT);
CREATE TABLE IF NOT EXISTS escalations (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, ts TEXT NOT NULL,
    reason TEXT NOT NULL, condition TEXT NOT NULL, queue TEXT NOT NULL,
    scheduled_for TEXT, summary TEXT NOT NULL, ticket_id TEXT);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, status TEXT NOT NULL,
    created_at TEXT NOT NULL, last_activity TEXT NOT NULL, ended_at TEXT,
    language TEXT, state TEXT NOT NULL, summary TEXT);
CREATE INDEX IF NOT EXISTS ix_sessions_customer ON sessions(customer_id, last_activity);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, ts TEXT NOT NULL,
    role TEXT NOT NULL, text TEXT NOT NULL, language TEXT, sentiment TEXT, meta TEXT);
CREATE INDEX IF NOT EXISTS ix_messages_session ON messages(session_id, id);
"""


MIGRATIONS = [
    ("tickets", "customer_id", "ALTER TABLE tickets ADD COLUMN customer_id TEXT"),
]


class Database:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self.write_lock = threading.RLock()
        with self.write_lock:
            conn = self._conn()
            conn.executescript(SCHEMA)
            for table, column, ddl in MIGRATIONS:   # additive migrations for databases created by older builds
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
                if column not in cols:
                    conn.execute(ddl)
            conn.commit()

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self.write_lock:
            conn = self._conn()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def execute(self, sql: str, params: tuple | list = ()) -> sqlite3.Cursor:
        with self.tx() as conn:
            return conn.execute(sql, params)

    def query(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        rows = self._conn().execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def one(self, sql: str, params: tuple | list = ()) -> dict[str, Any] | None:
        row = self._conn().execute(sql, params).fetchone()
        return dict(row) if row else None


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def loads(text: str | None, default: Any = None) -> Any:
    if not text:
        return default
    return json.loads(text)
