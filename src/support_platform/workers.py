"""Background job queue (thread pool + durable job table + customer notifications).

Requests that exceed the processing budget are *moved* here: the foreground call
returns immediately with a "we'll notify you" message while the same future keeps
running; on completion the result is stored and a notification queued for the
customer's session. Jobs left 'queued'/'running' by a crash are re-submitted by
``recover``.
"""
from __future__ import annotations

import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Callable

from .clock import Clock
from .db import Database, dumps, loads
from .security.logging_setup import get_logger
from .security.masking import mask_text

log = get_logger("workers")


class BackgroundQueue:
    def __init__(self, db: Database, clock: Clock, max_workers: int = 4):
        self.db, self.clock = db, clock
        self.pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="bg")
        self._handlers: dict[str, Callable[[dict], dict]] = {}
        self._lock = threading.Lock()

    def register(self, kind: str, handler: Callable[[dict], dict]) -> None:
        self._handlers[kind] = handler

    def _set(self, job_id: str, **fields) -> None:
        fields["updated_at"] = self.clock.now().isoformat()
        sets = ", ".join(f"{k}=?" for k in fields)
        self.db.execute(f"UPDATE background_jobs SET {sets} WHERE job_id=?", (*fields.values(), job_id))

    def run_with_budget(self, kind: str, session_id: str, payload: dict, budget_seconds: float,
                        on_background_done: Callable[[dict], str] | None = None) -> tuple[str, dict | None, str]:
        """Run handler; return ('done', result, job_id) or ('queued', None, job_id) if over budget."""
        job_id = uuid.uuid4().hex
        now = self.clock.now().isoformat()
        self.db.execute("INSERT INTO background_jobs(job_id, kind, session_id, status, payload, created_at, updated_at) "
                        "VALUES (?,?,?,?,?,?,?)", (job_id, kind, session_id, "running", dumps(payload), now, now))
        fut: Future = self.pool.submit(self._handlers[kind], payload)
        try:
            result = fut.result(timeout=budget_seconds)
            self._set(job_id, status="done", result=dumps(result))
            return "done", result, job_id
        except FutureTimeout:
            self._set(job_id, status="queued_background")
            log.info("job %s exceeded %ss budget; moved to background queue", job_id, budget_seconds)
            fut.add_done_callback(lambda f: self._finish(job_id, session_id, f, on_background_done))
            return "queued", None, job_id
        except Exception as exc:
            self._set(job_id, status="failed", error=mask_text(f"{exc.__class__.__name__}: {exc}"))
            raise

    def _finish(self, job_id: str, session_id: str, fut: Future, on_done) -> None:
        try:
            result = fut.result()
            self._set(job_id, status="done", result=dumps(result))
            msg = on_done(result) if on_done else "Your file has been processed."
        except Exception as exc:
            self._set(job_id, status="failed", error=mask_text(f"{exc.__class__.__name__}: {exc}"))
            msg = "We couldn't process your file. Please try uploading it again."
        self.notify(session_id, msg)

    def notify(self, session_id: str, message: str) -> None:
        self.db.execute("INSERT INTO notifications(session_id, message, created_at) VALUES (?,?,?)",
                        (session_id, message, self.clock.now().isoformat()))

    def pending_notifications(self, session_id: str) -> list[str]:
        with self.db.tx() as conn:
            rows = conn.execute("SELECT id, message FROM notifications WHERE session_id=? AND delivered=0 ORDER BY id",
                                (session_id,)).fetchall()
            conn.executemany("UPDATE notifications SET delivered=1 WHERE id=?", [(r["id"],) for r in rows])
        return [r["message"] for r in rows]

    def job(self, job_id: str) -> dict | None:
        row = self.db.one("SELECT * FROM background_jobs WHERE job_id=?", (job_id,))
        if row:
            row["result"] = loads(row["result"])
            row["payload"] = None  # never expose stored payloads
        return row

    def recover(self) -> int:
        rows = self.db.query("SELECT * FROM background_jobs WHERE status IN ('running','queued_background')")
        for r in rows:
            handler = self._handlers.get(r["kind"])
            if handler:
                fut = self.pool.submit(handler, loads(r["payload"], {}))
                fut.add_done_callback(lambda f, jid=r["job_id"], sid=r["session_id"]: self._finish(jid, sid, f, None))
        return len(rows)

    def shutdown(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
