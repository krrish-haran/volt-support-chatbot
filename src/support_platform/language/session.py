"""Session management (capability 6).

* one active session per customer; per-session locks isolate concurrent customers
* context window of the last N messages (config, >= 10)
* inactivity timeout (default 30 min) ends the session and stores a summary
* a customer returning within ``restore_within_hours`` (24 h) gets a new session
  seeded with the previous summary and known entities; after that, a fresh start
"""
from __future__ import annotations

import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta

from ..clock import Clock
from ..db import Database, dumps, loads
from ..security.logging_setup import get_logger
from ..security.masking import mask_text

log = get_logger("sessions")


def empty_state() -> dict:
    return {"entities": {}, "intents": [], "language_history": [], "escalated_conditions": [], "uploads": [],
            "tickets": [], "pending_ticket": None, "negative_since": None, "resolved": False, "last_urgent": False,
            "unanswered": [], "restored_summary": None}


class SessionManager:
    def __init__(self, db: Database, clock: Clock, cfg):
        self.db, self.clock, self.cfg = db, clock, cfg
        self._locks: dict[str, threading.RLock] = {}
        self._guard = threading.Lock()

    @contextmanager
    def lock(self, key: str):
        with self._guard:
            lk = self._locks.setdefault(key, threading.RLock())
        with lk:
            yield

    # -------------------------------------------------------------- lifecycle
    def resume_or_create(self, customer_id: str) -> tuple[dict, str]:
        now = self.clock.now()
        inactivity = timedelta(minutes=float(self.cfg.get("sessions.inactivity_minutes", 30)))
        restore = timedelta(hours=float(self.cfg.get("sessions.restore_within_hours", 24)))
        with self.lock(f"customer:{customer_id}"):
            latest = self.db.one("SELECT * FROM sessions WHERE customer_id=? ORDER BY last_activity DESC LIMIT 1",
                                 (customer_id,))
            if latest and latest["status"] == "active":
                if now - datetime.fromisoformat(latest["last_activity"]) <= inactivity:
                    return self._hydrate(latest), "continued"
                self.end_session(latest["session_id"], "inactivity")
                latest = self.db.one("SELECT * FROM sessions WHERE session_id=?", (latest["session_id"],))
            state = empty_state()
            event = "new"
            if latest and now - datetime.fromisoformat(latest["last_activity"]) <= restore:
                prev = loads(latest["state"], empty_state())
                state["entities"] = prev.get("entities", {})
                state["tickets"] = prev.get("tickets", [])
                state["restored_summary"] = latest["summary"]
                state["restored_from"] = latest["session_id"]
                state["language_history"] = prev.get("language_history", [])[-3:]
                event = "restored"
            elif latest:
                event = "expired_new"
            sid = uuid.uuid4().hex
            self.db.execute("INSERT INTO sessions(session_id, customer_id, status, created_at, last_activity, language, state) "
                            "VALUES (?,?,?,?,?,?,?)", (sid, customer_id, "active", now.isoformat(), now.isoformat(),
                                                       latest["language"] if event == "restored" else None, dumps(state)))
            return self._hydrate(self.db.one("SELECT * FROM sessions WHERE session_id=?", (sid,))), event

    def _hydrate(self, row: dict) -> dict:
        row = dict(row)
        row["state"] = loads(row["state"], empty_state())
        return row

    def get(self, session_id: str) -> dict | None:
        row = self.db.one("SELECT * FROM sessions WHERE session_id=?", (session_id,))
        return self._hydrate(row) if row else None

    def save(self, session_id: str, state: dict, language: str | None = None) -> None:
        now = self.clock.now().isoformat()
        self.db.execute("UPDATE sessions SET state=?, last_activity=?, language=COALESCE(?, language) WHERE session_id=?",
                        (dumps(state), now, language, session_id))

    def end_session(self, session_id: str, reason: str) -> None:
        summary = self.summarize(session_id)
        row = self.db.one("SELECT last_activity FROM sessions WHERE session_id=?", (session_id,))
        inactivity = timedelta(minutes=float(self.cfg.get("sessions.inactivity_minutes", 30)))
        ended = (datetime.fromisoformat(row["last_activity"]) + inactivity) if reason == "inactivity" else self.clock.now()
        self.db.execute("UPDATE sessions SET status='ended', ended_at=?, summary=? WHERE session_id=?",
                        (ended.isoformat(), summary, session_id))
        log.info("session %s ended (%s)", session_id, reason)

    def end_inactive(self) -> int:
        cutoff = self.clock.now() - timedelta(minutes=float(self.cfg.get("sessions.inactivity_minutes", 30)))
        rows = self.db.query("SELECT session_id FROM sessions WHERE status='active' AND last_activity<?", (cutoff.isoformat(),))
        for r in rows:
            with self.lock(r["session_id"]):
                self.end_session(r["session_id"], "inactivity")
        return len(rows)

    # --------------------------------------------------------------- messages
    def add_message(self, session_id: str, role: str, text: str, language: str | None = None,
                    sentiment: str | None = None, meta: dict | None = None) -> None:
        self.db.execute("INSERT INTO messages(session_id, ts, role, text, language, sentiment, meta) VALUES (?,?,?,?,?,?,?)",
                        (session_id, self.clock.now().isoformat(), role, mask_text(text), language, sentiment,
                         dumps(meta or {})))

    def history(self, session_id: str, n: int | None = None) -> list[dict]:
        n = n or int(self.cfg.get("sessions.context_messages", 20))
        rows = self.db.query("SELECT * FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?", (session_id, n))
        return list(reversed(rows))

    def summarize(self, session_id: str) -> str:
        row = self.db.one("SELECT state FROM sessions WHERE session_id=?", (session_id,))
        state = loads(row["state"], {}) if row else {}
        msgs = self.db.query("SELECT role, text FROM messages WHERE session_id=? ORDER BY id", (session_id,))
        user_msgs = [m["text"] for m in msgs if m["role"] == "user"]
        parts = []
        topics = [i for i in dict.fromkeys(state.get("intents", [])) if i not in ("greeting", "thanks", "other")]
        if topics:
            parts.append("topics: " + ", ".join(topics[-5:]))
        ents = state.get("entities", {})
        if ents.get("order_id"):
            parts.append(f"order {ents['order_id']}")
        if state.get("tickets"):
            parts.append("tickets " + ", ".join(state["tickets"]))
        if state.get("unanswered"):
            parts.append(f"open question: \"{state['unanswered'][-1][:120]}\"")
        elif user_msgs:
            parts.append(f"last message: \"{user_msgs[-1][:120]}\"")
        return mask_text("; ".join(parts)) if parts else "no prior details"
