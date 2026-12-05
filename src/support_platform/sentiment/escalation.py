"""Escalation rules (capability 5).

Conditions (each recorded with reason, activated condition and masked summary):
  high_risk:<type>            account compromise / safety hazard / duplicate payment / legal threat (sentiment-independent)
  repeated_negative           >= N negative-like messages in a row
  unresolved_negative_timeout negative conversation unresolved > 15 min (checked per message and by sweep)
  customer_requested_human    explicit request for a person
  urgent_complaint            complaint classified urgent (on-call queue outside business hours)
  after_hours_complaint       normal complaint outside business hours (scheduled for next working day)
Queue selection:
  in business hours                -> 'priority' (high risk / urgent) or 'standard'
  outside hours + urgent/high risk -> 'on_call'
  outside hours + normal           -> 'next_business_day' (scheduled_for = next working-day start)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from ..business_calendar import BusinessCalendar
from ..clock import Clock
from ..db import Database
from ..monitoring.metrics import Metrics
from ..risk import Risk
from ..security.logging_setup import get_logger
from ..security.masking import mask_text
from .analyzer import SentimentResult

log = get_logger("escalation")


@dataclass
class Escalation:
    reason: str
    condition: str
    queue: str
    urgent: bool
    scheduled_for: str | None
    summary: str
    id: int | None = None
    ticket_id: str | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class EscalationEngine:
    def __init__(self, db: Database, clock: Clock, cfg, calendar: BusinessCalendar, metrics: Metrics):
        self.db, self.clock, self.cfg, self.calendar, self.metrics = db, clock, cfg, calendar, metrics

    def evaluate(self, state: dict, sentiment: SentimentResult, risks: list[Risk], now: datetime,
                 wants_human: bool = False, complaint: bool = False) -> list[tuple[str, str, bool]]:
        """Return triggered (condition, reason, urgent) tuples not already escalated in this session."""
        done = set(state.get("escalated_conditions", []))
        out = []
        for r in risks:
            cond = f"high_risk:{r.type}"
            if cond not in done:
                out.append((cond, f"High-risk issue detected ({r.type.replace('_', ' ')}): \"{r.evidence}\"", True))
        n = int(self.cfg.get("sentiment.repeated_negative_count", 3))
        if sentiment.negative_streak >= n and "repeated_negative" not in done:
            out.append(("repeated_negative", f"{sentiment.negative_streak} consecutive negative messages "
                                              f"(latest: {sentiment.label}, confidence {sentiment.confidence})",
                        sentiment.label == "urgent" or bool(sentiment.scores.get("urgent", 0) > 0.2)))
        min_conf = float(self.cfg.get("sentiment.min_confidence", 0.45))
        urgent = sentiment.label == "urgent" and sentiment.confidence >= min_conf
        if complaint and urgent and "urgent_complaint" not in done and not out:
            out.append(("urgent_complaint", f"Urgent complaint (urgency confidence {sentiment.confidence})", True))
        if complaint and not urgent and not out and not self.calendar.is_business_time(now) \
                and "after_hours_complaint" not in done:
            out.append(("after_hours_complaint", "Complaint received outside business hours", False))
        out += self.check_unresolved(state, now)
        if wants_human and "customer_requested_human" not in done:
            out.append(("customer_requested_human", "Customer asked to speak to a person",
                        sentiment.label == "urgent"))
        return out

    def check_unresolved(self, state: dict, now: datetime) -> list[tuple[str, str, bool]]:
        since = state.get("negative_since")
        if not since or state.get("resolved") or "unresolved_negative_timeout" in state.get("escalated_conditions", []):
            return []
        minutes = (now - datetime.fromisoformat(since)).total_seconds() / 60
        limit = float(self.cfg.get("sentiment.unresolved_negative_minutes", 15))
        if minutes > limit:
            return [("unresolved_negative_timeout",
                     f"Negative conversation unresolved for {minutes:.0f} min (limit {limit:g} min)",
                     bool(state.get("last_urgent")))]
        return []

    def queue_for(self, urgent: bool, now: datetime) -> tuple[str, str | None]:
        if self.calendar.is_business_time(now):
            return ("priority" if urgent else "standard"), None
        if urgent:
            return "on_call", None
        return "next_business_day", self.calendar.next_business_start(now).isoformat()

    def record(self, session_id: str, condition: str, reason: str, urgent: bool, summary: str,
               ticket_id: str | None = None) -> Escalation:
        now = self.clock.now()
        queue, scheduled = self.queue_for(urgent, now)
        summary = mask_text(summary)
        with self.db.tx() as conn:
            cur = conn.execute("INSERT INTO escalations(session_id, ts, reason, condition, queue, scheduled_for, summary, ticket_id) "
                               "VALUES (?,?,?,?,?,?,?,?)", (session_id, now.isoformat(), mask_text(reason), condition,
                                                            queue, scheduled, summary, ticket_id))
            eid = cur.lastrowid
        self.metrics.incr("escalation", condition=condition, queue=queue)
        log.info("escalation %s session=%s condition=%s queue=%s", eid, session_id, condition, queue)
        return Escalation(mask_text(reason), condition, queue, urgent, scheduled, summary, eid, ticket_id)

    def list(self, session_id: str | None = None) -> list[dict]:
        if session_id:
            return self.db.query("SELECT * FROM escalations WHERE session_id=? ORDER BY id", (session_id,))
        return self.db.query("SELECT * FROM escalations ORDER BY id DESC LIMIT 200")
