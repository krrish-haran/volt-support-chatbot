"""Capability 3: convert unresolved conversations into structured tickets with
mandatory-field collection, priority, routing, business-hours SLA (warning at 75%,
auto-escalation on breach), duplicate detection, grouping and masked handoff."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ..business_calendar import BusinessCalendar
from ..clock import Clock
from ..db import Database, dumps, loads
from ..entities import extract_entities
from ..kb.documents import jaccard
from ..monitoring.metrics import Metrics
from ..rag.grounding import stems
from ..risk import CATEGORY_SKILL, categorize, detect_risks
from ..security.logging_setup import get_logger
from ..security.masking import mask_text
from .priority import ORDER, compute_priority, impact_score
from .routing import route

log = get_logger("tickets")
OPEN = ("open", "assigned", "escalated", "pending_customer")
ACTIVE = OPEN + ("resolved",)


@dataclass
class TicketDraft:
    session_id: str | None
    customer_id: str
    customer_name: str | None = None
    email: str | None = None
    phone: str | None = None
    order_ids: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    amounts: list[dict] = field(default_factory=list)
    products: list[str] = field(default_factory=list)
    product_codes: list[str] = field(default_factory=list)
    error_codes: list[str] = field(default_factory=list)
    issue_description: str = ""
    evidence: list[dict] = field(default_factory=list)
    sentiment: str = "neutral"
    sentiment_confidence: float = 0.0
    language: str = "en"
    first_contact_at: str | None = None
    is_business_customer: bool = False
    category_hint: str | None = None     # category the customer chose on the ticket form
    subject: str = ""
    source: str = "conversation"         # conversation | customer_form

    def category(self) -> str:
        """The customer's choice, unless the text shows a high-risk issue (which always decides the team)."""
        risks = detect_risks(self.issue_description)
        if self.category_hint in CATEGORY_SKILL and not any(
                r.type in ("account_compromise", "safety_hazard", "legal_threat", "duplicate_payment", "payment_dispute") for r in risks):
            return self.category_hint
        return categorize(self.issue_description, risks)

    @property
    def contact(self) -> str | None:
        return self.email or self.phone

    def field_value(self, name: str):
        return {"customer_name": self.customer_name, "contact": self.contact, "issue_description": self.issue_description,
                "order_id": self.order_ids[0] if self.order_ids else None,
                "product": (self.products or self.product_codes or [None])[0]}.get(name, getattr(self, name, None))

    def to_data(self) -> dict:
        risks = detect_risks(self.issue_description)
        return {
            "customer": {"id": self.customer_id, "name": self.customer_name,
                         "contact": {"email": self.email, "phone": self.phone}},
            "order": {"order_ids": self.order_ids, "dates": self.dates, "amounts": self.amounts},
            "product": {"products": self.products, "product_codes": self.product_codes},
            "issue": {"description": self.issue_description, "category": self.category(),
                      "risks": [r.type for r in risks], "error_codes": self.error_codes},
            "evidence": self.evidence,
            "sentiment": {"label": self.sentiment, "confidence": self.sentiment_confidence},
            "language": self.language,
            "subject": self.subject,
            "source": self.source,
        }


def draft_from_conversation(session_id: str, customer_id: str, user_messages: list[str], state: dict,
                            sentiment: str, sentiment_conf: float, language: str, first_contact_at: str | None,
                            cfg=None) -> TicketDraft:
    """Build a ticket only from what the customer actually said / uploaded."""
    text = "\n".join(user_messages)
    ents = extract_entities(text, cfg)
    known = state.get("entities", {})
    d = TicketDraft(session_id, customer_id)
    d.customer_name = known.get("name") or (ents.names[0] if ents.names else None)
    d.email = known.get("email") or (ents.emails[0] if ents.emails else None)
    d.phone = known.get("phone") or (ents.phones[0] if ents.phones else None)
    d.order_ids = [known["order_id"]] if known.get("order_id") else ents.order_ids
    d.dates = ents.dates
    d.amounts = [{"value": a.value, "currency": a.currency, "raw": a.raw} for a in ents.amounts]
    d.products = ents.products or ([known["product"]] if known.get("product") else [])
    d.product_codes = ents.product_codes
    d.error_codes = ents.error_codes
    issue_lines = [m for m in user_messages if len(m.split()) >= 3 and not re.fullmatch(r"[\w.+-]+@[\w.-]+|\+?[\d -]{10,}", m.strip())]
    d.issue_description = " ".join(issue_lines)[-1500:]
    d.evidence = [{"upload_id": u.get("upload_id"), "status": u.get("status"), "verified": u.get("verified", {})}
                  for u in state.get("uploads", [])]
    d.sentiment, d.sentiment_confidence, d.language = sentiment, sentiment_conf, language
    d.first_contact_at = first_contact_at
    return d


class TicketService:
    def __init__(self, db: Database, clock: Clock, cfg, calendar: BusinessCalendar, metrics: Metrics):
        self.db, self.clock, self.cfg, self.calendar, self.metrics = db, clock, cfg, calendar, metrics

    # --------------------------------------------------------------- intake
    def missing_fields(self, draft: TicketDraft) -> list[str]:
        required = list(self.cfg.get("tickets.mandatory_fields", ["customer_name", "contact", "issue_description"]))
        category = draft.category()
        required += (self.cfg.get("tickets.category_required", {}) or {}).get(category, [])
        missing = []
        for f in required:
            v = draft.field_value(f)
            if not v or (f == "issue_description" and len(str(v).split()) < 3):
                missing.append(f)
        return missing

    def _customer_key(self, d: TicketDraft) -> str:
        return (d.email or d.phone or d.customer_id or "").lower().replace(" ", "")

    def _loads(self) -> dict[str, int]:
        rows = self.db.query(f"SELECT assigned_to, COUNT(*) n FROM tickets WHERE status IN {OPEN} "
                             "AND assigned_to IS NOT NULL GROUP BY assigned_to")
        return {r["assigned_to"]: r["n"] for r in rows}

    def find_duplicate_or_related(self, draft: TicketDraft, category: str) -> tuple[dict | None, dict | None]:
        now = self.clock.now()
        window = now - timedelta(hours=float(self.cfg.get("tickets.duplicate_window_hours", 72)))
        dup_sim = float(self.cfg.get("tickets.duplicate_similarity", 0.6))
        rel_sim = float(self.cfg.get("tickets.related_similarity", 0.35))
        key = self._customer_key(draft)
        mine = stems(draft.issue_description)
        dup = related = None
        rows = self.db.query(f"SELECT * FROM tickets WHERE status IN {OPEN} AND created_at>=? ORDER BY created_at",
                             (window.isoformat(),))
        for r in rows:
            data = loads(r["data"], {})
            their_orders = set(data.get("order", {}).get("order_ids", []))
            shared_order = bool(set(draft.order_ids) & their_orders)
            different_order = bool(draft.order_ids and their_orders and not shared_order)
            sim = jaccard(mine, stems(data.get("issue", {}).get("description", "")))
            same_cat = r["category"] == category
            if r["customer_key"] == key:
                if different_order:
                    continue  # same customer, different order => a separate issue, never merged
                if same_cat and (shared_order or sim >= dup_sim):
                    return r, None
                if shared_order or (same_cat and sim >= rel_sim):
                    related = related or r
            else:
                shared_err = set(draft.error_codes) & set(data.get("issue", {}).get("error_codes", []))
                if same_cat and (shared_err or shared_order):
                    related = related or r   # incident cluster across customers (e.g. same VP-500 outage)
        return dup, related

    def create(self, draft: TicketDraft) -> dict:
        # backend validation, whatever the caller (chat, form, API): a ticket needs a real support issue - text that
        # only tries to change the assistant's rules, or is about another subject, is rejected and nothing is saved
        from ..domain_guard import classify_scope_lexical as classify_scope
        from ..security.injection import detect_injection, sanitize
        desc = draft.issue_description or ""
        if detect_injection(desc).is_injection:
            desc = sanitize(desc)[0]
            if not desc.strip() or detect_injection(desc).is_injection:
                self.metrics.incr("ticket_rejected", reason="prompt_injection")
                return {"status": "rejected", "reason": "prompt_injection"}
            draft.issue_description = desc
        if desc.strip() and classify_scope(desc).verdict == "out_of_scope":
            self.metrics.incr("ticket_rejected", reason="out_of_scope")
            return {"status": "rejected", "reason": "out_of_scope"}
        missing = self.missing_fields(draft)
        if missing:
            return {"status": "needs_info", "missing": missing}
        now = self.clock.now()
        data = draft.to_data()
        category = data["issue"]["category"]
        dup, related = self.find_duplicate_or_related(draft, category)
        if dup:
            self._event(dup["ticket_id"], "duplicate_request", mask_text(draft.issue_description[-300:]))
            self.metrics.incr("ticket_duplicate")
            log.info("duplicate request merged into %s", dup["ticket_id"])
            return {"status": "duplicate", "ticket_id": dup["ticket_id"], "ticket": self.get(dup["ticket_id"])}
        waiting = 0.0
        if draft.first_contact_at:
            waiting = (now - datetime.fromisoformat(draft.first_contact_at)).total_seconds() / 60
        priority, score, parts = compute_priority(category, draft.sentiment, waiting,
                                                  impact_score(draft.issue_description, draft.is_business_customer),
                                                  0.0, data["issue"]["risks"], self.cfg.get("tickets.priority_weights", {}),
                                                  self.cfg.get("tickets.priority_thresholds", {}))
        decision = route(CATEGORY_SKILL.get(category, "general"), priority, draft.language,
                         self.cfg.get("agents", []), self._loads(), now, self.calendar)
        ticket_id = f"TKT-{now:%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"
        group_id = (related["group_id"] or related["ticket_id"]) if related else None
        hours = self._sla_hours(priority)
        sla_start = datetime.fromisoformat(decision.scheduled_for) if decision.scheduled_for else now
        due = self.calendar.add_business_hours(sla_start, hours)
        status = "assigned" if decision.agent_id else "open"
        data["priority_breakdown"] = parts
        data["routing"] = decision.__dict__
        with self.db.tx() as conn:
            conn.execute("INSERT INTO tickets(ticket_id, session_id, customer_key, customer_id, status, priority, priority_score, "
                         "category, data, assigned_to, queue, group_id, created_at, sla_due, sla_hours, updated_at) "
                         "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (ticket_id, draft.session_id, self._customer_key(draft), draft.customer_id, status, priority, score, category,
                          dumps(data), decision.agent_id, decision.queue, group_id, now.isoformat(), due.isoformat(),
                          hours, now.isoformat()))
            if related and not related["group_id"]:
                conn.execute("UPDATE tickets SET group_id=? WHERE ticket_id=?", (related["ticket_id"], related["ticket_id"]))
        self._event(ticket_id, "created", f"{priority} {category} -> {decision.queue} ({decision.reason})")
        summary = self.handoff_summary(ticket_id)
        self.db.execute("UPDATE tickets SET summary=? WHERE ticket_id=?", (summary, ticket_id))
        self.metrics.incr("ticket_created", priority=priority, category=category)
        return {"status": "created", "ticket_id": ticket_id, "ticket": self.get(ticket_id),
                "related_to": related["ticket_id"] if related else None}

    # ------------------------------------------------------------------ SLA
    def _sla_hours(self, priority: str) -> float:
        return float((self.cfg.get("tickets.sla_hours", {}) or {}).get(priority, 24))

    def check_sla(self) -> list[dict]:
        """Re-evaluate every open ticket against the *current* SLA config."""
        now = self.clock.now()
        warn_ratio = float(self.cfg.get("tickets.sla_warning_ratio", 0.75))
        events = []
        for t in self.db.query(f"SELECT * FROM tickets WHERE status IN {OPEN}"):
            hours = self._sla_hours(t["priority"])
            data = loads(t["data"], {})
            sched = (data.get("routing") or {}).get("scheduled_for")
            start = datetime.fromisoformat(sched) if sched else datetime.fromisoformat(t["created_at"])
            elapsed = self.calendar.business_hours_between(start, now)
            ratio = elapsed / hours if hours else 1.0
            due = self.calendar.add_business_hours(start, hours)
            updates = {"sla_due": due.isoformat(), "sla_hours": hours}
            if ratio >= warn_ratio and not t["sla_warned"]:
                updates["sla_warned"] = 1
                self._event(t["ticket_id"], "sla_warning", f"{ratio:.0%} of {hours:g} business hours used")
                self.metrics.incr("sla_warning", priority=t["priority"])
                events.append({"ticket_id": t["ticket_id"], "event": "sla_warning", "ratio": round(ratio, 3)})
            if ratio >= 1.0 and not t["sla_breached"]:
                new_p = ORDER[max(0, ORDER.index(t["priority"]) - 1)]
                on_call = next((a for a in self.cfg.get("agents", []) if a.get("on_call") and a.get("available", True)), None)
                updates.update(sla_breached=1, sla_warned=1, status="escalated", priority=new_p, queue="escalated",
                               assigned_to=on_call["id"] if on_call else t["assigned_to"])
                self._event(t["ticket_id"], "sla_breach_escalated",
                            f"SLA of {hours:g} business hours breached; priority {t['priority']} -> {new_p}")
                self.metrics.incr("sla_breach", priority=t["priority"])
                self.metrics.incr("escalation", condition="sla_breach")
                self.db.execute("INSERT INTO escalations(session_id, ts, reason, condition, queue, scheduled_for, summary, ticket_id) "
                                "VALUES (?,?,?,?,?,?,?,?)", (t["session_id"] or "", now.isoformat(),
                                                             f"SLA breached ({hours:g}h)", "sla_breach", "escalated", None,
                                                             t["summary"] or "", t["ticket_id"]))
                events.append({"ticket_id": t["ticket_id"], "event": "sla_breach", "ratio": round(ratio, 3)})
            sets = ", ".join(f"{k}=?" for k in updates) + ", updated_at=?"
            self.db.execute(f"UPDATE tickets SET {sets} WHERE ticket_id=?",
                            (*updates.values(), now.isoformat(), t["ticket_id"]))
        return events

    # ------------------------------------------------------------- queries
    def _event(self, ticket_id: str, event: str, detail: str = "") -> None:
        self.db.execute("INSERT INTO ticket_events(ticket_id, ts, event, detail) VALUES (?,?,?,?)",
                        (ticket_id, self.clock.now().isoformat(), event, mask_text(detail)))

    def get(self, ticket_id: str) -> dict | None:
        t = self.db.one("SELECT * FROM tickets WHERE ticket_id=?", (ticket_id,))
        if t:
            t["data"] = loads(t["data"], {})
            t["events"] = self.db.query("SELECT ts, event, detail FROM ticket_events WHERE ticket_id=? ORDER BY id", (ticket_id,))
        return t

    def list(self, status: str | None = None) -> list[dict]:
        if status:
            rows = self.db.query("SELECT * FROM tickets WHERE status=? ORDER BY created_at DESC", (status,))
        else:
            rows = self.db.query("SELECT * FROM tickets ORDER BY created_at DESC")
        for r in rows:
            r["data"] = loads(r["data"], {})
        return rows

    # ------------------------------------------------------------ lifecycle
    TRANSITIONS = {
        "open": {"assigned", "pending_customer", "escalated", "resolved"},
        "assigned": {"pending_customer", "escalated", "resolved", "open"},
        "pending_customer": {"assigned", "escalated", "resolved", "open"},
        "escalated": {"assigned", "pending_customer", "resolved"},
        "resolved": {"closed", "open"},
        "closed": set(),
    }

    def set_status(self, ticket_id: str, status: str, actor: str = "system", notify=None) -> dict:
        t = self.get(ticket_id)
        if not t:
            raise KeyError("unknown ticket")
        if status == t["status"]:
            return t
        if status not in self.TRANSITIONS.get(t["status"], set()):
            raise ValueError(f"a ticket cannot move from {t['status']} to {status}")
        self.db.execute("UPDATE tickets SET status=?, updated_at=? WHERE ticket_id=?",
                        (status, self.clock.now().isoformat(), ticket_id))
        self._event(ticket_id, f"status:{status}", f"by {actor}")
        if notify and status == "resolved":
            notify(t, "ticket_resolved_notice", {})
        return self.get(ticket_id)

    def assign(self, ticket_id: str, agent_id: str, actor: str) -> dict:
        t = self.get(ticket_id)
        if not t:
            raise KeyError("unknown ticket")
        if agent_id not in {a["id"] for a in self.cfg.get("agents", [])}:
            raise ValueError(f"unknown agent {agent_id}")
        if t["status"] in ("resolved", "closed"):
            raise ValueError("reopen the ticket before assigning it")
        self.db.execute("UPDATE tickets SET assigned_to=?, queue='assigned', status=CASE WHEN status='escalated' "
                        "THEN 'escalated' ELSE 'assigned' END, updated_at=? WHERE ticket_id=?",
                        (agent_id, self.clock.now().isoformat(), ticket_id))
        self._event(ticket_id, "assigned", f"to {agent_id} by {actor}")
        return self.get(ticket_id)

    def reply(self, ticket_id: str, actor: str, message: str, notify) -> dict:
        t = self.get(ticket_id)
        if not t:
            raise KeyError("unknown ticket")
        if not (message or "").strip():
            raise ValueError("empty reply")
        self._event(ticket_id, "agent_reply", f"{actor}: {message[:1000]}")
        notify(t, "agent_reply", {"message": message.strip()[:1000]})
        if t["status"] in ("open", "assigned", "escalated"):
            self.db.execute("UPDATE tickets SET status='pending_customer', updated_at=? WHERE ticket_id=?",
                            (self.clock.now().isoformat(), ticket_id))
        return self.get(ticket_id)

    def customer_replied(self, ticket_id: str) -> None:
        """Customer wrote again about an open/resolved ticket: back to the agent's queue."""
        t = self.get(ticket_id)
        if t and t["status"] in ("pending_customer", "resolved"):
            self.db.execute("UPDATE tickets SET status=?, updated_at=? WHERE ticket_id=?",
                            ("assigned" if t["assigned_to"] else "open", self.clock.now().isoformat(), ticket_id))
            self._event(ticket_id, "customer_replied" if t["status"] == "pending_customer" else "reopened")

    def add_to_existing(self, ticket_id: str, condition: str, reason: str, risks: list[str], sentiment: str,
                        text: str) -> tuple[dict, bool]:
        """A new escalation on an issue that already has a ticket: one ticket, updated - never a second one."""
        t = self.get(ticket_id)
        data = t["data"]
        all_risks = sorted(set(data["issue"].get("risks", [])) | set(risks))
        priority, score, parts = compute_priority(t["category"], sentiment, 0, impact_score(text), 0.0, all_risks,
                                                  self.cfg.get("tickets.priority_weights", {}),
                                                  self.cfg.get("tickets.priority_thresholds", {}))
        raised = ORDER.index(priority) < ORDER.index(t["priority"])
        data["issue"]["risks"] = all_risks
        data["issue"]["description"] = (data["issue"]["description"] + " " + text)[-1500:]
        sets = {"data": dumps(data), "updated_at": self.clock.now().isoformat()}
        if raised:
            sets.update(priority=priority, priority_score=max(score, t["priority_score"]))
        self.db.execute(f"UPDATE tickets SET {', '.join(k + '=?' for k in sets)} WHERE ticket_id=?",
                        (*sets.values(), ticket_id))
        self._event(ticket_id, f"escalation:{condition}", mask_text(reason))
        if t["status"] in ("pending_customer", "resolved"):
            self.customer_replied(ticket_id)
        new = self.get(ticket_id)
        new["summary"] = self.handoff_summary(ticket_id)
        self.db.execute("UPDATE tickets SET summary=? WHERE ticket_id=?", (new["summary"], ticket_id))
        return new, raised

    def for_customer(self, customer_id: str, open_only: bool = False) -> list[dict]:
        sql = "SELECT * FROM tickets WHERE customer_id=?" + (f" AND status IN {OPEN}" if open_only else "") + \
              " ORDER BY created_at DESC"
        rows = self.db.query(sql, (customer_id,))
        for r in rows:
            r["data"] = loads(r["data"], {})
        return rows

    @staticmethod
    def public(t: dict) -> dict:
        data = t.get("data") or {}
        return {"ticket_id": t["ticket_id"], "status": t["status"], "priority": t["priority"],
                "team": t["category"], "created_at": t["created_at"], "updated_at": t["updated_at"],
                "subject": mask_text(data.get("subject") or ""), "source": data.get("source", "conversation")}

    # ----------------------------------------------------- customer self-service
    CUSTOMER_ACTIONS = {"resolve": "resolved", "reopen": "open", "close": "closed"}

    def customer_action(self, ticket_id: str, action: str, customer_id: str) -> dict:
        t = self.get(ticket_id)
        if action not in self.CUSTOMER_ACTIONS:
            raise ValueError("action must be resolve, reopen or close")
        target = self.CUSTOMER_ACTIONS[action]
        if action == "close" and t["status"] in OPEN:
            # "close" from an open state: mark solved first, then close (both recorded)
            self.set_status(ticket_id, "resolved", actor=f"customer {customer_id}")
        if action == "reopen" and t["status"] != "resolved":
            raise ValueError("only a solved ticket can be reopened")
        return self.set_status(ticket_id, target, actor=f"customer {customer_id}")

    def customer_message(self, ticket_id: str, text: str) -> dict:
        t = self.get(ticket_id)
        if t["status"] == "closed":
            raise ValueError("this ticket is closed; please raise a new ticket")
        if not (text or "").strip():
            raise ValueError("write a message first")
        from ..security.injection import detect_injection
        if detect_injection(text).is_injection:
            raise ValueError("this message can't be added to a ticket")
        self._event(ticket_id, "customer_message", text.strip()[:2000])
        self.customer_replied(ticket_id)
        self.db.execute("UPDATE tickets SET updated_at=? WHERE ticket_id=?", (self.clock.now().isoformat(), ticket_id))
        return self.get(ticket_id)

    def add_evidence(self, ticket_id: str, evidence: dict) -> dict:
        t = self.get(ticket_id)
        data = t["data"]
        data.setdefault("evidence", []).append(evidence)
        self.db.execute("UPDATE tickets SET data=?, updated_at=? WHERE ticket_id=?",
                        (dumps(data), self.clock.now().isoformat(), ticket_id))
        self._event(ticket_id, "attachment", f"file {evidence.get('upload_id', '')[:8]}: {evidence.get('status')}")
        self.db.execute("UPDATE tickets SET summary=? WHERE ticket_id=?", (self.handoff_summary(ticket_id), ticket_id))
        return self.get(ticket_id)

    PUBLIC_EVENTS = {"created": "created", "agent_reply": "agent_reply", "customer_message": "customer_message",
                     "attachment": "attachment", "duplicate_request": "duplicate_request", "assigned": "assigned",
                     "status:resolved": "resolved", "status:closed": "closed", "status:open": "reopened",
                     "reopened": "reopened", "status:pending_customer": "waiting", "sla_breach_escalated": "escalated",
                     "status:escalated": "escalated"}

    def customer_timeline(self, ticket_id: str) -> list[dict]:
        """What the ticket owner may see: their own messages, support replies and status changes.
        No agent IDs, risk scores, SLA internals or routing reasons."""
        out = []
        for e in self.get(ticket_id)["events"]:
            kind = self.PUBLIC_EVENTS.get(e["event"]) or ("escalated" if e["event"].startswith("escalation:") else None)
            if not kind:
                continue
            text = ""
            if kind == "agent_reply":
                text = (e["detail"] or "").split(": ", 1)[-1]
            elif kind == "customer_message":
                text = e["detail"] or ""
            elif kind == "attachment":
                text = (e["detail"] or "").split(": ", 1)[-1]
            if out and kind == "escalated" and out[-1]["kind"] == "escalated":
                continue
            out.append({"ts": e["ts"], "kind": kind, "text": mask_text(text)})
        return out

    def handoff_summary(self, ticket_id: str) -> str:
        t = self.get(ticket_id)
        d = t["data"]
        name = d["customer"].get("name") or "unknown"
        parts = name.split()
        short_name = parts[0] + (f" {parts[-1][0]}." if len(parts) > 1 else "")
        contact = d["customer"]["contact"]
        lines = [f"{t['ticket_id']} | {t['priority']} | {t['category']} | queue: {t['queue']}"
                 + (f" | group: {t['group_id']}" if t["group_id"] else ""),
                 f"Customer: {short_name} | contact: {mask_text(contact.get('email') or contact.get('phone') or 'n/a')}"
                 f" | language: {d.get('language')}"]
        if d["order"]["order_ids"]:
            lines.append("Order: " + ", ".join(d["order"]["order_ids"])
                         + (f" | dates: {', '.join(d['order']['dates'])}" if d["order"]["dates"] else ""))
        if d["product"]["products"] or d["product"]["product_codes"]:
            lines.append("Product: " + ", ".join(d["product"]["products"] + d["product"]["product_codes"]))
        lines.append("Issue: " + mask_text(d["issue"]["description"][:400]))
        if d["issue"]["risks"]:
            lines.append("Risk flags: " + ", ".join(d["issue"]["risks"]))
        if d["issue"]["error_codes"]:
            lines.append("Error codes: " + ", ".join(d["issue"]["error_codes"]))
        for ev in d.get("evidence", []):
            lines.append(f"Evidence {ev.get('upload_id', '')[:8]}: {ev.get('status')} {mask_text(dumps(ev.get('verified', {})))}")
        lines.append(f"Sentiment: {d['sentiment']['label']} ({d['sentiment']['confidence']})")
        return mask_text("\n".join(lines))
