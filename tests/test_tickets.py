"""Capability 3 - tickets: extraction, mandatory fields, priority, routing,
business-hours SLA, warnings, breach escalation, runtime changes, duplicates,
grouping and masked handoff."""
import pytest
from datetime import datetime


from support_platform.business_calendar import BusinessCalendar
from support_platform.tickets.priority import compute_priority
from support_platform.tickets.service import TicketDraft, draft_from_conversation


def draft(**kw) -> TicketDraft:
    base = dict(session_id="s1", customer_id="cust-1", customer_name="Priya Sharma", email="priya@example.com",
                issue_description="The Power BI video lessons are not loading, error VE-500 every time",
                sentiment="neutral", sentiment_confidence=0.6)
    base.update(kw)
    return TicketDraft(**base)


# ------------------------------------------------------------- extraction
def test_ticket_fields_extracted_from_conversation(platform):
    msgs = ["Hi, my name is Rahul Verma", "I was charged twice for order VLT-2026-20001 on 12/10/2026, Rs 4,999 each",
            "for the Power BI course GW3-101", "you can reach me at rahul.v@example.com or +91 98765 43210"]
    d = draft_from_conversation("s1", "cust-9", msgs, {"entities": {}, "uploads": [
        {"upload_id": "u1", "status": "consistent", "verified": {"order_ids": ["VLT-2026-20001"]}}]},
        "negative", 0.7, "en", None, platform.cfg)
    assert d.customer_name == "Rahul Verma" and d.email == "rahul.v@example.com"
    assert d.phone and d.order_ids == ["VLT-2026-20001"] and d.dates == ["2026-10-12"]
    assert d.product_codes == ["GW3-101"] and "galaxy_watch_3" in d.products
    assert d.evidence[0]["verified"]["order_ids"] == ["VLT-2026-20001"]
    data = d.to_data()
    assert data["issue"]["category"] == "billing" and "duplicate_payment" in data["issue"]["risks"]


def test_missing_mandatory_fields_are_requested(platform):
    res = platform.tickets.create(draft(email=None, phone=None))
    assert res["status"] == "needs_info" and res["missing"] == ["contact"]
    res = platform.tickets.create(draft(issue_description="I was charged twice for the course"))
    assert res["status"] == "needs_info" and "order_id" in res["missing"]  # billing needs an order ID


def test_chat_collects_missing_info_before_creating_ticket(platform, customer):
    r1 = platform.chat(customer, "I want to raise a complaint, the certificate page keeps showing an error")
    assert r1["ticket"] is None and "name" in r1["reply"]
    r2 = platform.chat(customer, "My name is Anita Rao, anita.rao@example.com")
    assert r2["ticket"] and r2["ticket"]["status"] == "created"


# ---------------------------------------------------------------- priority
def test_calm_security_report_is_p1():
    p, _, _ = compute_priority("security", "neutral", 0, 0.3, 0, ["account_compromise"],
                               {"severity": .35, "sentiment": .15, "waiting": .15, "impact": .2, "sla": .15})
    assert p == "P1"


def test_priority_uses_sentiment_waiting_impact(platform):
    w = platform.cfg.get("tickets.priority_weights")
    calm, s1, _ = compute_priority("technical", "neutral", 0, 0.3, 0, [], w)
    angry, s2, _ = compute_priority("technical", "frustrated", 180, 1.0, 0.5, [], w)
    assert s2 > s1 and ["P1", "P2", "P3", "P4"].index(angry) < ["P1", "P2", "P3", "P4"].index(calm)


# ----------------------------------------------------------------- routing
def test_routes_by_skill_and_workload(platform):
    t1 = platform.tickets.create(draft(issue_description="I was charged for order VLT-1001 but no access", order_ids=["VLT-1001"]))
    t2 = platform.tickets.create(draft(customer_id="c2", email="b@example.com", order_ids=["VLT-1002"],
                                       issue_description="Refund not received for order VLT-1002 yet"))
    a1, a2 = t1["ticket"]["assigned_to"], t2["ticket"]["assigned_to"]
    assert {a1, a2} <= {"A1", "A3"} and a1 != a2   # billing skill, load balanced
    tech = platform.tickets.create(draft(customer_id="c3", email="c@example.com"))
    assert tech["ticket"]["assigned_to"] == "A2"


def test_language_preference_in_routing(platform):
    t = platform.tickets.create(draft(language="es", issue_description="Reembolso no recibido para el pedido VLT-3001",
                                      order_ids=["VLT-3001"]))
    assert t["ticket"]["assigned_to"] == "A3"   # billing + Spanish


def test_unavailable_team_falls_back(platform, cfg):
    agents = cfg.get("agents")
    for a in agents:
        if "technical" in a["skills"] and not a.get("on_call"):
            a["available"] = False
    cfg.update("agents", agents)   # runtime availability change
    t = platform.tickets.create(draft())
    assert t["ticket"]["assigned_to"] in ("A3", "A4")   # general support picks it up
    assert "no available 'technical' agent" in t["ticket"]["data"]["routing"]["reason"]
    for a in agents:
        if not a.get("on_call"):
            a["available"] = False
    cfg.update("agents", agents)
    t2 = platform.tickets.create(draft(customer_id="c5", email="e@example.com"))
    assert t2["ticket"]["queue"] in ("waiting_for_team",)
    t3 = platform.tickets.create(draft(customer_id="c6", email="f@example.com",
                                       issue_description="Someone hacked my account and changed my email"))
    assert t3["ticket"]["priority"] == "P1" and t3["ticket"]["queue"] == "on_call"


def test_after_hours_routing(platform, clock):
    clock.set(datetime(2026, 10, 29, 21, 0))   # Thursday 21:00
    normal = platform.tickets.create(draft())
    assert normal["ticket"]["queue"] == "next_business_day"
    assert normal["ticket"]["data"]["routing"]["scheduled_for"].startswith("2026-10-30T09:00")
    urgent = platform.tickets.create(draft(customer_id="c7", email="g@example.com",
                                           issue_description="My account was hacked, unauthorized login from another city"))
    assert urgent["ticket"]["queue"] == "on_call" and urgent["ticket"]["assigned_to"] == "ONCALL"


# --------------------------------------------------------------------- SLA
def test_business_hours_exclude_weekends_and_holidays(cfg):
    cal = BusinessCalendar(cfg)
    tz = __import__("zoneinfo").ZoneInfo("Asia/Kolkata")
    # Fri 30 Oct 17:00 + 24 business hours: Fri 1h, Mon 9h, Tue 9h, Wed 5h -> Wed 4 Nov 14:00
    assert cal.add_business_hours(datetime(2026, 10, 30, 17, 0, tzinfo=tz), 24) == datetime(2026, 11, 4, 14, 0, tzinfo=tz)
    # Mon 9 Nov is a configured holiday: Fri 6 Nov 17:00 + 10h -> Tue 10 Nov 18:00
    assert cal.add_business_hours(datetime(2026, 11, 6, 17, 0, tzinfo=tz), 10) == datetime(2026, 11, 10, 18, 0, tzinfo=tz)
    assert cal.business_hours_between(datetime(2026, 10, 30, 17, 0, tzinfo=tz), datetime(2026, 11, 2, 10, 0, tzinfo=tz)) == 2.0


def test_sla_warning_at_75_percent_and_escalation_on_breach(platform, clock):
    t = platform.tickets.create(draft(issue_description="I paid for order VLT-4001 and I can't access anything",
                                      order_ids=["VLT-4001"], sentiment="frustrated"))
    tid = t["ticket_id"]
    assert t["ticket"]["priority"] == "P2"           # 8 business hours
    clock.set(datetime(2026, 10, 29, 16, 59))
    assert platform.tickets.check_sla() == []
    clock.set(datetime(2026, 10, 29, 17, 0))          # 6h of 8h = 75%
    ev = platform.tickets.check_sla()
    assert ev == [{"ticket_id": tid, "event": "sla_warning", "ratio": 0.75}]
    clock.set(datetime(2026, 10, 30, 9, 59))          # overnight doesn't count: 7h59m
    assert platform.tickets.check_sla() == []
    clock.set(datetime(2026, 10, 30, 10, 0))
    ev = platform.tickets.check_sla()
    assert ev[0]["event"] == "sla_breach"
    after = platform.tickets.get(tid)
    assert after["status"] == "escalated" and after["priority"] == "P1" and after["assigned_to"] == "ONCALL"
    esc = platform.db.one("SELECT * FROM escalations WHERE ticket_id=?", (tid,))
    assert esc["condition"] == "sla_breach" and esc["reason"]


def test_weekend_does_not_consume_sla(platform, clock):
    clock.set(datetime(2026, 10, 30, 16, 0))  # Friday 16:00
    t = platform.tickets.create(draft(order_ids=["VLT-5001"], issue_description="Refund for order VLT-5001 is missing",
                                      sentiment="frustrated"))
    clock.set(datetime(2026, 11, 1, 23, 0))   # Sunday night: only 2 business hours used
    assert platform.tickets.check_sla() == []
    assert platform.tickets.get(t["ticket_id"])["sla_due"].startswith("2026-11-02T15:00")


def test_runtime_sla_change_applies_to_open_tickets(platform, clock, cfg):
    t = platform.tickets.create(draft(order_ids=["VLT-6001"], issue_description="Refund for order VLT-6001 never arrived",
                                      sentiment="frustrated"))
    assert t["ticket"]["priority"] == "P2"
    clock.set(datetime(2026, 10, 29, 14, 0))  # 3h elapsed: fine under 8h
    assert platform.tickets.check_sla() == []
    cfg.update("tickets.sla_hours", {"P1": 2, "P2": 3, "P3": 24, "P4": 48})
    ev = platform.tickets.check_sla()
    assert {e["event"] for e in ev} == {"sla_warning", "sla_breach"}


def test_runtime_holiday_change(platform, clock, cfg):
    clock.set(datetime(2026, 10, 30, 16, 0))
    t = platform.tickets.create(draft(order_ids=["VLT-7001"], issue_description="Refund for order VLT-7001 is missing",
                                      sentiment="frustrated"))
    cfg.update("business_hours.holidays", cfg.get("business_hours.holidays") + ["2026-11-02"])
    platform.tickets.check_sla()
    assert platform.tickets.get(t["ticket_id"])["sla_due"].startswith("2026-11-03T15:00")


# ------------------------------------------------------------ dedup/grouping
def test_duplicate_request_is_merged(platform):
    a = platform.tickets.create(draft(order_ids=["VLT-8001"], issue_description="Refund for order VLT-8001 not received"))
    b = platform.tickets.create(draft(order_ids=["VLT-8001"], issue_description="Still no refund for my order VLT-8001"))
    assert b["status"] == "duplicate" and b["ticket_id"] == a["ticket_id"]
    assert any(e["event"] == "duplicate_request" for e in platform.tickets.get(a["ticket_id"])["events"])
    assert len(platform.tickets.list()) == 1


def test_same_text_duplicate_without_order(platform):
    a = platform.tickets.create(draft())
    b = platform.tickets.create(draft(issue_description="The Power BI video lessons are not loading, error VE-500 again"))
    assert b["status"] == "duplicate" and b["ticket_id"] == a["ticket_id"]


def test_related_issues_grouped_unrelated_separated(platform):
    billing = platform.tickets.create(draft(order_ids=["VLT-9001"], issue_description="Charged for order VLT-9001, need invoice copy"))
    related = platform.tickets.create(draft(order_ids=["VLT-9001"],
                                            issue_description="After paying for VLT-9001 the course videos show error VE-500"))
    assert related["status"] == "created" and related["ticket"]["group_id"] == billing["ticket_id"]
    other = platform.tickets.create(draft(order_ids=["VLT-9555"], issue_description="Refund for a different order VLT-9555"))
    assert other["status"] == "created" and other["ticket"]["group_id"] is None
    # different customers hit by the same error -> incident group
    x = platform.tickets.create(draft(customer_id="z1", email="z1@example.com", error_codes=["VE-500"],
                                      issue_description="VE-500 error on every lesson since morning"))
    y = platform.tickets.create(draft(customer_id="z2", email="z2@example.com", error_codes=["VE-500"],
                                      issue_description="Videos fail with VE-500"))
    assert y["ticket"]["group_id"] == (x["ticket"]["group_id"] or x["ticket_id"])


def test_handoff_summary_is_masked(platform):
    t = platform.tickets.create(draft(phone="+91 98765 43210", order_ids=["VLT-1111"],
                                      issue_description="Order VLT-1111: my card 4111 1111 1111 1111 was charged twice"))
    s = platform.tickets.get(t["ticket_id"])["summary"]
    assert "priya@example.com" not in s and "4111 1111 1111 1111" not in s and "Sharma" not in s
    assert "Priya S." in s and "VLT-1111" in s and "duplicate_payment" in s and "****1111" in s


# ------------------------------------------------------------------ consumer electronics: product safety
@pytest.mark.parametrize("msg", ["The battery of my Galaxy Watch looks swollen",
                                 "my speaker started smoking while charging",
                                 "the charger gave me an electric shock"])
def test_product_safety_hazard_is_answered_and_escalated_at_p1(platform, customer, msg):
    r = platform.chat(customer, msg)
    assert "safety_hazard" in r["risks"]
    r2 = platform.chat(customer, "I'm Rahul Verma, rahul.verma@example.com")
    t = platform.tickets.get(r2["ticket"]["ticket_id"])
    assert t["priority"] == "P1" and t["category"] == "safety"


def test_safety_guide_is_cited_for_a_swollen_battery(platform, customer):
    r = platform.chat(customer, "The battery of my Galaxy Watch looks swollen")
    assert r["answers"][0]["citations"][0]["doc_id"] == "troubleshooting/charging_battery"
    assert "stop using it immediately" in r["reply"]


def test_a_newly_named_product_replaces_the_one_from_earlier_in_the_conversation(platform, customer):
    platform.chat(customer, "Does the Galaxy Watch 3 have GPS?")
    r = platform.chat(customer, "What do customers say about the Koss UR20?")
    assert r["answers"][0]["status"] == "answered"
    assert r["answers"][0]["citations"][0]["doc_id"] == "reviews/koss_ur20"
