"""End-to-end: the original chatbot behaviour still works, and full support
journeys run across all six capabilities."""
import importlib

import pytest
from fixtures_media import invoice_png

from support_platform.security.rbac import Principal

ORIGINAL_SAMPLE_QUESTIONS = [  # the sample questions in the README
    ("Do you deliver outside India and also do you offer EMI payments?", ["7 to 12", "EMI"]),
    ("Which monitor has a 144Hz refresh rate?", ["144Hz"]),
    ("I've a MAC computer. Is the Samsung T7 Shield compatible with it?", ["Mac"]),
    ("How do I pair my Bluetooth earbuds?", ["pairing mode"]),
]


@pytest.mark.parametrize("question,expect", ORIGINAL_SAMPLE_QUESTIONS)
def test_original_sample_questions_still_answered(platform, customer, question, expect):
    r = platform.chat(customer, question)
    answered = [a for a in r["answers"] if a["status"] == "answered"]
    assert answered, r["reply"]
    for e in expect:
        assert e.lower() in r["reply"].lower()
    assert "Sources:" in r["reply"]


def test_question_outside_kb_still_says_it_does_not_know(platform, customer):
    # original prompt: 'If the answer is not found in the context, kindly state "I don't know."'
    r = platform.chat(customer, "Who won the cricket world cup?")
    assert r["answers"][0]["status"] in ("no_evidence", "out_of_scope") and "Sources:" not in r["reply"]
    r = platform.chat(customer, "Do you sell refrigerators?")
    assert r["answers"][0]["status"] == "not_in_catalog" and "refrigerators" in r["reply"]
    r = platform.chat(customer, "What is the price of the iPhone 15 Pro?")
    assert r["answers"][0]["status"] == "not_in_catalog" and "iPhone 15" in r["reply"] and "won't guess" in r["reply"]


def test_original_langchain_helper_contract(platform, monkeypatch):
    import langchain_helper
    importlib.reload(langchain_helper)
    monkeypatch.setattr(langchain_helper, "_platform", platform)
    out = langchain_helper.create_vector_db()
    assert out["activated"] == 1
    chain = langchain_helper.get_qa_chain()
    resp = chain("Is cash on delivery available?")
    assert set(resp) >= {"result", "source_documents", "query"}
    assert resp["source_documents"][0].metadata["doc_id"] == "faq/volt_faq"


def test_full_journey_duplicate_payment_with_invoice(platform, customer):
    r1 = platform.chat(customer, "Hi, I was charged twice for order VLT-2026-10452!")
    assert "duplicate_payment" in r1["risks"] and "5 business days" in r1["reply"]
    assert r1["ticket"] is None and "name" in r1["reply"]           # asks for missing info
    r2 = platform.chat(customer, "I'm Priya Sharma, priya.sharma@example.com",
                       upload={"filename": "invoice.png", "data": invoice_png()})
    assert r2["upload"]["status"] == "consistent"
    t = platform.tickets.get(r2["ticket"]["ticket_id"])
    assert t["category"] == "billing" and t["priority"] in ("P1", "P2")
    assert t["data"]["evidence"][0]["verified"]["order_ids"] == ["VLT-2026-10452"]
    assert "priya.sharma@example.com" not in t["summary"]
    # repeat request -> duplicate, not a second ticket
    r3 = platform.chat(customer, "I want to raise a complaint, still no refund for the double charge on VLT-2026-10452")
    assert len(platform.tickets.list()) == 1 or r3["ticket"]["status"] == "duplicate"


def test_full_journey_multilingual_unresolved_to_ticket(platform, customer):
    platform.chat(customer, "Hola, soy Diego Ruiz, diego@example.com")
    r = platform.chat(customer, "¿Cuál es el precio de un Tesla en Alemania?")
    assert r["answers"][0]["status"] in ("no_evidence", "not_in_catalog")
    r = platform.chat(customer, "¿Y el horario de la tienda física en Madrid?")
    # unanswered questions alone are not a support problem: no ticket, the customer is offered an agent instead
    assert r["ticket"] is None and r["language"] == "es"
    r = platform.chat(customer, "Sí, quiero hablar con una persona")
    assert r["ticket"] is not None and r["language"] == "es"


def test_agent_sees_internal_policy_customer_does_not(platform, customer):
    q = "What are the goodwill refund exception rules for agents?"
    assert "21 days" not in platform.chat(customer, q)["reply"]
    assert "21 days" in platform.chat(Principal("agent-1", "agent"), q)["reply"]


def test_monitoring_tracks_latency_failures_confidence_escalations(platform, customer):
    platform.chat(customer, "What is the return window for a product?")
    platform.chat(customer, "I was charged twice for order VLT-2026-1")
    m = platform.monitoring(60)
    assert m["requests"] >= 2 and m["latency_ms"]["p95"] > 0
    assert m["escalations"] >= 1 and m["escalation_rate"] > 0
    assert m["retrieval_confidence"]["mean"] > 0
