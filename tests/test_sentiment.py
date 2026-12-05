"""Capability 5 - multilingual sentiment, tone, and escalation (sarcasm, calm
high-risk complaints, repeated negativity, after-hours queues, 15-minute
unresolved negativity, simulated time changes)."""
from datetime import datetime

import pytest

from support_platform.sentiment.analyzer import SentimentAnalyzer

A = SentimentAnalyzer()


@pytest.mark.parametrize("text,label", [
    ("Thanks a lot, the certificate download worked perfectly!", "positive"),
    ("What time does the live session start?", "neutral"),
    ("The course content is poor and the quizzes are wrong.", "negative"),
    ("This is the THIRD time I am asking!!! Still not working.", "frustrated"),
    ("Please help urgently, my exam is tomorrow and I cannot access the course", "urgent"),
    ("Oh great, the video crashed again. Just perfect 🙄", "sarcastic"),
    ("Wow, thanks a lot for nothing", "sarcastic"),
    ("Amazing support, only waited 3 weeks for a reply", "sarcastic"),
    # multilingual
    ("bahut badhiya course hai, dhanyavaad", "positive"),
    ("kitni baar bolna padega, abhi tak refund nahi mila", "frustrated"),
    ("मेरा वीडियो काम नहीं कर रहा, बहुत खराब", "negative"),
    ("Necesito ayuda urgente, inmediatamente", "urgent"),
    ("Genial, otra vez no funciona el video", "sarcastic"),
    ("C'est encore en panne, j'en ai marre", "frustrated"),
    ("Merci beaucoup, c'est parfait", "positive"),
])
def test_sentiment_labels(text, label):
    r = A.analyze_message(text)
    assert r.label == label, (text, r.scores, r.signals)
    assert 0.0 < r.confidence <= 1.0
    assert abs(sum(r.scores.values()) - 1.0) < 0.01


def test_history_is_considered():
    hist = [{"sentiment": "frustrated"}, {"sentiment": "negative"}]
    r = A.analyze("It is still not working", hist)
    assert r.label == "frustrated" and r.negative_streak >= 3
    assert r.conversation_label in ("frustrated", "negative")


def test_calm_high_risk_complaint_escalates(platform, customer):
    r = platform.chat(customer, "Hello. I noticed a login I did not make on my account yesterday. "
                                "My name is Meera Iyer, meera.iyer@example.com")
    assert r["sentiment"]["label"] == "neutral"       # calm tone...
    assert r["risks"] == ["account_compromise"]        # ...but high risk
    esc = r["escalations"][0]
    assert esc["condition"] == "high_risk:account_compromise" and esc["reason"] and esc["summary"]
    assert r["ticket"]["priority"] == "P1"
    row = platform.db.one("SELECT * FROM escalations WHERE session_id=?", (r["session_id"],))
    assert row["reason"] and row["condition"] and row["summary"] and row["ticket_id"] == r["ticket"]["ticket_id"]


@pytest.mark.parametrize("msg,risk", [
    ("I was charged twice for order VLT-2026-30001", "duplicate_payment"),
    ("If this is not refunded I will take legal action and go to consumer court", "legal_threat"),
    ("Mi cuenta fue hackeada", "account_compromise"),
    ("mera paisa do baar kat gaya", "duplicate_payment"),
    ("On m'a débité deux fois", "duplicate_payment"),
])
def test_high_risk_detected_in_any_language(platform, customer, msg, risk):
    r = platform.chat(customer, msg)
    assert risk in r["risks"]
    assert any(e["condition"] == f"high_risk:{risk}" for e in r["escalations"])


def test_repeated_negative_messages_escalate(platform, customer):
    platform.chat(customer, "My name is Kiran Das, kiran@example.com")
    platform.chat(customer, "My new laptop is not working, the screen is broken and useless")   # a real support problem
    r2 = platform.chat(customer, "Still not working, this is terrible")
    assert not any(e["condition"] == "repeated_negative" for e in r2["escalations"])
    r3 = platform.chat(customer, "Again the same problem, I am fed up")
    assert any(e["condition"] == "repeated_negative" for e in r3["escalations"])
    assert r3["ticket"] is not None


def test_sarcasm_counts_as_negative_for_escalation(platform, customer):
    platform.chat(customer, "I'm Sam Roy, sam@example.com")
    platform.chat(customer, "Oh great, my new laptop is not working again 🙄")
    platform.chat(customer, "Wow, thanks a lot for nothing")
    r = platform.chat(customer, "Just perfect, still broken")
    assert any(e["condition"] == "repeated_negative" for e in r["escalations"])


def test_urgent_complaint_after_hours_goes_to_on_call(platform, customer, clock):
    clock.set(datetime(2026, 10, 29, 22, 30))
    r = platform.chat(customer, "URGENT please help immediately, my exam is tomorrow and the course videos are "
                                "not working. I'm Nisha Gupta, nisha@example.com")
    esc = r["escalations"][0]
    assert esc["queue"] == "on_call" and esc["urgent"]
    assert "on-call" in r["reply"]


def test_normal_complaint_after_hours_scheduled_next_working_day(platform, customer, clock):
    clock.set(datetime(2026, 10, 30, 19, 0))  # Friday evening -> next working day is Monday
    r = platform.chat(customer, "My new laptop is not working properly, this is disappointing. "
                                "I'm Omar Khan, omar@example.com")
    esc = r["escalations"][0]
    assert esc["condition"] == "after_hours_complaint" and esc["queue"] == "next_business_day"
    assert esc["scheduled_for"].startswith("2026-11-02T09:00")
    assert "Mon 02 Nov" in r["reply"]


def test_negative_conversation_unresolved_15_minutes_escalates(platform, customer, clock):
    r = platform.chat(customer, "The certificate page is not working, this is bad")
    sid = r["session_id"]
    clock.advance(minutes=14)
    assert platform.periodic()["negative_timeouts"] == 0
    clock.advance(minutes=2)
    assert platform.periodic()["negative_timeouts"] == 1
    rows = platform.db.query("SELECT * FROM escalations WHERE session_id=? AND condition='unresolved_negative_timeout'", (sid,))
    assert len(rows) == 1 and "16 min" in rows[0]["reason"] and rows[0]["summary"]
    assert platform.periodic()["negative_timeouts"] == 0   # recorded once


def test_resolved_conversation_does_not_escalate(platform, customer, clock):
    platform.chat(customer, "The certificate page is not working, this is bad")
    clock.advance(minutes=5)
    platform.chat(customer, "Thanks, it works now!")
    clock.advance(minutes=20)
    assert platform.periodic()["negative_timeouts"] == 0


def test_simulated_time_jump_over_weekend(platform, customer, clock):
    clock.set(datetime(2026, 10, 30, 17, 50))  # Friday, 10 min before close
    platform.chat(customer, "Video lessons are broken again, this is annoying")
    clock.set(datetime(2026, 10, 30, 18, 10))  # 20 min later, now after hours
    platform.periodic()
    row = platform.db.one("SELECT * FROM escalations WHERE condition='unresolved_negative_timeout'")
    assert row["queue"] == "next_business_day" and row["scheduled_for"].startswith("2026-11-02T09:00")


def test_tone_changes_but_policy_does_not(platform, customer, customer2):
    calm = platform.chat(customer, "What is the refund window for a course?")
    angry = platform.chat(customer2, "This is ridiculous, I'm fed up! What is the refund window for a course?")
    assert calm["answers"][0]["citations"] == angry["answers"][0]["citations"]
    assert "14 days" in calm["reply"] and "14 days" in angry["reply"]
    assert angry["tone"] == "apologetic" and angry["reply"].startswith("I'm sorry")
    assert not calm["reply"].startswith("I'm sorry")


@pytest.mark.parametrize("msg", [
    "Hi. I think someone else logged into my account yesterday and changed my email address.",
    "Somebody reset my password last night, it wasn't me.",
    "I didn't change my email but it was changed this morning.",
])
def test_calm_account_takeover_wordings_escalate(platform, customer, msg):
    """Calm, polite reports of a takeover are still account compromise, and get no unrelated policy answer."""
    r = platform.chat(customer, msg)
    assert "account_compromise" in r["risks"]
    assert r["escalations"][0]["condition"] == "high_risk:account_compromise"
    assert "refund" not in r["reply"].lower()


@pytest.mark.parametrize("msg", [
    "What is the refund policy for a duplicate payment?",
    "waht is teh refnd polcy for duplcate paymnt?",
])
def test_policy_question_about_duplicate_payments_is_answered_not_escalated(platform, customer, msg):
    """A general policy question names no event that happened to the customer: answer it, open no ticket."""
    r = platform.chat(customer, msg)
    assert r["risks"] == [] and r["escalations"] == [] and r["ticket"] is None
    assert "5 business days" in r["reply"]


def _mood_request_fake(monkeypatch, seen):
    import requests

    class Resp:
        status_code, headers, text = 200, {}, ""

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "frustrated"}}]}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.append({**json, "_timeout": timeout})
        return Resp()
    monkeypatch.setattr(requests, "post", fake_post)


def test_mood_uses_small_reasoning_model_with_room_to_think(platform, monkeypatch):
    """Groq retired llama-3.1-8b-instant for this key: the mood model is openai/gpt-oss-20b. A reasoning model
    needs max_tokens for its thinking (max_tokens=5 gives an empty reply), so effort is low and reasoning hidden."""
    from support_platform.rag.llm import OpenAICompatibleLLM
    assert platform.cfg.get("sentiment.llm_model") == "openai/gpt-oss-20b"
    seen = []
    _mood_request_fake(monkeypatch, seen)
    platform.set_llm(OpenAICompatibleLLM("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "k", name="groq"))
    res = platform.sentiment.analyze_message("This is the third time my speaker died, I am furious!")
    assert res.label == "frustrated"
    assert "decided by: LLM with retrieved examples" in res.signals
    mood = [b for b in seen if b["model"] == "openai/gpt-oss-20b"][0]
    assert mood["reasoning_effort"] == "low" and mood["reasoning_format"] == "hidden"
    assert mood["max_tokens"] == 300 and mood["_timeout"] == 15


def test_mood_live_groq_if_key_set():
    """Opt-in: the real Groq mood model (runs only when GROQ_API_KEY is set, e.g. RUN_ALL_CHECKS.bat)."""
    import os
    import pytest
    if not os.environ.get("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY not set")
    from support_platform.rag.llm import OpenAICompatibleLLM
    from support_platform.sentiment.analyzer import SentimentAnalyzer
    big = OpenAICompatibleLLM("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", os.environ["GROQ_API_KEY"], name="groq")
    small = OpenAICompatibleLLM(big.base_url, "openai/gpt-oss-20b", big.api_key, 0.0, 15, max_tokens=300,
                                extra={"reasoning_effort": "low", "reasoning_format": "hidden"}, name="groq-mood")
    a = SentimentAnalyzer(llm=small)
    res = a.analyze_message("This is the third time my speaker died, I am furious!")
    assert res.label == "frustrated" and "decided by: LLM with retrieved examples" in res.signals
