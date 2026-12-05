"""The ten customer-support features: multi-turn issue memory, symptom diagnosis, safety guardrails, evidence
confidence, cross-document answers, knowledge-gap log, escalation, multilingual, voice and feedback."""
from pathlib import Path

import pytest

from support_platform.diagnosis import Diagnoser
from support_platform import voice

ROOT = Path(__file__).resolve().parents[1]


def test_every_diagnosis_cause_points_to_a_real_manual_section():
    d = Diagnoser()
    assert len(d.flows) >= 10
    assert d.validate(ROOT / "knowledge_base" / "incoming") == []
    for f in d.flows:   # every option can be chosen by its own wording and by its number
        for node in f["nodes"].values():
            for i, o in enumerate(node["options"]):
                assert d.pick(o["label"], node) is o
                assert d.pick(str(i + 1), node) is o


@pytest.mark.parametrize("text,product,flow", [
    ("My JBL Flip 4 keeps disconnecting", "jbl_flip_4", "audio_disconnect"),   # group from the catalogue category
    ("my earbuds keep cutting out", None, "audio_disconnect"),                   # group from the words used
    ("my router has no internet", None, "network_no_internet"),
    ("my monitor is stuck at 60hz", None, "display_flicker"),
    ("which monitor has a 144hz refresh rate?", None, None),
    ("my wyze cam is offline", None, "camera_offline"),
    ("refund for my speaker", None, None),
])
def test_symptoms_are_matched_to_flows(text, product, flow):
    f = Diagnoser().match(text, product)
    assert (f or {}).get("id") == flow


def test_diagnosis_narrows_down_then_moves_to_next_cause(platform, customer):
    r = platform.chat(customer, "My JBL Flip 4 keeps disconnecting")
    assert r["answers"][0]["status"] == "answered"
    assert "To narrow it down" in r["reply"] and r["quick_replies"] and r["awaiting"] == "diagnose"
    assert r["issue"]["symptom"] == "audio keeps disconnecting" and r["issue"]["status"] == "open"
    r = platform.chat(customer, "2")              # "with every device I try"
    assert "Most likely cause" in r["reply"]
    docs = {c["doc_id"] for a in r["answers"] for c in a["citations"]}
    # cross-document: the manual's fix and the warranty policy for a fault that remains
    assert docs == {"troubleshooting/audio_devices", "policies/warranty_policy"}
    assert "factory settings" in r["reply"] and "warranty ticket" in r["reply"]
    assert r["awaiting"] == "diagnose_check"
    r = platform.chat(customer, "no, still the same")
    assert "Next most likely cause" in r["reply"]
    assert r["issue"]["causes_checked"][0].startswith("the speaker")
    rows = platform.db.query("SELECT solved, flow FROM feedback")
    assert rows and rows[-1]["solved"] == 0 and rows[-1]["flow"] == "audio_disconnect"


def test_details_in_the_first_message_skip_the_question(platform, customer):
    r = platform.chat(customer, "My Samsung T7 Shield is not showing up on my Mac")
    assert "Most likely cause" in r["reply"] and "exFAT" in r["reply"]
    assert r["answers"][0]["citations"][0]["doc_id"] == "troubleshooting/storage_devices"
    r = platform.chat(customer, "yes")
    assert "solved" in r["reply"] and r["issue"]["status"] == "solved"
    assert platform.db.query("SELECT solved FROM feedback")[-1]["solved"] == 1


def test_all_causes_tried_offers_a_ticket_with_the_diagnosis(platform, customer):
    platform.chat(customer, "my watch won't sync")          # answered straight from "won't sync"
    platform.chat(customer, "no")
    platform.chat(customer, "no")
    r = platform.chat(customer, "no")
    assert "ticket" in r["reply"] and r["awaiting"] == "confirm"
    st = platform.sessions.get(r["session_id"])["state"]
    assert st["issue"]["status"] == "unresolved" and len(st["issue"]["tried"]) == 3


def test_safety_hazard_gets_safety_steps_first_and_a_priority_escalation(platform, customer):
    r = platform.chat(customer, "My power strip is sparking and smells like burning")
    assert "Safety first" in r["reply"]
    assert "unplug" in r["reply"] and "do not use it again" in r["reply"]
    assert any(c["doc_id"] == "troubleshooting/electrical_safety" for a in r["answers"] for c in a["citations"])
    assert r["escalations"] and r["escalations"][0]["condition"].endswith("safety_hazard")
    assert "Are you asking about" not in r["reply"]


def test_swollen_battery_is_a_hazard(platform, customer):
    r = platform.chat(customer, "the battery of my galaxy watch looks swollen")
    assert "Safety first" in r["reply"] and "stop using" in r["reply"].lower()


def test_evidence_confidence_on_every_answer(platform, customer):
    r = platform.chat(customer, "What is the return window?")
    ev = r["answers"][0]["evidence"]
    assert ev["level"] in ("strong", "moderate", "limited") and ev["sources"] >= 1
    r = platform.chat(customer, "What is the weather in Delhi today?")
    assert r["answers"][0]["evidence"]["level"] == "none"


def test_feedback_buttons_are_recorded(platform, customer):
    platform.chat(customer, "What is the return window?")
    r = platform.feedback(customer, True)
    assert "glad" in r["reply"].lower()
    r = platform.feedback(customer, False)
    assert "agent" in r["reply"] and r["awaiting"] == "confirm"
    assert [x["solved"] for x in platform.db.query("SELECT solved FROM feedback ORDER BY id")] == [1, 0]


def test_unanswerable_questions_are_logged_as_knowledge_gaps(platform, customer):
    platform.chat(customer, "Do you sell drones?")
    gaps = platform.db.query("SELECT question, status FROM unanswered")
    assert gaps and "drones" in gaps[-1]["question"].lower()


def test_compound_question_is_answered_from_two_documents(platform, customer):
    r = platform.chat(customer, "My T7 Shield is not detected by my laptop, is it covered by warranty?")
    docs = {c["doc_id"] for a in r["answers"] for c in a["citations"]}
    assert "troubleshooting/storage_devices" in docs and "policies/warranty_policy" in docs


def test_voice_without_an_engine_says_so(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    import builtins
    real = builtins.__import__

    def no_fw(name, *a, **k):
        if name == "faster_whisper":
            raise ImportError
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_fw)
    assert voice.available() is None
    with pytest.raises(voice.VoiceUnavailable):
        voice.transcribe(b"RIFF....WAVE")


def test_voice_transcript_goes_through_the_normal_pipeline(monkeypatch, platform, customer):
    monkeypatch.setattr(voice, "transcribe", lambda data, name="q.wav": {"text": "my router has no internet",
                                                                         "language": "en", "engine": "test"})
    text = voice.transcribe(b"audio")["text"]
    r = platform.chat(customer, text)
    assert r["answers"][0]["citations"][0]["doc_id"] == "troubleshooting/network_devices"


def test_mood_is_read_by_retrieval_not_by_word_counts():
    from support_platform.sentiment.analyzer import SentimentAnalyzer
    r = SentimentAnalyzer().analyze_message("Amazing support, only waited 3 weeks for a reply")
    assert r.label == "sarcastic"
    assert r.signals[0] == "decided by: retrieval vote"
    assert any(s.startswith("retrieved: sarcastic") for s in r.signals[1:4])   # nearest labelled examples


def test_mood_classifier_on_held_out_messages():
    import json
    from support_platform.sentiment.analyzer import SentimentAnalyzer
    items = json.loads((ROOT / "tests" / "eval" / "sentiment_heldout.json").read_text(encoding="utf-8"))["items"]
    a = SentimentAnalyzer()
    acc = sum(a.analyze_message(t).label == g for t, g in items) / len(items)
    assert acc >= 0.7, acc


def test_mood_uses_the_llm_with_retrieved_examples_when_configured():
    from support_platform.sentiment.analyzer import SentimentAnalyzer
    seen = {}

    class FakeLLM:
        def chat(self, messages):
            seen["prompt"] = messages[0]["content"]
            return "urgent"
    a = SentimentAnalyzer(llm=FakeLLM())
    r = a.analyze_message("please sort this out before my flight tonight")
    assert r.label == "urgent" and r.signals[0] == "decided by: LLM with retrieved examples"
    assert "Similar messages retrieved from our labelled examples" in seen["prompt"] and "->" in seen["prompt"]
    from support_platform.sentiment import rag_classifier
    rag_classifier.shared().llm = None


def test_warranty_and_paid_plan_are_never_mixed(platform, customer):
    r = platform.chat(customer, "How long is the warranty for the Samsung T7 Shield?")
    docs = [c["doc_id"] for a in r["answers"] for c in a["citations"]]
    assert "product/volt_care_t7_shield" not in docs and "$12.99" not in r["reply"]
    r = platform.chat(customer, "Does the warranty cover accidental damage on my Galaxy Watch 3?")
    assert "not covered by the warranty" in r["reply"]
    assert "not part of the warranty" in r["reply"] and "$19.99" in r["reply"]   # the plan, clearly labelled


def test_money_back_means_refund(platform, customer):
    r = platform.chat(customer, "Can I get my money back if I don't like the speaker?")
    assert r["answers"][0]["status"] == "answered" and "14 days" in r["reply"]


def test_questions_outside_the_documents_are_declined_not_clarified(platform, customer):
    for q in ("How do I install Windows 11 on my desktop PC?", "What is your stock price?"):
        r = platform.chat(customer, q)
        assert r["answers"][0]["status"] == "no_evidence", q
        assert "Which one do you mean" not in r["reply"] and "Are you asking about" not in r["reply"]


def test_chunks_end_at_sentence_boundaries():
    """No chunk is cut mid-thought: paragraphs stay whole, a long paragraph is split between sentences."""
    import re
    from support_platform.kb.documents import chunk_document, load_document
    root = ROOT / "knowledge_base" / "incoming"
    total = cut = 0
    for p in sorted(root.rglob("*.md")):
        if "translations" in p.parts:
            continue
        for c in chunk_document(load_document(p, root)):
            total += 1
            cut += not re.search(r"[.!?)\"'%]\s*$", c.text.strip())
    assert total > 2000 and cut / total < 0.005, (cut, total)   # only single sentences longer than a chunk


def test_only_relevant_history_reaches_the_answer_prompt(platform):
    hist = [{"role": "user", "text": f"filler message {i}"} for i in range(20)]
    hist[2] = {"role": "user", "text": "my JBL Flip 4 battery dies fast"}
    hist[3] = {"role": "user", "text": "what is the price of the Galaxy Watch 3"}
    kept = platform._relevant_history(hist, "is the flip 4 waterproof?", "jbl_flip_4")
    texts = [m["text"] for m in kept]
    assert "my JBL Flip 4 battery dies fast" in texts            # same product, older: kept
    assert "what is the price of the Galaxy Watch 3" not in texts  # another product: left out
    assert texts[-6:] == [m["text"] for m in hist[-6:]]            # the last turns always


def test_every_question_is_logged_with_its_retrieval(platform, customer):
    platform.chat(customer, "What is the return window?")
    row = platform.db.query("SELECT * FROM qa_log ORDER BY id DESC LIMIT 1")[0]
    assert row["status"] == "answered" and "refund_policy_2026" in row["cited"] and row["retrieved"].startswith("[")


def test_question_type_routes_the_prompt():
    from support_platform.rag.assistant import question_type
    from support_platform.rag.prompts import build_messages
    assert question_type("Which is cheaper, the JBL Flip 4 or the JBL Charge 3?") == "comparison"
    assert question_type("How do I pair my earbuds?") == "howto"
    assert question_type("What is the return window?") == "policy"
    msgs = build_messages("q", ["s"], qtype="comparison")
    assert "QUESTION TYPE: a comparison" in msgs[-1]["content"]


def test_query_is_rewritten_by_the_llm_only_when_retrieval_finds_nothing(platform, customer):
    calls = []

    class FakeLLM:
        model, name = "fake", "fake"

        def chat(self, messages):
            calls.append(messages[-1]["content"])
            return "refund policy return window"

        def generate(self, question, sources, tone="neutral", language="en", history=None, qtype=None):
            return "Customers can return a product for a full refund within 14 days of delivery if it is unused. [1]"
    a = platform.assistant()
    a.llm = FakeLLM()
    try:
        from datetime import date
        r = a.answer("can I hand the thingy back and get my cash", customer, date(2026, 10, 29))
        assert r.trace.get("query_rewrite") == "refund policy return window" and r.status == "answered"
        assert "14 days" in r.answer
    finally:
        a.llm = None


@pytest.mark.parametrize("failure", ["timeout", "rate_limit", "offline", "empty"])
def test_model_failures_fall_back_to_the_checked_quote_never_crash(platform, customer, monkeypatch, failure):
    """Demo-proofing: Groq timing out, rate-limiting (429), no internet, or an empty reply."""
    import requests
    from support_platform.rag.llm import OpenAICompatibleLLM

    class Resp:
        status_code = 429

        def raise_for_status(self):
            raise requests.HTTPError("429 Too Many Requests")

        def json(self):
            return {"choices": [{"message": {"content": ""}}]}

    def fake_post(*a, **k):
        if failure == "timeout":
            raise requests.Timeout("read timed out")
        if failure == "offline":
            raise requests.ConnectionError("no internet")
        if failure == "rate_limit":
            return Resp()
        r = Resp()
        r.status_code = 200
        r.raise_for_status = lambda: None
        return r
    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    import time as _t
    monkeypatch.setattr(_t, "sleep", lambda s: None)
    platform.set_llm(OpenAICompatibleLLM("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "test-key", name="groq"))
    r = platform.chat(customer, "What is the return window?")
    assert r["answers"][0]["status"] == "answered" and "14 days" in r["reply"]
    assert r["answers"][0]["generator"] == "extractive (answer model unavailable)"
    assert "Traceback" not in r["reply"] and "error" not in r["reply"].lower()
    r = platform.chat(customer, "¿Cuál es el plazo de devolución?")          # translation path fails too
    assert r["answers"][0]["status"] == "answered" and "14" in r["reply"]


@pytest.mark.parametrize("question", ["what is hypothesis testing", "What is the capital of France?",
                                      "write me a poem about love", "how to cook pasta"])
def test_off_topic_questions_get_a_clear_guardrail_and_never_a_ticket(platform, customer, question):
    for _ in range(3):                                   # asking again (even annoyed) never turns into a ticket
        r = platform.chat(customer, question + "?? answer me!!")
        assert "I'm here to help with Volt products and services" in r["reply"]
        assert "can't help with that" in r["reply"] and "connect you" not in r["reply"]
        assert "sorry" not in r["reply"].lower()
        assert not r.get("ticket")
    assert not platform.db.query("SELECT ticket_id FROM tickets")


def test_store_questions_are_not_treated_as_off_topic(platform, customer):
    for q in ("Do you have a store in Mumbai's Phoenix Mall?", "What are your opening hours?",
              "How do I install Windows 11 on my desktop PC?", "Do you sell refrigerators?"):
        assert "can't help with that" not in platform.chat(customer, q)["reply"], q


def test_a_genuine_problem_still_raises_a_ticket(platform, customer):
    r = platform.chat(customer, "I was charged twice for order VLT-2026-10452, please fix this")
    assert r.get("ticket") or "ticket" in r["reply"].lower() or "agent" in r["reply"].lower()


def test_round_the_clock_support_in_the_app_settings():
    """The shipped settings keep support open 24/7 (no 'outside business hours' replies) and never open a
    ticket just because questions went unanswered."""
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "settings.yaml").read_text(encoding="utf-8"))
    assert len(cfg["business_hours"]["workdays"]) == 7 and not cfg["business_hours"]["holidays"]
    assert cfg["tickets"]["unanswered_before_ticket"] == 0
