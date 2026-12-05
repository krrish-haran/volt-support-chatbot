"""Capability 6 - languages and sessions: detection (incl. mixed/transliterated),
switching, entity preservation, 10+ message context, isolation, low confidence,
typos, multiple requests, corrections, inactivity expiry and 24 h restore."""
import threading

import pytest

from support_platform.language.detect import detect_language
from support_platform.language.normalize import to_pivot
from support_platform.security.rbac import AuthError, Principal


@pytest.mark.parametrize("text,lang", [
    ("Hello, when will my refund be processed?", "en"),
    ("मेरा रिफंड कब आएगा?", "hi"),
    ("mera refund kab aayega bhai?", "hi"),
    ("Hola, ¿cuándo llega mi reembolso?", "es"),
    ("Bonjour, quand vais-je recevoir mon remboursement ?", "fr"),
    ("kripya mujhe warranty ke baare mein batao", "hi"),
    ("necesito ayuda con mi cuenta por favor", "es"),
    ("je ne peux pas accéder à mon compte", "fr"),
])
def test_language_detection(text, lang):
    r = detect_language(text, ["en", "hi", "es", "fr"])
    assert r.language == lang, r


def test_transliterated_and_mixed_language():
    r = detect_language("My refund kab aayega yaar, order abhi tak nahi mila", ["en", "hi", "es", "fr"])
    assert r.is_mixed and {"en", "hi"} <= set(r.shares)
    assert detect_language("mera paisa wapas karo", ["en", "hi", "es", "fr"]).transliterated


def test_entities_preserved_through_normalisation(cfg):
    text = "Hola, soy Priya Sharma, mi pedido VLT-2026-10452 del 12/10/2026 para GW3-101 por Rs 4,999 no funciona"
    pivot, info = to_pivot(text, cfg)
    for keep in ("Priya Sharma", "VLT-2026-10452", "12/10/2026", "GW3-101", "Rs 4,999"):
        assert keep in pivot
    assert "order" in pivot and "not working" in pivot


def test_spelling_errors_handled(platform, customer):
    r = platform.chat(customer, "Wat is the refnd windw for a prodct?")
    assert any(a["status"] == "answered" for a in r["answers"])
    assert "14 days" in r["reply"]
    assert ("refnd", "refund") in [tuple(x) for x in r["spelling_fixes"]]


@pytest.mark.parametrize("msg,lang,expect,heading", [
    ("मेरा रिफंड कब आएगा? रिफंड पॉलिसी क्या है?", "hi", "14 दिनों", "स्रोत:"),
    ("¿Cuál es la política de reembolso?", "es", "14 días", "Fuentes:"),
    ("Quelle est la politique de remboursement ?", "fr", "14 jours", "Sources :"),
    ("refund policy kya hai bhai?", "hi-Latn", "14 din ke andar", "Sources:"),   # Hinglish in, Hinglish out
    # "refund window" phrased the way customers ask it in each language
    ("¿Cuál es el plazo de reembolso?", "es", "14 días", "Fuentes:"),
    ("Quel est le délai de remboursement ?", "fr", "14 jours", "Sources :"),
    ("रिफंड की समय सीमा क्या है?", "hi", "14 दिनों", "स्रोत:"),
])
def test_answers_in_the_customers_language_with_citations(platform, customer, msg, lang, expect, heading):
    """The answer comes from the approved translation of the same policy version, not English text."""
    r = platform.chat(customer, msg)
    assert r["language"] == lang
    assert expect in r["reply"] and heading in r["reply"]
    assert "Customers can return" not in r["reply"]           # no English policy text
    assert r["answers"][0]["citations"][0]["doc_id"] == "policies/refund_policy_2026"


def test_language_switching_within_one_session(platform, customer):
    a = platform.chat(customer, "Hello, what is the return window for a product?")
    b = platform.chat(customer, "Gracias. ¿Y cómo obtengo el certificado del curso de power bi?")
    c = platform.chat(customer, "ok")
    d = platform.chat(customer, "Merci, et pour le certificat data science?")
    assert a["session_id"] == b["session_id"] == c["session_id"] == d["session_id"]
    assert (a["language"], b["language"], c["language"], d["language"]) == ("en", "es", "es", "fr")


def test_low_language_confidence_requests_clarification(platform, customer):
    r = platform.chat(customer, "xqzt vrrk plmn")
    assert "language" in r["reply"].lower() or "idioma" in r["reply"].lower()


def test_low_intent_confidence_requests_clarification(platform, customer):
    r = platform.chat(customer, "it")
    assert "return or refund, payment, delivery, warranty" in r["reply"]


def test_multiple_requests_in_one_message(platform, customer):
    r = platform.chat(customer, "Do you deliver outside India and also do you offer EMI payments?", region="india")
    assert len(r["answers"]) == 2
    assert {a["intent"] for a in r["answers"]} == {"delivery", "emi"}
    assert "Razorpay" in r["reply"] and "7 to 12" in r["reply"]


def test_multiple_requests_hinglish(platform, customer):
    r = platform.chat(customer, "Kya EMI option hai aur warranty kaise milegi?", region="india")
    assert {a["intent"] for a in r["answers"]} == {"emi", "warranty"}


def test_corrected_information_replaces_old_value(platform, customer):
    platform.chat(customer, "My order VLT-2026-11111 has not arrived")
    r = platform.chat(customer, "Sorry, I meant order VLT-2026-22222")
    assert "VLT-2026-22222" in r["reply"]
    state = platform.sessions.get(r["session_id"])["state"]
    assert state["entities"]["order_id"] == "VLT-2026-22222"


def test_ambiguous_follow_up_uses_context(platform, customer):
    r1 = platform.chat(customer, "How much does Volt Care+ cost?")
    assert "Which one" in r1["reply"] and "Galaxy Watch 3" in r1["reply"] and "T7 Shield" in r1["reply"]
    r2 = platform.chat(customer, "the T7")
    assert "data-recovery" in r2["reply"]
    assert r2["resolved_clarification"]["product"] == "t7_shield"


def test_context_retained_for_at_least_10_messages(platform, customer):
    platform.chat(customer, "My name is Leela Menon and my order is VLT-2026-55555")
    for i in range(10):
        r = platform.chat(customer, f"question number {i}: do you deliver outside India?")
    hist = platform.sessions.history(r["session_id"])
    assert len(hist) >= 20  # 10+ turns (user + assistant) available as context
    assert platform.sessions.get(r["session_id"])["state"]["entities"]["order_id"] == "VLT-2026-55555"
    r = platform.chat(customer, "I want to raise a ticket, the invoice download keeps failing, leela@example.com")
    t = platform.tickets.get(r["ticket"]["ticket_id"])
    assert t["data"]["customer"]["name"] == "Leela Menon"   # recalled from 12 turns earlier


def test_simultaneous_sessions_are_isolated(platform):
    errors, results = [], {}

    def worker(i):
        try:
            who = Principal(f"para-{i}", "customer")
            platform.chat(who, f"My name is User{i} Test and my order is VLT-2026-{10000 + i}")
            r = platform.chat(who, "what is the return window for a product?")
            results[i] = platform.sessions.get(r["session_id"])
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    sids = {r["session_id"] for r in results.values()}
    assert len(sids) == 8
    for i, s in results.items():
        assert s["customer_id"] == f"para-{i}"
        assert s["state"]["entities"]["order_id"] == f"VLT-2026-{10000 + i}"


def test_session_belonging_to_other_customer_is_refused(platform, customer, customer2):
    r = platform.chat(customer, "hello")
    with pytest.raises(AuthError):
        platform.chat(customer2, "hello", session_id=r["session_id"])


def test_session_ends_after_30_minutes_inactivity(platform, customer, clock):
    r = platform.chat(customer, "What is the return window for a product?")
    clock.advance(minutes=29)
    assert platform.chat(customer, "ok thanks")["session_id"] == r["session_id"]
    clock.advance(minutes=31)
    assert platform.periodic()["sessions_ended"] == 1
    s = platform.sessions.get(r["session_id"])
    assert s["status"] == "ended" and s["summary"]


def test_return_within_24h_restores_summary(platform, customer, clock):
    r = platform.chat(customer, "My order VLT-2026-77777 has not arrived and I want a refund")
    clock.advance(hours=5)
    r2 = platform.chat(customer, "Hi again")
    assert r2["session_id"] != r["session_id"] and r2["session_event"] == "restored"
    # the earlier context is kept silently (privacy: no history, topics or IDs are dumped into the reply)
    assert "Last time" not in r2["reply"] and "TKT-" not in r2["reply"]
    assert platform.sessions.get(r2["session_id"])["state"]["entities"]["order_id"] == "VLT-2026-77777"


def test_return_after_24h_starts_new_session(platform, customer, clock):
    platform.chat(customer, "My order VLT-2026-88888 has not arrived")
    clock.advance(hours=25)
    r2 = platform.chat(customer, "Hello")
    assert r2["session_event"] == "expired_new"
    assert "Welcome back" not in r2["reply"]
    assert "order_id" not in platform.sessions.get(r2["session_id"])["state"]["entities"]


def test_session_timings_are_configurable(platform, customer, clock, cfg):
    cfg.update("sessions.inactivity_minutes", 10)
    cfg.update("sessions.restore_within_hours", 1)
    r = platform.chat(customer, "return window for a product?")
    clock.advance(minutes=11)
    r2 = platform.chat(customer, "hello again")
    assert r2["session_id"] != r["session_id"] and r2["session_event"] == "restored"
    clock.advance(hours=2)
    assert platform.chat(customer, "hello")["session_event"] == "expired_new"


def test_supported_languages_configurable(platform, customer, cfg):
    cfg.update("languages.supported", ["en", "es"])
    r = platform.chat(customer, "Bonjour, quelle est la politique de remboursement ?")
    assert r["language"] in ("en", "es")   # French disabled -> not used for replies


def test_context_minimum_enforced(cfg):
    with pytest.raises(ValueError):
        cfg.update("sessions.context_messages", 5)


# ---- regressions found while probing with unseen inputs
@pytest.mark.parametrize("prev,msg,lang", [
    ("Bonjour", "¿Ofrecen pagos a plazos?", "es"),
    ("Bonjour", "password reset link expired", "en"),
    ("Hola", "Comment télécharger mon certificat ? Le bouton est grisé", "fr"),
])
def test_language_switch_without_lexicon_overlap(platform, customer, prev, msg, lang):
    platform.chat(customer, prev)
    assert platform.chat(customer, msg)["language"] == lang


def test_missing_info_request_not_repeated_every_turn(platform, customer):
    r1 = platform.chat(customer, "I want to speak to a human")
    assert "still need" in r1["reply"]
    r2 = platform.chat(customer, "what is the return window for a product?")
    assert "still need" not in r2["reply"] and "14 days" in r2["reply"]
    r3 = platform.chat(customer, "I'm Ana Costa, ana@example.com")
    assert r3["ticket"] and r3["ticket"]["status"] == "created"


def test_translated_troubleshooting_query(platform, customer):
    r = platform.chat(customer, "No puedo descargar mi factura, el botón está gris")
    assert r["answers"][0]["citations"][0]["doc_id"] == "troubleshooting/invoice_download"


@pytest.mark.parametrize("text", ["someone changed my email", "my bag was packed", "the player shows an error",
                                  "the police called", "please protect my data"])
def test_spelling_correction_leaves_real_words_alone(text):
    """Only misspellings are corrected: a real word is never turned into a nearby domain word."""
    from support_platform.language.normalize import to_pivot
    pivot, info = to_pivot(text)
    assert pivot == text and info["spelling_fixes"] == []
