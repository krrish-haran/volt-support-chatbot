"""Answers are produced in the customer's language - not only the interface.
Covers the multilingual cases in the brief (Phase 4): Hindi, Hinglish, switching,
explicit requests ("in simple English"), "explain this" follow-ups, saved
preferences, and that every FAQ answer has an approved translation."""
import re

import pytest

from support_platform.language.choice import explicit_language, is_referential
from support_platform.rag.llm import LLMUnavailable, translate_with_llm
from support_platform.security.rbac import Principal

DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def chat(platform, who, text):
    return platform.chat(Principal(who, "customer"), text)


def english_words(text):
    return len(re.findall(r"\b(the|you|your|is|are|and|of|to|can|this)\b", text.lower()))


# ------------------------------------------------------------ language of the answer
def test_hindi_question_gets_a_hindi_answer(platform):
    r = chat(platform, "m1", "क्या आपके प्रोडक्ट असली हैं?")
    assert r["language"] == "hi" and r["answers"][0]["status"] == "answered"
    body = r["reply"].split("\n\n")[0]
    assert DEVANAGARI.search(body) and english_words(body) <= 1
    assert "स्रोत:" in r["reply"] and "केवल अंग्रेज़ी" not in r["reply"]


def test_hinglish_question_gets_a_natural_hinglish_answer(platform):
    r = chat(platform, "m2", "Kya aapke products asli hain?")
    assert r["language"] == "hi-Latn"
    body = r["reply"].split("\n\n")[0]
    assert not DEVANAGARI.search(r["reply"])                     # Hinglish stays in Latin script
    assert "Haan" in body and "warranty" in body                  # Hindi grammar, everyday English terms kept
    assert "Volt buys every product" not in body


def test_hinglish_policy_answer_keeps_technical_terms(platform):
    r = chat(platform, "m3", "EMI option hai kya?")
    assert r["language"] == "hi-Latn"
    assert "EMI" in r["reply"] and ("Razorpay" in r["reply"] or "PayPal" in r["reply"])
    assert "Sources:" in r["reply"] and "laagu" in r["reply"]


@pytest.mark.parametrize("msg,lang,expect", [
    ("¿Tienen pago contra reembolso?", "es", "$250"),
    ("Est-ce que le paiement à la livraison est disponible ?", "fr", "paiement à la livraison est disponible"),
    ("क्या कैश ऑन डिलीवरी उपलब्ध है?", "hi", "उपलब्ध है"),
    ("Cash on delivery milta hai kya?", "hi-Latn", "available hai"),
])
def test_faq_answers_come_in_every_supported_language(platform, msg, lang, expect):
    r = chat(platform, f"faq-{lang}", msg)
    assert r["language"] == lang and expect in r["reply"], r["reply"]
    assert "only in English" not in r["reply"] and "only available in English" not in r["reply"]


def test_language_switches_follow_the_customer(platform):
    who = "m4"
    a = chat(platform, who, "What is the refund window?")
    b = chat(platform, who, "रिफंड नीति क्या है?")
    c = chat(platform, who, "¿Y cuál es la política de reembolso?")
    d = chat(platform, who, "refund policy kya hai?")
    assert [a["language"], b["language"], c["language"], d["language"]] == ["en", "hi", "es", "hi-Latn"]
    assert "14 days" in a["reply"] and "14 दिनों" in b["reply"] and "14 días" in c["reply"] and "14 din" in d["reply"]


def test_follow_up_stays_in_the_conversation_language(platform):
    a = chat(platform, "m5", "Volt Care+ ka price kitna hai?")
    assert a["language"] == "hi-Latn" and "dono" in a["reply"]
    b = chat(platform, "m5", "dono")
    assert b["language"] == "hi-Latn"
    assert "Samsung Galaxy Watch 3 ke liye" in b["reply"] and "Samsung T7 Shield SSD ke liye" in b["reply"]
    assert "$19.99" in b["reply"] and "$12.99" in b["reply"] and not DEVANAGARI.search(b["reply"])


# ------------------------------------------------------------ explicit requests and "explain this"
def test_explain_this_in_simple_english_reanswers_the_previous_question(platform):
    a = chat(platform, "m6", "EMI ke baare mein batao")
    assert a["language"] == "hi-Latn"
    b = chat(platform, "m6", "Explain this concept in simple English.")
    assert b["language"] == "en" and b["answers"][0]["intent"] == "emi"
    assert "EMI" in b["reply"] and "Sources:" in b["reply"] and "Which topic" not in b["reply"]


def test_mujhe_iske_baare_mein_samjhao_refers_to_the_last_topic(platform):
    chat(platform, "m7", "What is the refund window?")
    r = chat(platform, "m7", "Mujhe iske baare mein samjhao.")
    assert r["language"] == "hi-Latn" and r["answers"][0]["intent"] == "refund"
    assert "14 din ke andar" in r["reply"]


def test_hindi_explain_in_detail_without_a_topic_asks_which_topic(platform):
    r = chat(platform, "m8", "इस विषय को विस्तार से समझाइए।")
    assert r["language"] == "hi" and "किस विषय" in r["reply"] and not r["answers"]


def test_answer_in_hindi_please_repeats_the_last_answer_in_hindi(platform):
    chat(platform, "m9", "Is cash on delivery available?")
    r = chat(platform, "m9", "answer in Hindi please")
    assert r["language"] == "hi" and "कैश ऑन डिलीवरी" in r["reply"]


def test_explicit_request_inside_a_question(platform):
    r = chat(platform, "m10", "Please answer in Spanish: what is the refund window?")
    assert r["language"] == "es" and "14 días" in r["reply"]
    r = chat(platform, "m11", "Hindi mein batao refund kab tak milta hai")
    assert r["language"] == "hi" and "7 कार्य-दिवसों" in r["reply"]


def test_explicit_request_holds_until_the_customer_switches(platform):
    who = "m12"
    a = chat(platform, who, "मुझे अंग्रेज़ी में जवाब दीजिए")
    assert a["language"] == "en"
    b = chat(platform, who, "क्या EMI मिलती है?")                 # still writing Hindi: English as asked
    assert b["language"] == "en" and "EMI" in b["reply"]
    c = chat(platform, who, "¿Cuál es la política de reembolso?")  # wrote in another language: follow them
    assert c["language"] == "es"


def test_saved_preference_yields_to_the_message_language_and_to_an_explicit_request(platform):
    # the customer's current message wins when its language is clear (an English question is never answered
    # in French because of a saved setting); the preference covers short or unclear messages
    platform.accounts.update_self("cust-emma", {"language_pref": "fr"})
    a = chat(platform, "cust-emma", "What is the refund window?")
    assert a["language"] == "en" and "14 days" in a["reply"]
    b = chat(platform, "cust-emma", "Answer in English please: what is the refund window?")
    assert b["language"] == "en" and "14 days" in b["reply"]


@pytest.mark.parametrize("text", ["Is the Volt app available in Hindi?", "kya manual hindi mein hai?",
                                  "Is the manual in English?", "Do you have French subtitles?"])
def test_questions_about_languages_are_not_mistaken_for_requests(text):
    assert explicit_language(text) is None


@pytest.mark.parametrize("text,lang,only", [
    ("answer in Hindi please", "hi", True), ("Explain this concept in simple English.", "en", True),
    ("hinglish mein samjhao", "hi-Latn", True), ("en español por favor", "es", True), ("réponds en français", "fr", True),
    ("मुझे अंग्रेज़ी में जवाब दीजिए", "en", True), ("Can you answer in Hindi: what is EMI?", "hi", False),
    ("and in English?", "en", True),
])
def test_explicit_language_requests_are_recognised(text, lang, only):
    d = explicit_language(text)
    assert d and d.language == lang and d.only_directive is only


@pytest.mark.parametrize("text,ref", [("Mujhe iske baare mein samjhao.", True), ("इस विषय को विस्तार से समझाइए।", True),
                                      ("explain this", True), ("tell me more", True), ("it", False),
                                      ("explain the refund policy", False), ("thanks that helps", False)])
def test_referential_follow_ups(text, ref):
    assert is_referential(text) is ref


# ------------------------------------------------------------ approved translations: complete and consistent
@pytest.mark.parametrize("lang", ["hi", "hi-Latn", "es", "fr"])
def test_every_faq_row_has_an_approved_translation(platform, lang):
    retr = platform.assistant().retriever
    faq_rows = [c for c in retr.index.chunks if c.doc_id == "faq/volt_faq"]
    tr = retr.translation("faq/volt_faq", lang, faq_rows[0].doc_version)
    assert tr is not None and len(tr.metadata["paragraphs"]) == len(faq_rows) == 48
    for c in faq_rows:
        row = int(c.chunk_id.rsplit("#", 1)[1])
        translated = tr.metadata["paragraphs"][row]
        assert translated.strip()
        for n in re.findall(r"\d+", re.sub(r"https?://\S+", "", c.answer_text)):
            assert n in translated, (lang, row, n)                 # no figure changed in translation


@pytest.mark.parametrize("lang", ["hi", "hi-Latn", "es", "fr"])
def test_every_policy_and_guide_has_an_approved_translation(platform, lang):
    retr = platform.assistant().retriever
    sources = {(c.doc_id, c.doc_version) for c in retr.index.chunks
               if c.metadata.get("language", "en") == "en" and c.metadata.get("access_level") == "public"
               and c.doc_id != "faq/volt_faq"
               # the catalogue (product facts and customer reviews from the Amazon Reviews 2023 dataset) is shown
               # in English with a localised notice; the store's own plans, policies and guides are translated
               and (c.metadata.get("doc_type") not in ("product", "review") or c.doc_id.startswith("product/volt_care"))}
    # the seven category troubleshooting manuals added for symptom diagnosis are translated at answer time by the
    # checked LLM translator (figures, citations and names verified; English with a notice if it fails)
    new_manuals = {f"troubleshooting/{m}" for m in ("audio_devices", "storage_devices", "displays_tvs",
                                                    "network_devices", "wearables", "cameras", "electrical_safety")}
    missing = [d for d, v in sources if retr.translation(d, lang, v) is None
               and d not in ("policies/refund_policy_2027", "policies/festive_offer_2025") and d not in new_manuals]
    assert not missing


def test_llm_translation_may_not_change_figures():
    class Fake:
        def __init__(self, out):
            self.out = out

        def chat(self, messages):
            # the dedicated translation prompt, not the RAG answer prompt (which would refuse "no sources")
            assert "translator" in messages[0]["content"] and "Hindi" in messages[0]["content"]
            assert messages[1]["content"].startswith("Refunds")
            return self.out

    text = "Refunds are credited within 7 business days. [1]"
    assert translate_with_llm(Fake("7 कार्य-दिवसों में रिफंड जमा होता है। [1]"), text, "hi", []) .startswith("7")
    with pytest.raises(LLMUnavailable):
        translate_with_llm(Fake("10 कार्य-दिवसों में रिफंड जमा होता है। [1]"), text, "hi", [])
