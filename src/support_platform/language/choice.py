"""Which language to answer in.

Order of precedence (docs/SECURITY_AND_UX_UPGRADE.md, "Multilingual responses"):

1. An explicit request in the message ("answer in Hindi", "in simple English",
   "hindi mein batao", "en español") - applies to this message and stays in force
   while the customer keeps writing in the same language they asked in.
2. A fixed reply language saved in the customer's settings.
3. Automatic: the language the customer is writing in. Hindi written in Latin
   script ("Hinglish") is answered in Hinglish, Devanagari in Hindi. Short or
   unclear follow-ups ("ok", "the second one") keep the conversation's language.

The answer itself is then produced in that language (approved translations of the
cited document version, or the LLM when one is configured), not just the interface.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

RESPONSE_LANGUAGES = ("en", "hi", "hi-Latn", "es", "fr")
NAMES = {"en": "English", "hi": "Hindi (Devanagari script)",
         "hi-Latn": "Hinglish (Hindi written in Latin script, with common English terms kept in English)",
         "es": "Spanish", "fr": "French"}

_LANG_WORDS = {
    "en": r"(?:simple |plain |easy |basic )?(?:english|angrezi|अंग्रेज़ी|अंग्रेजी|inglés|ingles|anglais)",
    "hi": r"(?:simple |plain |easy |shuddh |saral )?(?:hindi|हिंदी|हिन्दी|hindi bhasha)",
    "hi-Latn": r"(?:hinglish|roman hindi|hindi in english letters|hindi in roman)",
    "es": r"(?:spanish|español|espanol|स्पेनिश)",
    "fr": r"(?:french|français|francais|फ्रेंच)",
}
_VERBS = (r"answer|reply|respond|explain|tell|say|write|speak|talk|translate|continue|describe|repeat|give|"
          r"batao|bataiye|bataye|bataen|samjhao|samjhaiye|samjhaye|bolo|boliye|likho|likhiye|jawab|"
          r"बताइए|बताओ|बताएं|समझाइए|समझाओ|समझाएं|लिखिए|लिखो|जवाब|बोलिए|"
          r"responde|responda|respóndeme|explica|explique|explícame|escribe|dime|háblame|"
          r"réponds|répondez|répondre|expliquez|explique-moi|parle|parlez|écris|écrivez|dis")


def _rx(lang: str) -> list[re.Pattern]:
    w = _LANG_WORDS[lang]
    return [
        # "answer in Hindi", "explain this in simple English", "réponds en français"
        re.compile(rf"\b(?:{_VERBS})\b[^.?!\n]{{0,30}}?\b(?:in|into|en|em)\s+{w}\b", re.I),
        # "in Hindi please", "en español por favor", "Hindi please" as the whole message
        re.compile(rf"^\s*(?:(?:and|aur|now|ab|y|et|ok|okay)\s+)?(?:please\s+|por favor\s+|s'il (?:te|vous) plaît\s+)?(?:(?:in|en)\s+)?{w}"
                   rf"(?:\s+(?:please|pls|por favor|s'il (?:te|vous) plaît|mein|me|में))?\s*[.!?]*\s*$", re.I),
        # "hindi mein batao", "हिंदी में समझाइए", "english me samjhao"
        re.compile(rf"(?:^|\s){w}\s+(?:mein|me|में)\s+(?:{_VERBS})", re.I),
        # "can you speak Spanish", "do you speak French"
        re.compile(rf"\b(?:speak|talk|habla|hablas|parlez|parles)\s+{w}\b", re.I),
    ]


_PATTERNS = {lang: _rx(lang) for lang in RESPONSE_LANGUAGES}
# "simple English" anywhere is a request for English even without a verb ("Explain this concept in simple English")
_SIMPLE_EN = re.compile(r"\b(?:in|into)\s+(?:simple|plain|easy|basic)\s+english\b", re.I)


@dataclass
class Directive:
    language: str
    remainder: str          # the message with the language request removed
    only_directive: bool    # nothing else was asked: re-answer the previous question


# words that carry no new topic: "explain this", "mujhe iske baare mein samjhao", "इस विषय को विस्तार से समझाइए"
FILLER = set("""please pls plz kindly can could would you me i us the this that it these those above concept topic thing
    again more detail details detailed in into about of on please simple simply plain easy way once once more now
    explain elaborate describe clarify tell say repeat give
    mujhe muje hume humein iske iska iski isko ise is baare bare mein me vishay topic ko vistaar vistar se zara thoda
    aur jyada zyada samjhao samjhaiye samjha do batao bataiye bata dijiye kijiye kripya ji
    मुझे हमें इसके इसका इसकी इसको इसे इस बारे में विषय को विस्तार से थोड़ा और ज़्यादा ज्यादा समझाइए समझाओ बताइए बताओ
    कृपया दीजिए जी
    esto eso explica explique explícame más detalle sobre por favor cela ceci ça expliquez explique-moi plus détail""".split())
# messages that clearly point back to the previous topic ("explain this", "iske baare mein samjhao")
POINTER = re.compile(r"\b(this|that|it|above|iske|isko|ise|iska|is vishay|is topic|esto|eso|cela|ceci|ça)\b|"
                     r"इसके|इस विषय|इसे|इसको", re.I)
EXPLAIN = re.compile(r"\b(explain|elaborate|describe|clarify|samjhao|samjhaiye|samjha|batao|bataiye|explica|"
                     r"explique|explícame|expliquez|detail|vistaar|vistar|tell me more|more)\b|समझाइए|समझाओ|बताइए|विस्तार", re.I)


def explicit_language(text: str) -> Directive | None:
    t = text or ""
    for lang in ("hi-Latn", "en", "hi", "es", "fr"):   # Hinglish before Hindi: "hinglish" contains no "hindi" but "roman hindi" does
        for rx in _PATTERNS[lang]:
            m = rx.search(t)
            if m:
                return _directive(lang, t, m)
    m = _SIMPLE_EN.search(t)
    if m:
        return _directive("en", t, m)
    return None


def _directive(lang: str, text: str, m: re.Match) -> Directive:
    phrase = m.group(0)
    # keep the verb ("explain this in English" -> "explain this"), drop only the language part
    lang_part = re.search(rf"(?:\b(?:in|into|en|em)\s+)?{_LANG_WORDS[lang]}(?:\s+(?:mein|me|में|please|pls))?",
                          phrase, re.I)
    cut = phrase.replace(lang_part.group(0), " ") if lang_part else " "
    remainder = re.sub(r"\s+", " ", text.replace(phrase, cut)).strip(" ,.;:!?-—")
    remainder = re.sub(r"^(?:please|pls|por favor|kripya)\b\s*|\s*\b(?:please|pls|por favor)$", "", remainder, flags=re.I)
    content = [w for w in re.split(r"[\s,.!?।;:¿¡]+", remainder) if w and not w.isdigit()
               if w.lower() not in {"please", "pls", "can", "you", "answer", "reply", "respond", "it", "this", "that",
                                    "explain", "concept", "the", "again", "tell", "me", "mein", "batao", "samjhao",
                                    "kripya", "now", "from", "then", "and", "so", "ok", "okay", "write", "speak",
                                    "talk", "continue", "translate", "say", "repeat", "give", "same", "above",
                                    "dime", "responde", "explica", "réponds", "explique", "jawab", "do", "dijiye",
                                    "dena", "dein", "de", "मुझे", "जवाब", "दीजिए", "दो", "दें", "कृपया", "में",
                                    "mujhe", "hume", "humein", "kijiye", "karo", "ab", "se", "now", "on", "only",
                                    "respóndeme", "réponds", "répondez", "s'il", "te", "vous", "plaît", "por", "favor",
                                    "en", "habla", "parlez", "écris", "écrivez", "dis", "moi", "explícame"}]
    return Directive(lang, remainder, not content)


def is_referential(text: str) -> bool:
    """'Explain this', 'iske baare mein samjhao', 'इस विषय को विस्तार से समझाइए' - no new topic."""
    t = (text or "").strip()
    words = [w for w in re.split(r"[\s,.!?।;:]+", t.lower()) if w]
    if not words or len(words) > 10:
        return False
    # every word is filler, and an explain-type word is present (a bare "it" is too vague to repeat an answer)
    return all(w in FILLER for w in words) and bool(EXPLAIN.search(t))


def response_language(detected: str, confidence: float, script: str, *, supported: list[str], min_conf: float,
                      prev: str | None, pref: str = "auto", prior: str | None = None, override: dict | None = None,
                      directive: Directive | None = None, default: str = "en", hinglish: bool = True) -> tuple[str, str]:
    """Returns (language, reason). ``detected`` is the detector's base language (en/hi/es/fr)."""
    def variant(lang: str) -> str:
        if lang == "hi" and hinglish and script == "latin":
            return "hi-Latn"
        return lang

    if directive:
        return directive.language, "explicit_request"
    if override and override.get("language"):
        # an earlier "answer in X" stays in force while the customer keeps writing as they did then
        if confidence < min_conf or detected == override.get("written_in") or detected not in supported:
            return override["language"], "explicit_request_continued"
    clear = detected in supported and confidence >= max(min_conf, 0.6)
    if pref and pref != "auto" and pref in RESPONSE_LANGUAGES and not (clear and variant(detected) != pref):
        # the saved reply language is used for short or unclear messages; a message clearly written in another
        # language is answered in that language (an English question never gets a Spanish reply)
        return pref, "saved_preference"
    if detected in supported and confidence >= min_conf:
        return variant(detected), "detected"
    if prev:
        return prev, "conversation"
    if detected in supported and confidence >= 0.25:
        return variant(detected), "detected_low_confidence"
    if prior in RESPONSE_LANGUAGES:
        return prior, "profile"
    return default, "default"
