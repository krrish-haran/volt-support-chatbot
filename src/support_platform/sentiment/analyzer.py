"""Multilingual sentiment: positive, neutral, negative, frustrated, urgent, sarcastic - with confidence scores,
using the current message *and* the conversation history.

How the mood is decided (retrieval-augmented, like the answers):
  1. the message is matched against a bank of labelled examples - team-labelled support-chat messages in five
     languages plus real Amazon review titles labelled by their star rating - with the same hybrid retrieval as the
     RAG pipeline (dense MiniLM + character n-gram TF-IDF), see ``sentiment/rag_classifier.py``;
  2. the labels of the nearest examples vote (similarity-weighted) -> a probability per mood;
  3. with an LLM configured, the model reads the message together with the retrieved labelled examples and picks
     the label (few-shot, retrieval-augmented); the vote is the fallback and the confidence;
  4. cue features add a minority share of evidence (weight ``CUE_WEIGHT``): style that embeddings miss (ALL CAPS,
     "!!!", eye-roll emoji, praise words inside a complaint = sarcasm) and a small multilingual cue lexicon. If the
     example index cannot be built at all, the cues alone are used (and the result says so in ``signals``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

LABELS = ["positive", "neutral", "negative", "frustrated", "urgent", "sarcastic"]

LEX = {
    "positive": r"\b(thanks?|thank you|great|awesome|excellent|good|nice|love|perfect|helpful|amazing|wonderful|resolved|works now|appreciate"
                r"|dhanyavaad|dhanyawad|shukriya|badhiya|accha|achha|mast|gracias|genial|excelente|perfecto|merci|parfait|génial|super)\b"
                r"|धन्यवाद|शुक्रिया|बढ़िया|अच्छा|😊|🙂|👍|❤️|🙏",
    "negative": r"\b(bad|poor|terrible|horrible|awful|worst|disappoint\w*|unhappy|not happy|useless|problem|issue|broken|fail(ed|ing)?|"
                r"wrong|not working|doesn't work|does not work|cannot|can't|unable|never received|didn't receive|not received|scam|fraud|cheat\w*|"
                r"bekaar|bekar|kharab|ghatiya|bura|nahi mila|nahin mila|kaam nahi|dikkat|pareshani|"
                r"malo|mala|terrible|pésimo|horrible|problema|no funciona|nunca|decepcionad\w*|"
                r"mauvais|nul|horrible|problème|ne fonctionne pas|jamais|déçu\w*|arnaque)\b"
                r"|खराब|बेकार|घटिया|समस्या|दिक्कत|परेशानी|नहीं मिला|काम नहीं|😞|😡|😠|👎",
    "frustrated": r"\b(third time|second time|how many times|already (told|asked|sent|explained)|for (days|weeks|hours)|"
                  r"sick of|fed up|tired of|ridiculous|annoying|annoyed|frustrat\w*|angry|furious|waste of (time|money)|no one (is )?(helping|responding|replying)|"
                  r"kitni baar|phir se|fir se|abhi tak|ab tak|pak gaya|thak gaya|"
                  r"otra vez|de nuevo|todavía|harto|harta|cansad[oa]|furios[oa]|ridículo|"
                  r"encore|toujours pas|marre|en ai assez|furieux|furieuse|énervé\w*|ridicule)\b"
                  r"|कितनी बार|फिर से|अब तक|परेशान|गुस्सा|😤|🤬",
    "urgent": r"\b(urgent\w*|asap|immediately|right now|emergency|critical|today itself|within (an|1) hour|exam (is )?(tomorrow|today)|deadline|"
              r"turant|jaldi|abhi ke abhi|foran|"
              r"urgente|inmediatamente|ahora mismo|cuanto antes|"
              r"urgence|immédiatement|tout de suite|au plus vite)\b|तुरंत|जल्दी|अभी|⚠️|🚨",
}
SARCASM_MARKERS = r"(🙄|🙃|😒|\byeah,? right\b|\bsure,? (thing|whatever)\b|\boh,? (great|wonderful|perfect|fantastic)\b|\bjust (great|perfect|wonderful|fantastic)\b|" \
                  r"\bthanks?( a lot)? for nothing\b|\bwhat a (great|wonderful|fantastic) (service|support|job)\b|\bslow clap\b|\bso-called\b|" \
                  r"\bwah\b|\bkya baat hai\b|\bqué maravilla\b|\bgenial,? otra vez\b|\bbravo\b|\bc'est génial\b|\bmerci beaucoup pour rien\b|\"(help|support|service)\")"
NEG_SITUATION = r"\b(again|still|waited|waiting|hours|days|weeks|broken|not working|crash\w*|nothing|third|second|never|no reply|no response|lost|" \
                r"charged|deducted|failed|error|stuck|phir|fir|abhi tak|otra vez|encore|toujours)\b|फिर|अब तक"


@dataclass
class SentimentResult:
    label: str
    confidence: float
    scores: dict[str, float]
    signals: list[str] = field(default_factory=list)
    conversation_label: str | None = None
    conversation_confidence: float | None = None
    negative_streak: int = 0

    @property
    def is_negative(self) -> bool:
        return self.label in ("negative", "frustrated", "sarcastic") or (
            self.label == "urgent" and self.scores.get("negative", 0) > 0.2)

    def to_dict(self) -> dict:
        return {"label": self.label, "confidence": self.confidence, "scores": self.scores, "signals": self.signals,
                "conversation_label": self.conversation_label, "conversation_confidence": self.conversation_confidence,
                "negative_streak": self.negative_streak}


def _count(pattern: str, text: str) -> int:
    return len(re.findall(pattern, text, re.I))


RETRIEVAL_WEIGHT = 0.65      # share of the decision that comes from the retrieved labelled examples
CUE_WEIGHT = 1 - RETRIEVAL_WEIGHT


class SentimentAnalyzer:
    def __init__(self, model=None, llm=None, retrieval: bool = True):
        self.model = model
        self.llm = llm
        self.retrieval = retrieval

    def analyze_message(self, text: str, pivot: str | None = None) -> SentimentResult:
        cues = self._cues(text)
        if not self.retrieval:
            return cues
        from .rag_classifier import shared
        rs = shared()
        if rs is None:
            cues.signals.append("retrieval_unavailable_cues_only")
            return cues
        rs.llm = self.llm
        probs, nb, how = rs.classify(text or "", pivot)
        scores = {k: RETRIEVAL_WEIGHT * probs.get(k, 0.0) + CUE_WEIGHT * cues.scores.get(k, 0.0) for k in LABELS}
        total = sum(scores.values()) or 1.0
        scores = {k: round(v / total, 3) for k, v in scores.items()}
        order = ["sarcastic", "frustrated", "urgent", "negative", "positive", "neutral"]
        label = max(order, key=lambda k: (scores[k], -order.index(k)))
        top = sorted(scores.values(), reverse=True)
        margin = top[0] - top[1]
        agree = sum(1 for _s, lab, _t in nb if lab == label) / max(1, len(nb))
        confidence = round(min(0.99, 0.3 + 0.45 * margin + 0.25 * agree + 0.15 * max(0.0, nb[0][0] if nb else 0.0)), 3)
        signals = [f"decided by: {how}"] + [f"retrieved: {lab} ({sim:.2f}) {t[:40]}" for sim, lab, t in nb[:3]] + \
            [f"cue: {c}" for c in cues.signals]
        return SentimentResult(label, confidence, scores, signals)

    def _cues(self, text: str) -> SentimentResult:
        """Cue features (style + a small multilingual cue lexicon); a minority share of the evidence."""
        t = text or ""
        raw = {k: float(_count(p, t)) for k, p in LEX.items()}
        signals = [k for k, v in raw.items() if v]
        letters = [c for c in t if c.isalpha() and c.isascii()]
        if len(letters) >= 8 and sum(c.isupper() for c in letters) / len(letters) > 0.7:
            raw["frustrated"] += 1.0
            signals.append("all_caps")
        if re.search(r"[!?]{3,}", t):
            raw["frustrated"] += 0.7
            signals.append("repeated_punctuation")
        sarcasm = 0.0
        if re.search(SARCASM_MARKERS, t, re.I):
            sarcasm += 1.2
            signals.append("sarcasm_marker")
        if raw["positive"] and re.search(NEG_SITUATION, t, re.I):
            sarcasm += 1.0
            signals.append("positive_words_negative_situation")
        raw["sarcastic"] = sarcasm
        if sarcasm:
            raw["positive"] = max(0.0, raw["positive"] - sarcasm)  # praise in a sarcastic message isn't praise
            raw["negative"] += 0.5
        raw["neutral"] = 0.6 if not any(raw[k] for k in ("positive", "negative", "frustrated", "urgent", "sarcastic")) else 0.1
        if self.model is not None:
            try:
                probs = self.model(t)
                for k in LABELS:
                    raw[k] = 0.5 * raw[k] + 0.5 * 2.0 * float(probs.get(k, 0.0))
            except Exception:
                signals.append("model_unavailable")
        total = sum(raw.values()) or 1.0
        scores = {k: round(raw[k] / total, 3) for k in LABELS}
        # precedence when tied: sarcastic > frustrated > urgent > negative > positive > neutral
        order = ["sarcastic", "frustrated", "urgent", "negative", "positive", "neutral"]
        label = max(order, key=lambda k: (raw[k], -order.index(k)))
        top = sorted(scores.values(), reverse=True)
        margin = top[0] - (top[1] if len(top) > 1 else 0)
        evidence = min(1.0, raw[label] / 2.0)
        confidence = round(min(0.99, 0.35 + 0.4 * margin + 0.25 * evidence), 3)
        if label == "neutral":
            confidence = round(min(0.9, 0.55 + 0.1 * (len(t.split()) > 3)), 3)
        return SentimentResult(label, confidence, scores, signals)

    def analyze(self, text: str, history: list[dict] | None = None, window: int = 6,
                pivot: str | None = None) -> SentimentResult:
        """history: previous user turns as dicts with a 'sentiment' label (oldest first)."""
        cur = self.analyze_message(text, pivot)
        hist = [h for h in (history or []) if h.get("sentiment")][-(window - 1):]
        labels = [h["sentiment"] for h in hist] + [cur.label]
        negative_like = {"negative", "frustrated", "sarcastic"}
        streak = 0
        for lab in reversed(labels):
            if lab in negative_like or (lab == "urgent" and streak):
                streak += 1
            else:
                break
        cur.negative_streak = streak
        # conversation-level view: recency-weighted
        weights: dict[str, float] = {}
        for i, lab in enumerate(labels):
            weights[lab] = weights.get(lab, 0.0) + (0.6 ** (len(labels) - 1 - i))
        conv = max(weights, key=weights.get)
        cur.conversation_label = conv
        cur.conversation_confidence = round(weights[conv] / sum(weights.values()), 3)
        # A short neutral follow-up ("ok", "and now?") inside a frustrated conversation stays negative-leaning
        if cur.label == "neutral" and streak == 0 and conv in negative_like and len(text.split()) <= 6:
            cur.signals.append("history_negative_context")
        # a calm or merely unhappy message after two unhappy turns that says it is *still* failing is frustration
        if cur.label in ("neutral", "negative") and len(hist) >= 2 and all(h["sentiment"] in negative_like for h in hist[-2:]) \
                and re.search(NEG_SITUATION, text or "", re.I):
            cur.label, cur.confidence = "frustrated", round(max(0.5, cur.confidence - 0.1), 3)
            cur.signals.append("escalated_by_history")
            cur.negative_streak = streak + 1
        return cur


def tone_for(result: SentimentResult, has_risk: bool = False) -> str:
    if has_risk:
        return "calm_reassuring"
    return {"frustrated": "apologetic", "sarcastic": "apologetic", "negative": "empathetic",
            "urgent": "prompt", "positive": "friendly"}.get(result.label, "neutral")


def tone_for_label(label: str, has_risk: bool = False) -> str:
    """Tone from the *effective* label (current message, or the mood carried from earlier turns)."""
    if has_risk:
        return "calm_reassuring"
    return {"frustrated": "apologetic", "sarcastic": "apologetic", "negative": "empathetic",
            "urgent": "prompt", "positive": "friendly"}.get(label, "neutral")
