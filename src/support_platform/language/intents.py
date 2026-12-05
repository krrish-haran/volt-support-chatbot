"""Intent detection on the English pivot text, request splitting and correction detection."""
from __future__ import annotations

import re
from dataclasses import dataclass

INTENTS: dict[str, str] = {
    "ticket_status": r"\btkt-\d{8}-[a-z0-9]{6}\b|\b(status|update|progress|news)\b.{0,25}\b(my |the )?(ticket|complaint|case|request)\b|"
                     r"\b(ticket|complaint|case)\b.{0,20}\b(status|update|progress)\b|\bany update\b",
    "account_compromise": r"\bhacked\b|unauthori[sz]ed|someone (else )?logged|login i did not make|compromis",
    "safety": r"\bsmok(e|ing)\b|caught fire|\bon fire\b|\bspark(s|ing|ed)?\b|smells? (like|of) burn|explod|swollen|bulging|overheat|too hot to touch|electric(al)? shock|burning smell|melt(ed|ing)",
    "legal": r"\blawyer|legal action|legal notice|consumer court|\bsue\b|lawsuit|abogado|avocat",
    "duplicate_payment": r"\b(charged|debited|deducted|paid)\b.{0,20}\btwice\b|\btwice\b.{0,20}\b(charged|debited|deducted|paid)\b|\bdouble (charge|payment)|duplicate (charge|payment)",
    "human_agent": r"\bhuman agent\b|\b(talk|speak) to (a )?(human|person|agent|someone)|real person|customer care executive",
    "refund": r"\brefund|money back|(?<!\bin )\breturn(s|ed|ing)?\b(?! the favou?r)|cancel(lation)? .*order",
    "emi": r"\bemi\b|installment|instalment",
    "payment": r"\bpayment|\bpaid\b|\bcharged\b|invoice|gst|price|fee|cost|discount|coupon|cash on delivery|\bcod\b|\bupi\b",
    "warranty": r"\bwarrant|guarantee|volt care|care\+|\brepair|replacement|service cent(er|re)|serial number",
    "delivery": r"\bdeliver|shipping|\bship\b|dispatch|courier|tracking|\btrack\b|pincode|address",
    "technical": r"\berror\b|not working|crash|bug|ve-\d+|err_|stuck|blank screen|firmware|won'?t (turn on|charge|pair|connect|sync|show up)|"
                 r"no (internet|signal|picture|display|notifications?)|keeps? (dropping|cutting out|losing)|cuts? out|flicker|offline|"
                 r"not (syncing|recogni[sz]ed|showing up|recording)|crackl|distort|slow (wi-?fi|internet|transfer)|can'?t hear|"
                 r"not (charging|pairing|connecting|turning on|detected|showing)|\bpair(ing)?\b|disconnect|no sound|battery drain|drains",
    "account_access": r"\blogin|log in|password|\baccount\b|sign in",
    "product_info": r"\bspec|feature|compatib|battery life|\bwork(s)? with\b|iphone|android|\bmac\b|windows|bluetooth|waterproof|\bip\d\d|"
                    r"resolution|refresh rate|\bhz\b|capacity|\b\d+ ?(gb|tb)\b|speed|weight|rating|reviews?|customers? (say|think)|"
                    r"recommend|which (one|is better)|\bvs\b|compare|good for|worth|monitor|speaker|headphone|earbud|watch|ssd|keyboard|router|charger",
    "order_status": r"\border\b.{0,30}\b(status|where|when|not received|delivered|(has|have)(n'?t| not) (arrived|come|reached)|"
                    r"not (arrived|come|reached|delivered)|late|delayed|stuck)|\bnot received\b|\bwhere is my (order|parcel|package)\b",
    "greeting": r"^\s*(hi|hello|hey|namaste|hola|bonjour|good (morning|evening|afternoon))\b[\s!.,]*$",
    "thanks": r"^\s*(thanks|thank you|ok thanks|great thanks|that helped|solved)\b",
}
# weight = how specific/serious a match is; the primary intent is the highest *total* over the whole
# message, so one incidental keyword ("I paid for the speaker and can't log in") doesn't decide it
WEIGHTS = {"account_compromise": 5, "safety": 5, "legal": 5, "duplicate_payment": 4, "ticket_status": 4, "human_agent": 3,
           "refund": 2.5, "emi": 2.5, "warranty": 2.5, "delivery": 2, "technical": 2.5, "order_status": 2,
           "payment": 1.2, "account_access": 1.5, "product_info": 1, "greeting": 0.5, "thanks": 0.5}
FAMILY = {"refund": "billing", "payment": "billing", "duplicate_payment": "billing", "emi": "billing",
          "account_access": "account", "account_compromise": "account", "technical": "tech", "safety": "tech",
          "warranty": "product", "product_info": "product", "delivery": "orders", "order_status": "orders"}
GENERIC = {"payment", "account_access", "product_info", "other"}
QUESTION = re.compile(r"^\W*(what|how|when|where|why|which|who|can|could|do|does|did|is|are|will|should|kya|kab|kaise|"
                      r"qué|cómo|cuándo|dónde|puedo|est-ce|comment|quand|où|quel|quelle)\b|\?\s*$", re.I)
URGENCY_ORDER = ["account_compromise", "safety", "legal", "duplicate_payment", "human_agent", "ticket_status", "refund",
                 "technical", "account_access", "payment", "emi", "warranty", "order_status", "delivery",
                 "product_info", "other", "greeting", "thanks"]

KNOWLEDGE_INTENTS = {"refund", "emi", "payment", "warranty", "delivery", "technical", "account_access", "safety",
                     "product_info", "duplicate_payment", "order_status"}
SPLIT = re.compile(r"\?\s+|,\s+(?=(?:is|are|does|do|can|will|would)\s+(?:it|this|that|they|there)\b)|\s+(?:and also|also|and|plus|aur|aur bhi|y además|y también|et aussi|et)\s+(?=(?:do|does|can|is|are|what|how|when|where|why|will|i|my|kya|kab|kaise|¿|qué|cómo|cuándo|est-ce|comment|quand|pourquoi)\b)|;\s*|\.\s+(?=also\b)", re.I)
CORRECTION = re.compile(r"\b(actually|sorry|correction|i meant|i mean|typo|wrong (order|number|id)|not .{1,30} but|galti se|asal mein|"
                        r"sahi (wala|order)|perdón|quise decir|me equivoqué|en fait|je voulais dire|plutôt|pardon)\b", re.I)


@dataclass
class Intent:
    name: str
    confidence: float
    text: str


def classify(pivot: str) -> Intent:
    low = (pivot or "").lower()
    scores = {name: len(re.findall(p, low)) * WEIGHTS.get(name, 1) for name, p in INTENTS.items()}
    scores = {n: v for n, v in scores.items() if v}
    if not scores:
        n_words = len(re.findall(r"[a-z]{3,}", low))
        return Intent("other", 0.3 if n_words >= 4 else 0.15, pivot)
    ranked = sorted(scores.items(), key=lambda x: (-x[1], URGENCY_ORDER.index(x[0])))
    name, top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    conf = min(0.95, 0.5 + 0.08 * top + 0.25 * (top - second) / max(top, 1e-9))
    return Intent(name, round(conf, 3), pivot)


def analyse(pivot: str) -> list[Intent]:
    """Primary intent + genuinely separate secondary requests, most urgent first."""
    segments = split_requests(pivot)
    intents = [classify(seg) for seg in segments] if segments else []
    if len(intents) > 1:
        merged: list[Intent] = []
        for it in intents:
            dup = next((m for m in merged if m.name == it.name), None)
            # a generic fragment of the same topic ("refund and payment status") is folded into the specific
            # request; a fragment that is its own question ("what is the payment method?") stays separate
            same_family = next((m for m in merged if FAMILY.get(m.name) and FAMILY.get(m.name) == FAMILY.get(it.name)
                                and (it.name in GENERIC or m.name in GENERIC)
                                and not QUESTION.search(it.text if it.name in GENERIC else m.text)), None)
            if dup or same_family:
                keep = same_family or dup
                if keep.name in GENERIC and it.name not in GENERIC:   # the specific one wins
                    merged[merged.index(keep)] = Intent(it.name, it.confidence, keep.text + " " + it.text)
                else:
                    merged[merged.index(keep)] = Intent(keep.name, keep.confidence, keep.text + " " + it.text)
                continue
            merged.append(it)
        intents = merged
    intents.sort(key=lambda i: URGENCY_ORDER.index(i.name) if i.name in URGENCY_ORDER else 99)
    return intents


CONJ = re.compile(r"\s+(?:and|aur|y|et|also|plus)\s+", re.I)


def split_requests(pivot: str) -> list[str]:
    parts = [p.strip(" ,.") for p in SPLIT.split(pivot or "") if p and p.strip(" ,.")]
    out: list[str] = []
    for part in parts:
        # second pass for free word order (Hinglish "EMI hai aur warranty kaise milegi"): split on a
        # conjunction only if the two halves are clearly *different* requests
        pieces = CONJ.split(part)
        if len(pieces) == 2:
            a, b = classify(pieces[0]), classify(pieces[1])
            if a.name != b.name and "other" not in (a.name, b.name) \
                    and len(re.findall(r"\w{2,}", pieces[0])) >= 2 and len(re.findall(r"\w{2,}", pieces[1])) >= 2:
                out.extend(p.strip(" ,.") for p in pieces)
                continue
        out.append(part)
    out = [p for p in out if len(re.findall(r"\w{2,}", p)) >= 2]
    return out or ([pivot.strip()] if pivot and pivot.strip() else [])


def is_correction(text: str) -> bool:
    return bool(CORRECTION.search(text or ""))
