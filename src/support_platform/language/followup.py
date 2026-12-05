"""Resolve short follow-ups against the question the assistant just asked.

  pending = {"type": "choice", "question": ..., "options": [...]}   e.g. which product?
            {"type": "confirm", "offer": "agent" | "ticket", ...}  e.g. shall I connect you?
Replies understood (en / hi / es / fr): "both", "all", "the second one", "2",
"t7 shield", "yes", "no", "sure", "haan", "sí", "oui", "nahi", "non" ...
"that order" / "same order" is rewritten to the order ID already in the session.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

BOTH = r"\b(both|all( of them)?|either|each|dono|donon|dono hi|sabhi|sab|ambos|ambas|los dos|las dos|todos|les deux|tous)\b|दोनों|सभी"
ORDINALS = [
    (0, r"\b(first|1st|1|pehla|pehli|pehle wala|primero|primera|premier|première)\b|पहला|पहली"),
    (1, r"\b(second|2nd|two|2|dusra|doosra|dusri|doosri|segundo|segunda|deuxième|second)\b|दूसरा|दूसरी"),
    (2, r"\b(third|3rd|three|3|teesra|tercero|tercera|troisième)\b|तीसरा"),
    (-1, r"\b(last|the last one|aakhri|último|última|dernier|dernière)\b|आख़िरी|आखिरी"),
]
YES = r"^\s*(yes|yeah|yep|yup|sure|ok(ay)?( please)?|please do|go ahead|do it|of course|haan|ha|han|ji|ji haan|theek hai|sí|si|claro|vale|por favor|oui|d'accord|bien sûr|volontiers)\b|^\s*(हाँ|हां|जी)"
NO = r"^\s*(no|nope|nah|not now|no thanks|don'?t|nahi|nahin|na|mat|no gracias|todavía no|non|pas maintenant|non merci)\b|^\s*(नहीं|ना)"
THAT_ORDER = r"\b(that|this|the same|same|my last|wahi|wohi|ese|este|el mismo|cette|la même) (order|pedido|commande)\b|\bwahi order\b"


@dataclass
class FollowUp:
    kind: str                         # choice | confirm | decline
    selected: list[str] = field(default_factory=list)


def _option_match(text: str, option: str) -> bool:
    low = text.lower()
    words = [w for w in option.lower().replace("_", " ").split() if (len(w) > 2 or (len(w) == 2 and any(ch.isdigit() for ch in w)))
             and w not in ("samsung", "volt", "the")]
    return option.replace("_", " ") in low or any(re.search(rf"\b{re.escape(w)}\b", low) for w in words)


def resolve(text: str, pending: dict | None) -> FollowUp | None:
    if not pending:
        return None
    t = (text or "").strip()
    if pending.get("type") == "confirm":
        if re.search(YES, t, re.I):
            return FollowUp("confirm")
        if re.search(NO, t, re.I):
            return FollowUp("decline")
        return None
    options = pending.get("options") or []
    if not options:
        return None
    if re.search(BOTH, t, re.I):
        return FollowUp("choice", list(options))
    picked = [o for o in options if _option_match(t, o)]
    if picked:
        return FollowUp("choice", picked)
    if len(t.split()) <= 5:
        for idx, rx in ORDINALS:
            if re.search(rx, t, re.I):
                try:
                    return FollowUp("choice", [options[idx]])
                except IndexError:
                    return None
    return None


def substitute_references(text: str, entities: dict) -> str:
    """'that order' -> 'order NC-2026-10452' when the session already knows the order."""
    if entities.get("order_id"):
        return re.sub(THAT_ORDER, f"order {entities['order_id']}", text, flags=re.I)
    return text
