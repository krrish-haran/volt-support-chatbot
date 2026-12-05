"""Ticket priority = weighted score of severity, sentiment, waiting time, customer
impact and SLA pressure (weights configurable), with safety floors for high-risk
issues so a calmly reported account takeover is still P1."""
from __future__ import annotations

import re

SEVERITY = {"security": 1.0, "safety": 1.0, "legal": 0.9, "billing": 0.65, "orders": 0.6, "technical": 0.55, "general": 0.3}
SENTIMENT = {"urgent": 1.0, "frustrated": 0.9, "negative": 0.65, "sarcastic": 0.65, "neutral": 0.3, "positive": 0.1}
FLOORS = {"account_compromise": "P1", "safety_hazard": "P1", "legal_threat": "P1", "duplicate_payment": "P2", "payment_dispute": "P2"}
ORDER = ["P1", "P2", "P3", "P4"]
IMPACT_RX = re.compile(r"\b(all (students|employees|users|of us|devices|units)|everyone|entire (team|office|batch|company)|whole (team|office|batch)|"
                       r"many (users|people|units|devices)|multiple (orders|accounts|users|units)|\d{2,} (units|devices|users|employees)|corporate|our company|bulk order)\b", re.I)


def impact_score(text: str, is_business: bool = False) -> float:
    if IMPACT_RX.search(text or ""):
        return 1.0
    return 0.6 if is_business else 0.3


DEFAULT_THRESHOLDS = {"P1": 0.6, "P2": 0.42, "P3": 0.28}


def compute_priority(category: str, sentiment: str, waiting_minutes: float, impact: float,
                     sla_elapsed_ratio: float, risks: list[str], weights: dict,
                     thresholds: dict | None = None) -> tuple[str, float, dict]:
    parts = {
        "severity": SEVERITY.get(category, 0.3),
        "sentiment": SENTIMENT.get(sentiment, 0.3),
        "waiting": min(1.0, max(0.0, waiting_minutes) / 240.0),
        "impact": impact,
        "sla": min(1.0, max(0.0, sla_elapsed_ratio)),
    }
    w = {k: float(weights.get(k, 0.2)) for k in parts}
    total_w = sum(w.values()) or 1.0
    score = round(sum(parts[k] * w[k] for k in parts) / total_w, 3)
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    level = "P1" if score >= th["P1"] else "P2" if score >= th["P2"] else "P3" if score >= th["P3"] else "P4"
    for r in risks:
        floor = FLOORS.get(r)
        if floor and ORDER.index(floor) < ORDER.index(level):
            level = floor
    return level, score, parts
