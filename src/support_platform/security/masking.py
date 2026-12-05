"""Sensitive-data masking for logs, tickets, handoff summaries and stored text.

Covers: emails, phone numbers, payment cards (Luhn-validated), CVV/expiry,
UPI IDs, IBAN, bank account numbers, Aadhaar, PAN, API keys / bearer tokens and
passwords. Order IDs are *not* masked (agents need them) unless they collide with
another pattern.
"""
from __future__ import annotations

import logging
import re

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
UPI = re.compile(r"\b[A-Za-z0-9._-]{2,}@(?:ok)?(?:upi|ybl|paytm|axl|ibl|icici|sbi|hdfcbank|apl|okaxis|oksbi|okhdfcbank|okicici)\b", re.I)
CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
CVV = re.compile(r"\b(cvv|cvc|cvv2|security code)\s*[:#-]?\s*\d{3,4}\b", re.I)
EXPIRY = re.compile(r"\b(exp(?:iry)?|valid thru)\s*[:#-]?\s*(0[1-9]|1[0-2])\s*/\s*\d{2,4}\b", re.I)
IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
AADHAAR = re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)")
PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
PHONE = re.compile(r"(?<![\w-])(?:\+?\d{1,3}[ -]?)?(?:\(?\d{2,5}\)?[ -]?)?\d{3,5}[ -]?\d{4,5}(?![\w-])")
ACCOUNT = re.compile(r"\b(a/?c|acct|account)\s*(?:no\.?|number|#)?\s*[:#-]?\s*\d{6,18}\b", re.I)
SECRET = re.compile(r"\b(api[_-]?key|token|secret|password|passwd|pwd|otp|pin)\b\s*(?:[:=]|\bis\b)\s*(?!reset\b|link\b|page\b)[^\s,;]+", re.I)
BEARER = re.compile(r"\bBearer\s+[A-Za-z0-9._\-]+", re.I)
GOOGLE_KEY = re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b")


def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def _mask_card(m: re.Match) -> str:
    digits = re.sub(r"\D", "", m.group(0))
    if 13 <= len(digits) <= 19 and luhn_ok(digits):
        return f"[CARD ****{digits[-4:]}]"
    return m.group(0)


def _mask_email(m: re.Match) -> str:
    user, _, domain = m.group(0).partition("@")
    return f"{user[0]}***@{domain}"


def _mask_phone(m: re.Match) -> str:
    raw = m.group(0)
    digits = re.sub(r"\D", "", raw)
    if len(digits) < 10 or len(digits) > 13:
        return raw
    return f"[PHONE ***{digits[-2:]}]"


def mask_text(text: str | None) -> str:
    if not text:
        return text or ""
    t = str(text)
    t = BEARER.sub("Bearer [REDACTED]", t)
    t = GOOGLE_KEY.sub("[REDACTED_KEY]", t)
    t = SECRET.sub(lambda m: f"{m.group(1)} [REDACTED]", t)
    t = CVV.sub(lambda m: f"{m.group(1)} [REDACTED]", t)
    t = EXPIRY.sub(lambda m: f"{m.group(1)} [REDACTED]", t)
    t = UPI.sub("[UPI REDACTED]", t)
    t = EMAIL.sub(_mask_email, t)
    t = CARD_CANDIDATE.sub(_mask_card, t)
    t = IBAN.sub("[IBAN REDACTED]", t)
    t = ACCOUNT.sub(lambda m: f"{m.group(1)} [REDACTED]", t)
    t = AADHAAR.sub("[AADHAAR REDACTED]", t)
    t = PAN.sub("[PAN REDACTED]", t)
    t = PHONE.sub(_mask_phone, t)
    return t


def mask_obj(obj):
    if isinstance(obj, str):
        return mask_text(obj)
    if isinstance(obj, dict):
        return {k: mask_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(mask_obj(v) for v in obj)
    return obj


class MaskingFilter(logging.Filter):
    """Attach to handlers so *every* log line is masked before it is written."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # pragma: no cover - malformed record
            msg = str(record.msg)
        record.msg = mask_text(msg)
        record.args = ()
        return True
