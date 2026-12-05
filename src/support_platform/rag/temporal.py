"""Extract the date a customer is asking about ("my order from 12 March 2025",
"la politique en janvier 2025", "2025-03-12 ko kya policy thi")."""
from __future__ import annotations

import calendar
import re
from datetime import date

MONTHS = {
    # en
    **{m.lower(): i for i, m in enumerate(calendar.month_name) if m},
    **{m.lower(): i for i, m in enumerate(calendar.month_abbr) if m},
    "sept": 9,
    # es
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
    "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
    # fr
    "janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
    "juillet": 7, "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "décembre": 12, "decembre": 12,
    # hi (Devanagari + common transliterations)
    "जनवरी": 1, "फरवरी": 2, "मार्च": 3, "अप्रैल": 4, "मई": 5, "जून": 6, "जुलाई": 7, "अगस्त": 8,
    "सितंबर": 9, "अक्टूबर": 10, "नवंबर": 11, "दिसंबर": 12,
    "janvari": 1, "farvari": 2, "march": 3, "aprail": 4, "julai": 7, "agast": 8, "sitambar": 9,
    "aktubar": 10, "navambar": 11, "disambar": 12,
}
_MONTH_RX = "|".join(sorted((re.escape(m) for m in MONTHS), key=len, reverse=True))
ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
DMY = re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b")
D_MON_Y = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:de\s+)?({_MONTH_RX})\.?,?\s+(?:de\s+)?(\d{{4}})\b", re.I)
MON_D_Y = re.compile(rf"\b({_MONTH_RX})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I)
MON_Y = re.compile(rf"\b({_MONTH_RX})\.?,?\s+(?:de\s+)?(\d{{4}})\b", re.I)


def _safe(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def extract_dates(text: str) -> list[date]:
    found: list[tuple[int, date]] = []
    t = text or ""
    for m in ISO.finditer(t):
        d = _safe(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d:
            found.append((m.start(), d))
    for m in DMY.finditer(t):  # Indian/European default: DD/MM/YYYY
        d = _safe(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        if d:
            found.append((m.start(), d))
    for m in D_MON_Y.finditer(t):
        d = _safe(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))
        if d:
            found.append((m.start(), d))
    for m in MON_D_Y.finditer(t):
        d = _safe(int(m.group(3)), MONTHS[m.group(1).lower()], int(m.group(2)))
        if d:
            found.append((m.start(), d))
    covered = {pos for pos, _ in found}
    for m in MON_Y.finditer(t):
        if not any(abs(m.start() - p) < 12 for p in covered):
            d = _safe(int(m.group(2)), MONTHS[m.group(1).lower()], 15)  # mid-month when day unknown
            if d:
                found.append((m.start(), d))
    found.sort()
    out, seen = [], set()
    for _, d in found:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def question_reference_date(text: str, today: date) -> tuple[date, bool, str | None]:
    """Return (reference_date, is_historical, note)."""
    dates = [d for d in extract_dates(text)]
    if not dates:
        return today, False, None
    past = [d for d in dates if d < today]
    if past:
        return past[0], True, None
    if all(d > today for d in dates):
        return today, False, "future_date_ignored"
    return today, False, None
