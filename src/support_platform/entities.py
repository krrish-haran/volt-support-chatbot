"""Entity extraction shared by multimodal evidence, tickets and language handling.

Extracts order IDs, dates, monetary amounts, product codes/names, error codes,
emails, phones and self-introduced names. Nothing is inferred: a field that is
not literally present is simply absent.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .rag.temporal import extract_dates

DEFAULT_ORDER_PATTERNS = [r"\b(?:NC|ORD|INV)-?\d{4,}(?:-\d{2,})*\b"]
ORDER_CONTEXT = re.compile(r"\b(?:order|ord|booking|transaction|txn|pedido|commande|ऑर्डर)\s*(?:id|no\.?|number|num|#|nº|n°)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9-]{5,})\b", re.I)
DEFAULT_ERROR_PATTERNS = [r"\bVP-\d{3}\b", r"\bERR[_-][A-Z0-9_]{2,}\b", r"\bHTTP\s?[45]\d\d\b"]
ERROR_CONTEXT = re.compile(r"\b(?:error|err|código de error|code d'erreur|code)\s*(?:code)?\s*[:#]?\s*([A-Z]{0,4}-?\d{3,5})\b", re.I)
CURRENCY = r"(₹|rs\.?|inr|\$|usd|us\$|€|eur|£|gbp)"
AMOUNT_PRE = re.compile(CURRENCY + r"\s?(\d{1,3}(?:[,\s]\d{2,3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)", re.I)
AMOUNT_POST = re.compile(r"(\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)\s?(rupees|rupaye|rs\.?|inr|usd|dollars|eur|euros?)\b", re.I)
CUR_NORM = {"₹": "INR", "rs": "INR", "rs.": "INR", "inr": "INR", "rupees": "INR", "rupaye": "INR",
            "$": "USD", "usd": "USD", "us$": "USD", "dollars": "USD", "€": "EUR", "eur": "EUR",
            "euro": "EUR", "euros": "EUR", "£": "GBP", "gbp": "GBP"}
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?<![\w-])(?:\+\d{1,3}[ -]?)?\d{5}[ -]?\d{5}(?![\w-])|(?<![\w-])\+?\d{1,3}[ -]\d{3}[ -]\d{3}[ -]\d{4}(?![\w-])")
NAME = re.compile(r"(?:my name is|i am|i'm|this is|mera naam|mera nam|main|me llamo|mi nombre es|soy|je m'appelle|je suis|moi c'est)\s+"
                  r"([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)", re.I)
NAME_STOP = {"not", "very", "so", "really", "un", "una", "el", "la", "estudiante", "nuevo", "nueva", "désolé", "étudiant", "unable", "facing", "having", "trying", "waiting", "still", "a", "an",
             "the", "from", "in", "frustrated", "angry", "happy", "upset", "calling", "writing", "interested"}
TOTAL_LINE = re.compile(r"\b(grand total|total|amount paid|amount due|net payable|importe total|montant total)\b", re.I)


@dataclass
class Amount:
    value: float
    currency: str | None
    raw: str
    is_total: bool = False


@dataclass
class Entities:
    order_ids: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    amounts: list[Amount] = field(default_factory=list)
    product_codes: list[str] = field(default_factory=list)
    products: list[str] = field(default_factory=list)
    error_codes: list[str] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    names: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def total_amount(self) -> Amount | None:
        totals = [a for a in self.amounts if a.is_total]
        if totals:
            return totals[-1]
        return self.amounts[0] if len(self.amounts) == 1 else None

    def protected_spans(self) -> list[str]:
        """Strings that must survive translation/normalisation unchanged."""
        out = list(self.order_ids) + list(self.product_codes) + list(self.error_codes) + list(self.names)
        out += [a.raw for a in self.amounts] + list(self.emails) + list(self.phones)
        return sorted(set(out), key=len, reverse=True)


def _uniq(seq):
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _num(s: str) -> float:
    return float(re.sub(r"[,\s]", "", s))


def extract_entities(text: str, cfg=None) -> Entities:
    t = text or ""
    order_patterns = (cfg.get("entities.order_id_patterns") if cfg else None) or DEFAULT_ORDER_PATTERNS
    err_patterns = (cfg.get("entities.error_code_patterns") if cfg else None) or DEFAULT_ERROR_PATTERNS
    catalog = (cfg.get("entities.product_codes") if cfg else None) or {}
    names_map = (cfg.get("entities.product_names") if cfg else None) or {}
    e = Entities()
    orders = []
    for p in order_patterns:
        orders += [m.group(0).upper() for m in re.finditer(p, t, re.I)]
    orders += [m.group(1).upper() for m in ORDER_CONTEXT.finditer(t) if re.search(r"\d", m.group(1))]
    e.order_ids = _uniq(orders)
    codes = []
    for code in catalog:
        if re.search(rf"\b{re.escape(code)}\b", t, re.I):
            codes.append(code.upper())
    e.product_codes = _uniq(codes)
    prods = [catalog[c] for c in e.product_codes if c in catalog]
    low = t.lower()
    for alias, product in names_map.items():
        if re.search(rf"\b{re.escape(alias.lower())}\b", low):
            prods.append(product)
    e.products = _uniq(prods)
    errs = []
    for p in err_patterns:
        errs += [m.group(0).upper().replace(" ", "") for m in re.finditer(p, t, re.I)]
    errs += [m.group(1).upper() for m in ERROR_CONTEXT.finditer(t)]
    e.error_codes = _uniq(x for x in errs if x not in e.product_codes and x not in e.order_ids)
    e.dates = _uniq(d.isoformat() for d in extract_dates(t))
    amounts = []
    for line in t.splitlines() or [t]:
        is_total = bool(TOTAL_LINE.search(line))
        for m in AMOUNT_PRE.finditer(line):
            amounts.append(Amount(_num(m.group(2)), CUR_NORM.get(m.group(1).lower().rstrip("."), None)
                                  or CUR_NORM.get(m.group(1).lower()), m.group(0).strip(), is_total))
        for m in AMOUNT_POST.finditer(line):
            amounts.append(Amount(_num(m.group(1)), CUR_NORM.get(m.group(2).lower()), m.group(0).strip(), is_total))
    seen = set()
    for a in amounts:
        if (a.value, a.raw) not in seen:
            seen.add((a.value, a.raw))
            e.amounts.append(a)
    e.emails = _uniq(EMAIL.findall(t))
    e.phones = _uniq(m.group(0) for m in PHONE.finditer(t) if len(re.sub(r"\D", "", m.group(0))) >= 10)
    names = []
    for m in NAME.finditer(t):
        cand = m.group(1).strip()
        first = cand.split()[0].lower()
        if first in NAME_STOP:
            continue
        cand = " ".join(w for w in cand.split() if w.lower() not in NAME_STOP and w[0].isupper()) or cand
        if cand and cand[0].isupper():
            names.append(cand)
    e.names = _uniq(names)
    return e


def strip_contact_sentences(text: str, cfg=None) -> str:
    """Drop sentences that only introduce the customer ("My name is Sam Roy, sam@x.com") so they don't
    dilute intent detection and retrieval. The details themselves are captured separately."""
    parts = re.split(r"(?<=[.!?])\s+", text or "")
    kept = []
    for p in parts:
        e = extract_entities(p, cfg)
        if e.names or e.emails or e.phones:
            rest = p
            for x in e.names + e.emails + e.phones:
                rest = rest.replace(x, " ")
            rest = re.sub(r"\b(my name is|i am|i'm|this is|email|e-mail|phone|mobile|contact|reach me at|at|or|and|is|me)\b", " ",
                          rest, flags=re.I)
            if len(re.findall(r"[^\W\d_]{3,}", rest)) < 3:
                continue
        kept.append(p)
    return " ".join(kept) if kept else text
