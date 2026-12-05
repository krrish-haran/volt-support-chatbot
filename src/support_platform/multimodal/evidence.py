"""Compare what the customer wrote with what the uploaded file shows.

Values read with low OCR confidence are reported as *uncertain* and never used as
facts. Missing values stay missing - nothing is inferred or filled in.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..entities import Entities
from .ocr import OCRResult

BLOCKING_QUALITY = {"blurred", "low_resolution", "no_text_found", "low_ocr_confidence"}


@dataclass
class EvidenceReport:
    status: str                         # consistent | conflict | insufficient_quality | no_relevant_data
    verified: dict = field(default_factory=dict)
    uncertain: dict = field(default_factory=dict)
    conflicts: list[dict] = field(default_factory=list)
    matches: list[str] = field(default_factory=list)
    quality_issues: list[str] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _split_by_conf(values: list[str], ocr: OCRResult, min_conf: float) -> tuple[list[str], list[str]]:
    ok, unsure = [], []
    for v in values:
        (ok if ocr.token_confidence(v) >= min_conf else unsure).append(v)
    return ok, unsure


def compare_evidence(msg: Entities, file_ents: Entities, ocr: OCRResult, min_conf: float = 55.0,
                     tolerance: float = 0.01) -> EvidenceReport:
    rep = EvidenceReport(status="consistent", quality_issues=list(ocr.quality_issues))
    if ocr.source == "ocr" and BLOCKING_QUALITY & set(ocr.quality_issues):
        rep.status = "insufficient_quality"
        rep.message = ("I can't read this file reliably (" + ", ".join(sorted(BLOCKING_QUALITY & set(ocr.quality_issues)))
                       + "). Please upload a clearer photo or the original PDF invoice. I won't guess the values.")
        return rep

    for fname in ("order_ids", "dates", "product_codes", "error_codes"):
        ok, unsure = _split_by_conf(getattr(file_ents, fname), ocr, min_conf)
        if ok:
            rep.verified[fname] = ok
        if unsure:
            rep.uncertain[fname] = unsure
    amounts_ok, amounts_unsure = [], []
    for a in file_ents.amounts:
        (amounts_ok if ocr.token_confidence(a.raw.split()[-1]) >= min_conf else amounts_unsure).append(a)
    if amounts_ok:
        rep.verified["amounts"] = [{"value": a.value, "currency": a.currency, "is_total": a.is_total} for a in amounts_ok]
    if amounts_unsure:
        rep.uncertain["amounts"] = [a.raw for a in amounts_unsure]
    if file_ents.products:
        rep.verified["products"] = file_ents.products

    if not rep.verified:
        rep.status = "no_relevant_data" if not rep.uncertain else "insufficient_quality"
        rep.message = ("I couldn't find an order ID, date, amount, product or error code in this file. "
                       "Could you upload the invoice or a screenshot that shows them?") if not rep.uncertain else (
                       "Some values in this file are unclear, so I won't rely on them. Please upload a clearer copy.")
        return rep

    def check(field_name: str, mine: list[str], theirs: list[str], label: str):
        if mine and theirs:
            if set(mine) & set(theirs):
                rep.matches.append(label)
            else:
                rep.conflicts.append({"field": label, "message_says": mine, "file_shows": theirs})

    check("order_ids", msg.order_ids, rep.verified.get("order_ids", []), "order ID")
    check("dates", msg.dates, rep.verified.get("dates", []), "date")
    check("products", msg.products, rep.verified.get("products", []), "product")
    check("error_codes", msg.error_codes, rep.verified.get("error_codes", []), "error code")
    if msg.amounts and amounts_ok:
        file_vals = [a.value for a in amounts_ok]
        for a in msg.amounts:
            if any(abs(a.value - v) <= max(tolerance, tolerance * v) for v in file_vals):
                rep.matches.append("amount")
            else:
                total = next((x for x in amounts_ok if x.is_total), amounts_ok[0])
                rep.conflicts.append({"field": "amount", "message_says": [a.raw],
                                      "file_shows": [f"{total.currency or ''} {total.value:,.2f}".strip()]})
    if rep.conflicts:
        rep.status = "conflict"
        parts = [f"your message says {', '.join(c['message_says'])} but the file shows {', '.join(c['file_shows'])} ({c['field']})"
                 for c in rep.conflicts]
        rep.message = ("The details don't match: " + "; ".join(parts) +
                       ". Could you confirm which is correct, or upload the right document?")
    else:
        rep.message = "Thanks, the file matches the details you gave." if rep.matches else \
            "Thanks, I've read the file."
    return rep
