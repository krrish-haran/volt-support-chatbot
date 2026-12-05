"""Customer-facing rendering.

* Answers are rendered in the customer's language. Where an approved translation of
  the *same document version* exists, its paragraph-aligned text replaces the
  English source text; otherwise the English text is shown behind a localised
  "only available in English" line (no machine translation of policy text
  without a model).
* Citations show title, version and dates only. Internal file paths appear only
  for staff (``audience="staff"``).
* ``customer_safe`` strips anything internal from the final reply: stack traces,
  placeholder tokens, file paths, condition codes, diagnostic labels.
* ``public_view`` is what a customer-role API caller receives.
"""
from __future__ import annotations

import re
from datetime import date

from .language.templates import T, t
from .rag.assistant import AnswerResult
from .rag.retriever import Retriever

INTERNAL_TOKENS = re.compile(
    r"⟦\d+⟧|\bINSUFFICIENT_EVIDENCE\b|\b(high_risk|guard):[a-z_]+\b|\b(unresolved_conversation|repeated_negative|"
    r"unresolved_negative_timeout|customer_requested_human|urgent_complaint|after_hours_complaint|policy_exception|"
    r"account_specific|payment_dispute|no_evidence|clarify_product|refused_injection|unknown_code|doc_id|chunk_id|"
    r"session_id|principal|kb_version)\b")
PATHS = re.compile(r"(?<![\w@])(?:[\w-]+/)+[\w.-]+\.(?:md|csv|json|pdf|txt|py|yaml)\b|\b[\w-]+\.(?:md|csv|py|yaml)\b")
TRACE = re.compile(r"Traceback \(most recent call last\):.*", re.S)


MONTHS = {
    "en": "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(),
    "hi": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split(),
    "es": "ene feb mar abr may jun jul ago sep oct nov dic".split(),
    "fr": "janv. févr. mars avr. mai juin juil. août sept. oct. nov. déc.".split(),
    "hi-Latn": "Jan Feb March April May June July Aug Sept Oct Nov Dec".split(),
}


def _fmt_date(iso: str | None, lang: str = "en") -> str:
    if not iso:
        return ""
    try:
        d = date.fromisoformat(iso)
    except ValueError:
        return iso
    return f"{d.day} {MONTHS.get(lang, MONTHS['en'])[d.month - 1]} {d.year}"


def product_label(product: str, cfg=None) -> str:
    names = (cfg.get("entities.product_display") if cfg else None) or {}
    return names.get(product) or product.replace("_", " ").title().replace("Bi ", "BI ")


def citation_label(n: int, title: str, cit, lang: str, audience: str) -> str:
    key = "citation_expires" if cit.expiry_date else "citation"
    label = f"[{n}] " + t(lang, key, title=title, version=cit.version, date=_fmt_date(cit.effective_date, lang),
                          expiry=_fmt_date(cit.expiry_date, lang))
    if audience == "staff":
        label += f" - {cit.source}"
    return label


def _translated_sentences(part: dict, lang: str, retriever: Retriever, cfg=None) -> tuple[list[str], str | None]:
    """Approved translation of exactly the cited text, or ([], None).

    * documents: the same paragraphs, from a translation of the same version;
    * FAQ rows: the translated answer of the same row, from a translation of the same version.
    Links in the translation go through the same link check as the source."""
    tr = retriever.translation(part["doc_id"], lang, part["version"])
    if not tr:
        return [], None
    paras = tr.metadata.get("paragraphs") or []
    if part.get("faq"):
        row = part.get("row")
        if row is None or row >= len(paras) or not paras[row].strip():
            return [], None
        texts = [paras[row]]
    elif part["paragraphs"] and all(i < len(paras) for i in part["paragraphs"]):
        texts = [paras[i] for i in part["paragraphs"]]
    else:
        return [], None
    if cfg is not None:
        from .rag.links import filter_links
        texts = [filter_links(x, cfg)[0] for x in texts]
    return texts, tr.title


def render_answer(res: AnswerResult, lang: str, retriever: Retriever, audience: str = "customer",
                  heading: str | None = None, cfg=None, translate=None) -> tuple[str, bool]:
    """Returns (text, fully_localised).

    ``translate`` (optional): text -> text in ``lang``; used only where no approved translation exists. It must raise
    on failure (the checked LLM translation does), and then the English source text is shown behind a notice."""
    def _try(text: str):
        if translate is None:
            return None
        try:
            return translate(text)
        except Exception:  # noqa: BLE001 - fall back to the English source with a notice
            return None

    if res.parts is None:  # LLM-written answer
        body, labels, localised = res.answer, [citation_label(c.n, c.title, c, lang, audience) for c in res.citations], lang == "en"
        if lang != retriever.source_language:
            tr = _try(body)
            if tr:
                body, localised = tr, True
    else:
        segments, labels, localised = [], [], True
        for part in res.parts:
            cit = res.citations[part["n"] - 1]
            title = cit.title
            sentences = part["sentences"]
            if lang != retriever.source_language:
                texts, tr_title = _translated_sentences(part, lang, retriever, cfg)
                if texts:
                    sentences = texts
                    title = tr_title
                else:
                    tr = _try(" ".join(s.rstrip() for s in sentences))
                    if tr:
                        sentences = [tr]
                    else:
                        localised = False
            if len(sentences) >= 3 and lang == retriever.source_language \
                    and min(len(x.strip()) for x in sentences) >= 25:
                # no LLM to write prose: several separate points from the document read better as a list
                segments.append("\n".join(f"- {s.rstrip()} [{part['n']}]" for s in sentences))
            else:
                segments.append(" ".join(f"{s.rstrip()} [{part['n']}]" for s in sentences))
            labels.append(citation_label(part["n"], title, cit, lang, audience))
        body = "\n\n".join(segments) if any("\n- " in x or x.startswith("- ") for x in segments) else " ".join(segments)
        if res.historical:
            body = t(lang, "policy_on_date", date=_fmt_date(res.reference_date, lang)) + " " + body
        if res.claim_note:
            body += " " + t(lang, "claim_note")
    body = body.replace("[link removed]", t(lang, "link_removed_inline"))
    lines = [heading] if heading else []
    if lang != retriever.source_language and not localised:
        lines.append(t(lang, "answer_lead_untranslated"))
    lines.append(body)
    if res.links_removed:
        lines.append(t(lang, "link_note"))
    text = "\n".join(lines)
    if labels:
        text += "\n\n" + t(lang, "sources_heading") + "\n" + "\n".join(labels)
    return text, localised


def customer_safe(text: str) -> str:
    text = TRACE.sub("", text or "")
    text = INTERNAL_TOKENS.sub("", text)
    text = PATHS.sub("", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+-\s*$", "", text, flags=re.M)
    return text.strip()


PUBLIC_TICKET = ("ticket_id", "status", "priority", "team")


def public_view(result: dict) -> dict:
    """The subset of a chat turn that a customer-facing client may show."""
    ticket = result.get("ticket")
    upload = result.get("upload") or {}
    return {
        "session_id": result.get("session_id"),
        "reply": customer_safe(result.get("reply", "")),
        "language": result.get("language"),
        "ticket": {k: ticket.get(k) for k in PUBLIC_TICKET if k in ticket} if ticket else None,
        "notifications": [customer_safe(n) for n in result.get("notifications", [])],
        "upload": {"status": upload.get("status"), "job_id": upload.get("job_id")} if upload else None,
        "sources": [{"n": c.get("n"), "title": c.get("title"), "version": c.get("version"),
                     "effective_date": c.get("effective_date")}
                    for a in result.get("answers", []) for c in a.get("citations", [])],
        # how well the documents support each answer, the current issue (multi-turn memory) and tap-to-answer options
        "evidence": [a.get("evidence") for a in result.get("answers", []) if a.get("evidence")],
        "issue": result.get("issue"),
        "quick_replies": list(result.get("quick_replies") or []),
        "awaiting": result.get("awaiting"),
    }


def _values_text(v: dict, lang: str) -> str:
    parts = []
    if v.get("order_ids"):
        parts.append(t(lang, "f_order") + " " + ", ".join(v["order_ids"]))
    if v.get("dates"):
        parts.append(t(lang, "f_date") + " " + ", ".join(v["dates"]))
    totals = [a for a in v.get("amounts", []) if a.get("is_total")] or v.get("amounts", [])[:1]
    if totals:
        a = totals[-1]
        parts.append(f"{t(lang, 'f_amount')} {(a.get('currency') or '')} {a['value']:,.2f}".replace("  ", " "))
    if v.get("product_codes"):
        parts.append(t(lang, "f_product") + " " + ", ".join(v["product_codes"]))
    if v.get("error_codes"):
        parts.append(t(lang, "f_error") + " " + ", ".join(v["error_codes"]))
    return "; ".join(parts)


def upload_reply(res: dict, lang: str) -> str:
    """The customer-facing result of a file check, in the customer's language. Only values the
    OCR read with enough confidence are repeated; nothing is filled in."""
    status = res.get("status")
    if status == "rejected":
        return t(lang, "up_hidden" if res.get("reason") == "hidden_instructions" else "up_rejected")
    if status == "processing_in_background":
        return t(lang, "up_background")
    ev = res.get("evidence") or {}
    if status == "insufficient_quality":
        blocking = set(ev.get("quality_issues") or []) & {"blurred", "low_resolution", "no_text_found", "low_ocr_confidence"}
        return t(lang, "up_quality" if blocking or not ev.get("uncertain") else "up_unclear")
    if status == "no_relevant_data":
        return t(lang, "up_no_data")
    if status == "conflict":
        items = [t(lang, "up_conflict_item", says=", ".join(c["message_says"]), shows=", ".join(c["file_shows"]),
                   field=t(lang, "f_" + c["field"]) if ("f_" + c["field"]) in T.get(lang, {}) else c["field"])
                 for c in ev.get("conflicts", [])]
        return t(lang, "up_conflict", details="; ".join(items))
    text = t(lang, "up_match" if ev.get("matches") else "up_read")
    values = _values_text(ev.get("verified") or {}, lang)
    return text + (" " + t(lang, "up_values", values=values) if values else "")
