"""File validation before ingestion. Anything failing here is quarantined."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..security.injection import detect_injection, sanitize
from .documents import Document, DocumentError, load_document

PDF_DANGEROUS = re.compile(rb"/(JavaScript|JS|Launch|EmbeddedFile|OpenAction|AA|RichMedia|XFA)\b")
BINARY_SIGNATURES = (b"MZ", b"\x7fELF", b"PK\x03\x04", b"\xca\xfe\xba\xbe", b"#!")


@dataclass
class ValidationResult:
    ok: bool
    document: Document | None = None
    reason: str = ""
    removed_injections: list[str] | None = None


def validate_file(path: Path, root: Path, allowed_ext: list[str], max_mb: float,
                  injection_quarantine_ratio: float = 0.5) -> ValidationResult:
    ext = path.suffix.lower()
    if ext not in allowed_ext:
        return ValidationResult(False, reason=f"unsupported extension {ext or '(none)'}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        return ValidationResult(False, reason=f"unreadable: {exc.strerror}")
    if not data.strip():
        return ValidationResult(False, reason="empty file")
    if len(data) > max_mb * 1024 * 1024:
        return ValidationResult(False, reason=f"file exceeds {max_mb} MB")
    if ext == ".pdf":
        if not data.startswith(b"%PDF-"):
            return ValidationResult(False, reason="extension .pdf but content is not a PDF")
        if PDF_DANGEROUS.search(data):
            return ValidationResult(False, reason="PDF contains active content (JavaScript/launch/embedded file)")
    else:
        if data.startswith(BINARY_SIGNATURES) or b"\x00" in data[:4096]:
            return ValidationResult(False, reason="binary/executable content in a text document")
    try:
        doc = load_document(path, root, data)
    except DocumentError as exc:
        return ValidationResult(False, reason=str(exc))
    except Exception as exc:  # defensive: any parser crash == corrupted file
        return ValidationResult(False, reason=f"parse failure: {exc.__class__.__name__}")

    # Prompt-injection screening. Mostly-malicious docs are quarantined; otherwise
    # injected sentences are stripped and the doc continues (with an audit note).
    if doc.faqs:
        clean_faqs, removed = [], []
        for q, a in doc.faqs:
            qa, ra = sanitize(a)
            if detect_injection(q).is_injection:
                removed.append(q)
                continue
            removed.extend(ra)
            if qa.strip():
                clean_faqs.append((q, qa))
        total = len(doc.faqs)
        if total and len(removed) / total > injection_quarantine_ratio:
            return ValidationResult(False, reason="document is predominantly prompt-injection content")
        doc.faqs = clean_faqs
        doc.text = "\n".join(q + "\n" + a for q, a in clean_faqs)
    else:
        sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", doc.text) if s.strip()]
        clean, removed = sanitize(doc.text)
        if sentences and len(removed) / len(sentences) > injection_quarantine_ratio:
            return ValidationResult(False, reason="document is predominantly prompt-injection content")
        doc.text = clean
    if not doc.text.strip():
        return ValidationResult(False, reason="no content left after removing unsafe instructions")
    if removed:
        doc.metadata["sanitized_injections"] = len(removed)
    return ValidationResult(True, document=doc, removed_injections=removed)
