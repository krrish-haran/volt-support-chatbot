"""Upload safety: type sniffing (never trust extension or declared MIME), size and
pixel limits, integrity checks, active-content detection, safe storage names."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

from PIL import Image

SIGNATURES = [
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"%PDF-", "application/pdf"),
]
BLOCKED_SIGNATURES = [
    (b"MZ", "windows executable"), (b"\x7fELF", "ELF executable"), (b"PK\x03\x04", "zip/office archive"),
    (b"Rar!", "rar archive"), (b"\x1f\x8b", "gzip archive"), (b"#!", "script"), (b"\xca\xfe\xba\xbe", "mach-o"),
]
ACTIVE_CONTENT = re.compile(rb"/(JavaScript|JS|Launch|EmbeddedFile|OpenAction|AA|RichMedia|XFA|SubmitForm)\b")
HTML_SCRIPT = re.compile(rb"<\s*(script|iframe|object|embed|svg)\b|javascript:", re.I)
EXT_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
            ".pdf": "application/pdf", ".txt": "text/plain"}


@dataclass
class SafetyResult:
    ok: bool
    mime: str = ""
    reason: str = ""


def sniff(data: bytes) -> str | None:
    for sig, mime in SIGNATURES:
        if data.startswith(sig):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    try:
        data[:65536].decode("utf-8")
        if b"\x00" not in data[:4096]:
            return "text/plain"
    except UnicodeDecodeError:
        pass
    return None


def check_upload(data: bytes, filename: str, allowed_mime: list[str], max_mb: float,
                 max_pixels: int) -> SafetyResult:
    if not data:
        return SafetyResult(False, reason="empty file")
    if len(data) > max_mb * 1024 * 1024:
        return SafetyResult(False, reason=f"file larger than {max_mb} MB")
    for sig, what in BLOCKED_SIGNATURES:
        if data.startswith(sig):
            return SafetyResult(False, reason=f"unsafe file type ({what})")
    mime = sniff(data)
    if mime is None or mime not in allowed_mime:
        return SafetyResult(False, reason=f"unsupported or unrecognised file type ({mime or 'unknown'})")
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    if ext in EXT_MIME and EXT_MIME[ext] != mime:
        return SafetyResult(False, reason=f"file extension {ext} does not match its content ({mime})")
    if mime == "application/pdf":
        if ACTIVE_CONTENT.search(data):
            return SafetyResult(False, reason="PDF contains active content (scripts, launch actions or embedded files)")
        if b"%%EOF" not in data[-2048:]:
            return SafetyResult(False, reason="PDF is truncated or corrupted")
    elif mime.startswith("image/"):
        try:
            with Image.open(io.BytesIO(data)) as im:
                w, h = im.size
                if w * h > max_pixels:
                    return SafetyResult(False, reason="image dimensions exceed the safety limit")
                im.verify()
        except Image.DecompressionBombError:
            return SafetyResult(False, reason="image dimensions exceed the safety limit")
        except Exception:
            return SafetyResult(False, reason="image is corrupted or unreadable")
    else:  # text/plain
        if HTML_SCRIPT.search(data):
            return SafetyResult(False, reason="text file contains script/HTML active content")
    return SafetyResult(True, mime=mime)
