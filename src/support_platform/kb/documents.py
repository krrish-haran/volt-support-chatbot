"""Document loading, metadata and chunking.

Supported sources
  .md / .txt  - optional YAML front matter between '---' lines
  .json       - {"metadata": {...}, "content": "..."}  or  {"metadata":..., "faqs":[{"question","answer"}]}
  .csv        - FAQ sheet with prompt/response (or question/answer) columns (original dataset format)
  .pdf        - text extracted with pypdf
Sidecar metadata: '<file>.meta.yaml' next to any file (wins over defaults; front matter wins over sidecar).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

DOC_TYPES = {"faq", "policy", "product", "review", "troubleshooting"}
ACCESS_LEVELS = {"public", "internal", "restricted"}
REQUIRED_METADATA = ("version", "product", "region", "access_level", "effective_date")


class DocumentError(Exception):
    """Raised for invalid/corrupted/unsupported documents (goes to quarantine)."""


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_version: int
    title: str
    text: str
    metadata: dict
    answer_text: str | None = None   # FAQ: the response part, used verbatim when answering

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    metadata: dict
    path: str
    file_hash: str
    faqs: list[tuple[str, str]] = field(default_factory=list)

    @property
    def content_hash(self) -> str:
        return content_hash(self.text if not self.faqs else "\n".join(q + "\n" + a for q, a in self.faqs))


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(normalise_text(text).encode("utf-8")).hexdigest()


def shingles(text: str, k: int = 5) -> set[str]:
    words = re.findall(r"\w+", normalise_text(text))
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise DocumentError("text is not valid UTF-8/CP1252")


def _parse_date(value: Any, name: str) -> str | None:
    if value in (None, "", "null"):
        return None
    if isinstance(value, date):
        return value.isoformat()
    try:
        return date.fromisoformat(str(value)).isoformat()
    except ValueError as exc:
        raise DocumentError(f"metadata {name} is not an ISO date: {value!r}") from exc


def canonical_language(tag) -> str:
    """BCP-47 casing: language lower-case, script title-case ("hi-latn" -> "hi-Latn")."""
    parts = str(tag).replace("_", "-").split("-")
    out = [parts[0].lower()]
    for p in parts[1:]:
        out.append(p.title() if len(p) == 4 else p.upper() if len(p) == 2 else p.lower())
    return "-".join(out)


def normalise_metadata(meta: dict, path: Path) -> dict:
    m = dict(meta or {})
    missing = [k for k in REQUIRED_METADATA if m.get(k) in (None, "")]
    if missing:
        raise DocumentError(f"missing required metadata: {', '.join(missing)}")
    try:
        m["version"] = int(m["version"])
    except (TypeError, ValueError) as exc:
        raise DocumentError("metadata version must be an integer") from exc
    m["access_level"] = str(m["access_level"]).lower()
    if m["access_level"] not in ACCESS_LEVELS:
        raise DocumentError(f"invalid access_level {m['access_level']!r}")
    m["doc_type"] = str(m.get("doc_type", "faq" if path.suffix == ".csv" else "policy")).lower()
    if m["doc_type"] not in DOC_TYPES:
        raise DocumentError(f"invalid doc_type {m['doc_type']!r}")
    m["effective_date"] = _parse_date(m.get("effective_date"), "effective_date")
    m["expiry_date"] = _parse_date(m.get("expiry_date"), "expiry_date")
    if m["expiry_date"] and m["expiry_date"] <= m["effective_date"]:
        raise DocumentError("expiry_date must be after effective_date")
    m["product"] = str(m["product"]).lower()
    m["region"] = str(m["region"]).lower()
    m["language"] = canonical_language(m.get("language") or "en")
    if m.get("translation_of"):
        m["translation_of"] = str(m["translation_of"]).lower()
    m.setdefault("policy_key", m.get("doc_id") or path.stem)
    m["policy_key"] = str(m["policy_key"]).lower()
    return m


def _front_matter(text: str) -> tuple[dict, str]:
    if text.startswith("---"):
        parts = text.split("\n---", 1)
        if len(parts) == 2:
            try:
                meta = yaml.safe_load(parts[0].lstrip("-\n")) or {}
            except yaml.YAMLError as exc:
                raise DocumentError(f"invalid front matter: {exc}") from exc
            if not isinstance(meta, dict):
                raise DocumentError("front matter must be a mapping")
            return meta, parts[1].lstrip("-\n")
    return {}, text


def _sidecar(path: Path) -> dict:
    side = path.with_name(path.name + ".meta.yaml")
    if side.exists():
        try:
            data = yaml.safe_load(side.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise DocumentError(f"invalid sidecar metadata: {exc}") from exc
        return data if isinstance(data, dict) else {}
    return {}


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise DocumentError("encrypted PDF")
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"corrupted PDF: {exc.__class__.__name__}") from exc


def load_document(path: Path, root: Path, data: bytes | None = None) -> Document:
    data = path.read_bytes() if data is None else data
    rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
    meta = _sidecar(path)
    faqs: list[tuple[str, str]] = []
    ext = path.suffix.lower()
    if ext in (".md", ".txt"):
        fm, body = _front_matter(_decode(data))
        meta.update(fm)
        text = body
    elif ext == ".json":
        try:
            obj = json.loads(_decode(data))
        except json.JSONDecodeError as exc:
            raise DocumentError(f"invalid JSON: {exc.msg}") from exc
        if not isinstance(obj, dict):
            raise DocumentError("JSON document must be an object")
        meta.update(obj.get("metadata") or {})
        if "faqs" in obj:
            faqs = [(str(f["question"]), str(f["answer"])) for f in obj["faqs"]]
            text = "\n".join(q + "\n" + a for q, a in faqs)
        else:
            text = str(obj.get("content", ""))
    elif ext == ".csv":
        reader = csv.DictReader(io.StringIO(_decode(data)))
        cols = {c.lower().strip(): c for c in (reader.fieldnames or [])}
        qcol = cols.get("prompt") or cols.get("question")
        acol = cols.get("response") or cols.get("answer")
        if not qcol or not acol:
            raise DocumentError("CSV needs prompt/response or question/answer columns")
        for row in reader:
            q, a = (row.get(qcol) or "").strip(), (row.get(acol) or "").strip()
            if q and a:
                faqs.append((q, a))
        meta.setdefault("doc_type", "faq")
        text = "\n".join(q + "\n" + a for q, a in faqs)
    elif ext == ".pdf":
        text = _pdf_text(data)
    else:
        raise DocumentError(f"unsupported file type {ext}")
    if not normalise_text(text):
        raise DocumentError("document has no extractable text")
    doc_id = str(meta.get("doc_id") or Path(rel).with_suffix("").as_posix()).lower()
    meta["doc_id"] = doc_id
    meta = normalise_metadata(meta, path)
    title = str(meta.get("title") or Path(rel).stem.replace("_", " ").title())
    return Document(doc_id, title, text.strip(), meta, rel, file_sha256(data), faqs)


def chunk_document(doc: Document, size: int = 180, overlap: int = 30) -> list[Chunk]:
    meta = {k: v for k, v in doc.metadata.items()}
    meta["source"] = doc.path
    meta["title"] = doc.title
    ver = int(meta["version"])
    chunks: list[Chunk] = []
    if doc.faqs:
        if meta.get("translation_of"):
            # approved FAQ translation: answers kept in row order so a cited row maps to its translation
            meta["paragraphs"] = [re.sub(r"[ \t]+", " ", a) for _q, a in doc.faqs]
        for i, (q, a) in enumerate(doc.faqs):
            chunks.append(Chunk(f"{doc.doc_id}#v{ver}#{i}", doc.doc_id, ver, doc.title,
                                f"{q}\n{a}", meta, answer_text=a))
        return chunks
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc.text) if p.strip()]
    # paragraph list kept per document: answers are rendered paragraph-aligned, so an approved
    # translation (same paragraph order, same version) can replace the English text exactly
    meta["paragraphs"] = [re.sub(r"\s+", " ", p) for p in paragraphs]
    buf: list[str] = []
    idx = 0

    def flush():
        nonlocal buf, idx
        if buf:
            chunks.append(Chunk(f"{doc.doc_id}#v{ver}#{idx}", doc.doc_id, ver, doc.title, " ".join(buf), meta))
            idx += 1
            buf = buf[-overlap:] if overlap else []

    for para in paragraphs:
        words = para.split()
        if buf and len(buf) + len(words) > size:
            flush()
            buf = []
        if len(words) > size:
            # a paragraph longer than one chunk is split between sentences, never mid-sentence; the last
            # sentence of a piece is repeated at the start of the next (overlap), so each piece reads on its own
            sents = [s.split() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", para) if s.strip()]
            piece: list[str] = []
            for sw in sents:
                if piece and len(piece) + len(sw) > size:
                    buf = piece
                    flush()
                    last = " ".join(piece)
                    # overlap = the last whole sentence(s) within `overlap` words
                    cut = max(last.rfind(". ", 0, len(last) - 1), last.rfind("! "), last.rfind("? "))
                    tail = last[cut + 2:].split() if cut > 0 and len(last[cut + 2:].split()) <= overlap else []
                    piece = list(tail)
                while len(sw) > size:          # one sentence longer than a chunk: words, as before
                    buf = piece + sw[:size - len(piece)]
                    flush()
                    sw = sw[size - len(piece) - overlap:]
                    piece = []
                piece.extend(sw)
            buf = piece
            continue
        buf.extend(words)
    flush()
    return chunks


def _recursive_split(text: str, size: int, seps=("\n\n", "\n", ". ", " ")) -> list[str]:
    """LangChain-style RecursiveCharacterTextSplitter: split on the coarsest separator that keeps pieces <= size."""
    if len(text) <= size:
        return [text]
    for sep in seps:
        if sep in text:
            parts, out, cur = text.split(sep), [], ""
            for part in parts:
                piece = part + (sep if sep.strip() else " ")
                if len(cur) + len(piece) <= size:
                    cur += piece
                else:
                    if cur:
                        out.append(cur)
                    cur = piece if len(piece) <= size else ""
                    if len(piece) > size:
                        out.extend(_recursive_split(part, size, seps[seps.index(sep) + 1:] or (" ",)))
            if cur:
                out.append(cur)
            return [o.strip() for o in out if o.strip()]
    return [text[i:i + size] for i in range(0, len(text), size)]


def recursive_chunk_document(doc: Document, size: int = 1000, overlap: int = 150) -> list[Chunk]:
    """Baseline for the chunking experiment (scripts/rag_experiments.py): fixed character windows with overlap,
    split recursively on paragraph / line / sentence / word boundaries. FAQ rows stay one chunk each."""
    if doc.faqs:
        return chunk_document(doc)
    meta = {k: v for k, v in doc.metadata.items()}
    meta["source"], meta["title"] = doc.path, doc.title
    meta["paragraphs"] = [re.sub(r"\s+", " ", p.strip()) for p in re.split(r"\n\s*\n", doc.text) if p.strip()]
    ver = int(meta["version"])
    pieces = _recursive_split(doc.text.strip(), size)
    chunks = []
    for i, piece in enumerate(pieces):
        prev_tail = pieces[i - 1][-overlap:] if i and overlap else ""
        text = (prev_tail + " " + piece).strip() if prev_tail else piece
        chunks.append(Chunk(f"{doc.doc_id}#v{ver}#{i}", doc.doc_id, ver, doc.title, re.sub(r"[ \t]+", " ", text), meta))
    return chunks
