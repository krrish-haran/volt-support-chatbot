"""LangChain-style entry points: ``create_vector_db()`` and ``get_qa_chain()``.

The classic course pattern (build a vector DB, then ``chain(question) -> {"result", "source_documents"}``),
backed here by the versioned knowledge-base pipeline (MiniLM embeddings in FAISS + TF-IDF) and the guarded
RAG assistant. Useful from a notebook or a script:

    from langchain_helper import create_vector_db, get_qa_chain
    create_vector_db()
    print(get_qa_chain()("Is the Samsung T7 Shield compatible with Mac?")["result"])
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from support_platform.platform import SupportPlatform  # noqa: E402
from support_platform.security.rbac import SYSTEM, Principal  # noqa: E402

_platform: SupportPlatform | None = None


def get_platform() -> SupportPlatform:
    global _platform
    if _platform is None:
        _platform = SupportPlatform()
    return _platform


@dataclass
class SourceDocument:
    page_content: str
    metadata: dict


def create_vector_db() -> dict:
    """Original button: (re)build the knowledge base. Now runs an incremental,
    quality-gated update. The first build activates immediately; later builds wait
    for the maintenance window unless KB_ACTIVATE_IMMEDIATELY=1 (local dev only)."""
    p = get_platform()
    if p.store.active_id() is None:
        return {"activated": p.kb.bootstrap(), "events": ["initial knowledge base built"]}
    p.kb.request_update(SYSTEM)
    events = p.kb.tick()
    if os.environ.get("KB_ACTIVATE_IMMEDIATELY") == "1":
        approved = p.db.query("SELECT version_id FROM kb_versions WHERE status='approved' ORDER BY version_id DESC")
        if approved:
            p.store.activate(approved[0]["version_id"], None)
            events.append(f"activated v{approved[0]['version_id']} immediately (dev override)")
    return {"activated": p.store.active_id(), "events": events}


def get_qa_chain(principal: Principal | None = None):
    p = get_platform()
    who = principal or Principal("streamlit-user", "customer")

    def chain(question: str) -> dict:
        from support_platform.language.choice import explicit_language, response_language
        from support_platform.language.detect import detect_language
        from support_platform.responses import render_answer
        res = p.ask(question, who)
        docs = [SourceDocument(c.label(), {"source": c.source, "doc_id": c.doc_id, "version": c.version})
                for c in res.citations]
        # answer in the language the question was asked in (approved translations of the cited version)
        lr = detect_language(question, p.cfg.get("languages.supported", ["en"]))
        lang = response_language(lr.language, lr.confidence, lr.script, supported=p.cfg.get("languages.supported"),
                                 min_conf=float(p.cfg.get("languages.min_language_confidence", 0.45)), prev=None,
                                 directive=explicit_language(question))[0]
        result = res.render()
        if res.status == "answered" and lang != p.assistant().retriever.source_language:
            result = render_answer(res, lang, p.assistant().retriever, "staff" if who.role != "customer" else "customer",
                                   cfg=p.cfg)[0]
        return {"query": question, "result": result, "source_documents": docs, "status": res.status, "language": lang}

    return chain


if __name__ == "__main__":
    create_vector_db()
    chain = get_qa_chain()
    print(chain("Is the Samsung T7 Shield compatible with Mac?"))
