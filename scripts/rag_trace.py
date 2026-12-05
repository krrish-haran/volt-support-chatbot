"""Show, step by step, that the chatbot answers the way RAG works: Retrieve -> Augment -> Generate -> Verify.

For each question it records what really happened inside the running system:
  1. the query and the embedding model; the top passages with their dense (FAISS, MiniLM) and sparse (TF-IDF)
     scores and the fused score - the RETRIEVAL step;
  2. the exact passages handed to the model and the exact prompt messages - the AUGMENTATION step;
  3. the model's raw output - the GENERATION step;
  4. the per-sentence check of that output against the passages, and the final reply - the VERIFICATION step.

    python scripts/rag_trace.py                      # uses the configured model (Groq with GROQ_API_KEY)
    python scripts/rag_trace.py --provider hf_local  # offline: Qwen2.5-1.5B-Instruct on CPU (slow)
-> docs/RAG_TRACE.md
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "docs").mkdir(exist_ok=True)   # generated reports go here (re-created if the folder was removed)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("SUPPORT_DEMO_PASSWORD", "Trace-Only-Password-1")

from run_eval import build_platform  # noqa: E402
from support_platform.config import Config  # noqa: E402
from support_platform.rag.grounding import split_sentences, verify_answer  # noqa: E402
from support_platform.rag.llm import make_llm  # noqa: E402
from support_platform.rag.prompts import build_messages  # noqa: E402
from support_platform.security.rbac import Principal  # noqa: E402

QUESTIONS = ["How long do I have to return a product?",
             "What do customers complain about with the WYZE Cam v3?",
             "Does the warranty cover accidental damage on my Galaxy Watch 3?"]


class Recorder:
    """Wraps the real model: records the passages and prompt it receives and the text it returns."""

    def __init__(self, inner):
        self.inner, self.calls = inner, []
        self.model, self.name = getattr(inner, "model", "?"), getattr(inner, "name", "?")

    def generate(self, question, sources, tone="neutral", language="en", history=None):
        out = self.inner.generate(question, sources, tone=tone, language=language)
        self.calls.append({"question": question, "sources": list(sources),
                           "messages": build_messages(question, sources, tone, "English"), "output": out})
        return out

    def chat(self, messages):
        return self.inner.chat(messages)


def main(provider: str | None) -> None:
    L = ["# RAG trace - Retrieve, Augment, Generate, Verify", "",
         f"Generated {datetime.now().isoformat(timespec='seconds')} by `python scripts/rag_trace.py"
         f"{' --provider ' + provider if provider else ''}`.", ""]
    with tempfile.TemporaryDirectory() as tmp:
        p = build_platform(Path(tmp))
        try:
            cfg = Config(overrides={"llm": {"provider": provider}}) if provider else p.cfg
            llm = make_llm(cfg)
            rec = Recorder(llm) if llm is not None else None
            p.set_llm(rec)
            a = p.assistant()
            dense_name = getattr(getattr(a.index.embedder, "dense", None), "model_name", None)
            L += [f"Embeddings: dense **{dense_name or 'none'}** in a FAISS index + sparse TF-IDF "
                  f"(`{a.index.embedder.__class__.__name__}`), index mode **{a.index.mode}**, "
                  f"{len(a.index.chunks)} chunks. Answer model: **{rec.model + ' (' + rec.name + ')' if rec else 'none - extractive'}**.", ""]
            who = Principal("trace", "customer")
            for q in QUESTIONS:
                L += [f"## \"{q}\"", "", "### 1. Retrieve", "",
                      "| # | Document | Dense (FAISS) | Sparse (TF-IDF) | Fused | After re-ranking |", "|---|---|---|---|---|---|"]
                parts = a.index.channel_scores(q) if hasattr(a.index, "channel_scores") else {}
                hits = a.retriever.retrieve(q, who, p.clock.now().date(), k=5,
                                            product=(a.retriever.detect_products(q) or [None])[0]).hits
                for i, h in enumerate(hits, 1):
                    idx = a.index.chunks.index(h.chunk)
                    d = parts.get("dense")
                    sp = parts.get("sparse")
                    L.append(f"| {i} | {h.chunk.doc_id} | {'-' if d is None else f'{float(d[idx]):.3f}'} | "
                             f"{'-' if sp is None else f'{float(sp[idx]):.3f}'} | "
                             f"{float(a.index.scores(q)[idx]):.3f} | {h.score:.3f} |")
                n0 = len(rec.calls) if rec else 0
                res = a.answer(q, who, p.clock.now().date())
                L += ["", f"Status: **{res.status}**, best relevance {res.retrieval_score:.3f} "
                      f"(threshold {p.cfg.get('rag.min_relevance')}).", ""]
                call = rec.calls[n0] if rec and len(rec.calls) > n0 else None
                if call:
                    L += ["### 2. Augment - the passages and prompt sent to the model", ""]
                    for i, s in enumerate(call["sources"], 1):
                        L += [f"**SOURCE [{i}]** ({len(s.split())} words): {s[:600]}{'...' if len(s) > 600 else ''}", ""]
                    L += ["<details><summary>Exact prompt messages</summary>", "", "```"]
                    for m in call["messages"]:
                        L += [f"[{m['role']}]", m["content"][:3000], ""]
                    L += ["```", "</details>", "", "### 3. Generate - raw model output", "", "```", call["output"], "```", ""]
                    rep = verify_answer(call["output"], call["sources"], float(p.cfg.get("rag.grounding_min_overlap", 0.5)))
                    L += ["### 4. Verify - every sentence against the cited passage", "", "| Sentence | Supported |", "|---|---|"]
                    for snt in split_sentences(call["output"]):
                        L.append(f"| {snt.replace('|', '/')[:200]} | {'yes' if snt in rep.supported else '**removed**'} |")
                else:
                    L += ["### 2-3. No model configured: the answer is quoted from the retrieved passages (extractive)", ""]
                L += ["", "### Final reply", "", res.answer, "", "Cited: " + ", ".join(c.doc_id for c in res.citations), ""]
        finally:
            p.queue.shutdown()
    (ROOT / "docs" / "RAG_TRACE.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("-> docs/RAG_TRACE.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=None)
    main(ap.parse_args().provider)
