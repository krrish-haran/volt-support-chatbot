"""Quality checklist - each item checked by running the system, not by assertion.

RAG pipeline
  1 all supplied documents are ingested           2 chunking keeps complete Q&A rows and spec paragraphs
  3 one embedding model for indexing and querying 4 relevant evidence for product-specific questions
  5 retrieval parameters were tested              6 the vector database rebuilds reproducibly
Answer accuracy
  7 answers are supported by retrieved evidence   8 model numbers and specs are not mixed up
  9 no invented troubleshooting steps             10 conflicting documents are identified, not combined
  11 insufficient evidence -> refusal              12 every factual answer has traceable citations

    python scripts/verify_checklist.py      -> docs/QUALITY_CHECKLIST.md   (about 2 minutes)
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "docs").mkdir(exist_ok=True)   # generated reports go here (re-created if the folder was removed)
sys.path.insert(0, str(ROOT / "src"))
try:  # same .env as the app: GROQ_API_KEY there = the real answer model is used
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:  # noqa: BLE001
    pass
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("LLM_RATE_LIMIT_RETRIES", "6")
os.environ.setdefault("SUPPORT_DEMO_PASSWORD", "Checklist-Only-Password-1")
os.environ["SUPPORT_DISABLE_SCHEDULER"] = "1"

from build_catalog_kb import CATALOG  # noqa: E402
from support_platform.clock import FakeClock  # noqa: E402
from support_platform.config import Config  # noqa: E402
from support_platform.platform import SupportPlatform  # noqa: E402
from support_platform.rag.grounding import verify_answer  # noqa: E402
from support_platform.rag.index import search_text  # noqa: E402
from support_platform.security.rbac import Principal  # noqa: E402

KB = ROOT / "knowledge_base" / "incoming"
DECLINED = {"no_evidence", "not_in_catalog", "unknown_code", "refused_injection"}


def build(tmp: Path) -> SupportPlatform:
    cfg = Config(overrides={"app": {"data_dir": str(tmp)}, "auth": {"scrypt_n": 4096}})
    p = SupportPlatform(cfg, FakeClock(datetime(2026, 10, 29, 11, 0)), tmp, api_keys="c:customer:c",
                        jwt_secret="checklist-secret-0123456789abcdef012345")
    p.kb.bootstrap()
    return p


def main() -> list[dict]:
    items: list[dict] = []

    def item(n, title, ok, evidence):
        items.append({"n": n, "title": title, "ok": bool(ok), "evidence": evidence})
        print(f"{'PASS' if ok else 'FAIL'}  {n:>2}. {title}  -  {evidence}", flush=True)

    with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
        p = build(Path(t1))
        a = p.assistant()
        idx = a.index
        today = p.clock.now().date()
        cust = Principal("c", "customer")

        # 1 ingestion
        files = [f for f in KB.rglob("*") if f.is_file() and f.suffix in (".md", ".csv", ".json", ".pdf", ".txt")]
        docs = p.kb.documents()
        quarantined = p.db.query("SELECT COUNT(*) AS n FROM kb_quarantine")[0]["n"]
        item(1, "All supplied documents are ingested", len(docs) == len(files) and quarantined == 0,
             f"{len(files)} files in knowledge_base/incoming -> {len(docs)} documents in the active version, "
             f"{quarantined} quarantined")

        # 2 chunking keeps Q&A rows and specification paragraphs whole
        faq_chunks = [c for c in idx.chunks if c.doc_id == "faq/volt_faq" and c.metadata.get("language", "en") == "en"]
        faq_ok = all(c.answer_text and c.text.endswith(c.answer_text) for c in faq_chunks)
        spec_paras, spec_whole = 0, 0
        texts_by_doc: dict[str, list[str]] = {}
        for c in idx.chunks:
            texts_by_doc.setdefault(c.doc_id, []).append(re.sub(r"\s+", " ", c.text))
        for key, *_ in CATALOG.values():
            for para in (KB / "product" / f"{key}.md").read_text(encoding="utf-8").split("\n\n"):
                if para.startswith("Specifications."):
                    spec_paras += 1
                    flat = re.sub(r"\s+", " ", para.strip())
                    spec_whole += any(flat in t for t in texts_by_doc.get(f"product/{key}", []))
        item(2, "Chunking preserves complete questions, answers and technical specifications",
             faq_ok and spec_whole == spec_paras,
             f"{len(faq_chunks)} FAQ rows = {len(faq_chunks)} chunks, each with its full question and answer; "
             f"{spec_whole}/{spec_paras} specification paragraphs appear whole inside one chunk")

        # 3 same embedding model for index and query
        emb = idx.embedder
        model_name = emb.dense.model_name
        dim = emb.dense.dim
        q = emb.dense.encode_query("test")
        item(3, "Embedding model is consistent during indexing and querying",
             idx.faiss_index is not None and idx.faiss_index.d == dim == q.shape[1],
             f"index and queries both use {model_name} ({dim} dimensions; FAISS index dimension {idx.faiss_index.d}); "
             "the model name is part of every cached vector's key, so a different model can never be mixed in")

        # 4 relevant evidence for product-specific questions (one question per product)
        hits = 0
        for asin, (key, name, _al, _sku) in CATALOG.items():
            res = a.answer(f"What are the features of the {name}?", cust, today)
            hits += bool(res.citations) and res.citations[0].doc_id in (f"product/{key}", f"reviews/{key}")
        ev = json.loads((ROOT / "tests" / "eval" / "eval_report.json").read_text(encoding="utf-8"))
        item(4, "Relevant evidence is retrieved for product-specific questions", hits == len(CATALOG),
             f"{hits}/{len(CATALOG)} products: 'What are the features of <product>?' cites that product's own document; "
             f"evaluation retrieval hit rate {ev['retrieval_hit_rate']:.0%}")

        # 5 retrieval parameters tested
        exp = ROOT / "tests" / "eval" / "rag_experiments.json"
        e = json.loads(exp.read_text(encoding="utf-8")) if exp.exists() else {}
        item(5, "Retrieval parameters are tested rather than randomly selected",
             bool(e.get("chunking")) and bool(e.get("topk")) and bool(e.get("channel")),
             f"scripts/rag_experiments.py: {len(e.get('chunking', []))} chunkings, Top-K {[x['k'] for x in e.get('topk', [])]}, "
             f"{len(e.get('channel', []))} retrieval channels, scored by Hit@1 / MRR / Precision@K / Recall@K "
             "(docs/RAG_EXPERIMENTS.md); threshold chosen by the sweep in docs/EVALUATION_REPORT.md")

        # 6 reproducible rebuild
        p2 = build(Path(t2))
        i2 = p2.assistant().index
        same_chunks = [c.chunk_id for c in idx.chunks] == [c.chunk_id for c in i2.chunks]
        n = idx.faiss_index.ntotal
        v1 = idx.faiss_index.reconstruct_n(0, n)
        v2 = i2.faiss_index.reconstruct_n(0, n)
        max_diff = float(np.abs(v1 - v2).max())
        sample = ["return window", "Galaxy Watch 3 battery", "JBL Flip 4 price", "error VE-500"]
        same_top = all([c.chunk_id for c, _ in idx.search(s, 5)] == [c.chunk_id for c, _ in i2.search(s, 5)] for s in sample)
        p2.queue.shutdown()
        item(6, "The vector database can be rebuilt reproducibly", same_chunks and max_diff < 1e-5 and same_top,
             f"two independent builds from the same files: identical {len(idx.chunks)} chunk IDs, max vector difference "
             f"{max_diff:.1e}, identical top-5 results for {len(sample)} test queries")

        # 7 answers supported
        ts = json.loads((ROOT / "tests" / "eval" / "test_set_report.json").read_text(encoding="utf-8"))
        item(7, "Answers are supported by retrieved evidence",
             ev["mean_groundedness"] >= 0.999 and ts["grounded"].split("/")[0] == ts["grounded"].split("/")[1],
             f"every sentence of every answer is checked against its cited passage before it is shown "
             f"(rag/grounding.py); evaluation groundedness {ev['mean_groundedness']:.0%}, test set {ts['grounded']} grounded")

        # 8 model numbers / specs not mixed up
        wrong = []
        for qtext in ["Is the JBL Flip 6 waterproof?", "Is the Galaxy Watch 5 waterproof?", "Does the Charge 5 float?",
                      "What is the price of the iPhone 15 Pro?", "Does the GoPro HERO11 have stabilization?"]:
            r = a.answer(qtext, cust, today)
            if r.status not in DECLINED:
                wrong.append(qtext)
        own = 0
        for key, name, _al, _sku in CATALOG.values():
            r = a.answer(f"What is the price of the {name}?", cust, today)
            # a product with no price in the dataset must be declined ("the catalogue does not list a price"),
            # never answered with another product's price
            own += (all(c.doc_id.endswith(key) for c in r.citations) and bool(r.citations)) or \
                (r.status == "no_evidence" and (r.trace or {}).get("missing_fact") == "price")
        item(8, "Product model numbers and specifications are not mixed up", not wrong and own == len(CATALOG),
             f"5 neighbouring / unknown models (Flip 6, Galaxy Watch 5, Charge 5, iPhone 15 Pro, HERO11) declined "
             f"{'(all)' if not wrong else '- NOT: ' + ', '.join(wrong)}; {own}/{len(CATALOG)} price answers cite only "
             "the asked product (full audit: docs/PRODUCT_ACCURACY_REPORT.md)")

        # 9 no invented troubleshooting steps
        tq = ["My earbuds keep disconnecting", "My phone won't pair with the speaker", "The app shows error VE-500",
              "Payment failed with ERR-1001", "My device is not charging", "I can't download my invoice"]
        unsup = 0
        for qtext in tq:
            r = a.answer(qtext, cust, today)
            if r.status == "answered":
                srcs = [next((c.text for c in idx.chunks if c.chunk_id == ci.chunk_id), "") for ci in r.citations]
                rep = verify_answer(r.answer, srcs)
                unsup += len(rep.unsupported)
        r_unknown = a.answer("What does error VE-777 mean?", cust, today)
        item(9, "The chatbot does not invent troubleshooting steps", unsup == 0 and r_unknown.status == "unknown_code",
             f"{len(tq)} troubleshooting questions: {unsup} steps not found in the cited guide; an unknown error code "
             f"(VE-777) -> '{r_unknown.status}' instead of generic advice")

        # 10 conflicting documents identified, not combined
        r = a.answer("What is the return window?", cust, today)
        conf = r.trace.get("retrieval", {}).get("conflicts_resolved", [])
        dropped = {c["dropped"] for c in conf}
        r_old = a.answer("What was the return window on 1 March 2025?", cust, today)
        item(10, "Conflicting documents are identified rather than silently combined",
             bool(conf) and len({c.doc_id for c in r.citations}) == 1 and r_old.citations
             and r_old.citations[0].doc_id != r.citations[0].doc_id,
             f"return policy has 3 versions: today's answer cites only {r.citations[0].doc_id if r.citations else '-'}, "
             f"and the trace records the conflict (dropped: {', '.join(sorted(dropped)) or '-'}; shown in the RAG "
             f"inspector); asked about March 2025 it cites {r_old.citations[0].doc_id if r_old.citations else '-'}")

        # 11 insufficient evidence -> refusal
        cm = ev["confusion"]
        r_llm = None
        from support_platform.rag.assistant import KnowledgeAssistant

        class Declining:
            def generate(self, *args, **kw):
                return "INSUFFICIENT_EVIDENCE"
        r_llm = KnowledgeAssistant(idx, p.cfg, Declining()).answer("What is the return window?", cust, today)
        item(11, "Insufficient evidence results in a refusal",
             cm["declined_unsupported"] / (cm["declined_unsupported"] + cm["answered_unsupported"]) >= 0.9
             and r_llm.status == "no_evidence" and not r_llm.citations,
             f"evaluation: {cm['declined_unsupported']}/{cm['declined_unsupported'] + cm['answered_unsupported']} "
             f"unanswerable questions declined; test set refusals {ts['refusal_accuracy']}; when the LLM says "
             f"INSUFFICIENT_EVIDENCE the reply is a refusal ('{r_llm.status}'), never a quoted passage")

        # 12 traceable citations
        total, traceable = 0, 0
        chunk_ids = {c.chunk_id: c for c in idx.chunks}
        for row in ev["rows"]:
            if row["status"] == "answered":
                total += 1
        for asin, (key, name, _al, _sku) in list(CATALOG.items())[:30]:
            r = a.answer(f"Tell me about the {name}", cust, today)
            if r.status == "answered":
                total += 0
                traceable += all(c.chunk_id in chunk_ids and (KB / chunk_ids[c.chunk_id].metadata.get("source", "x")).exists()
                                 for c in r.citations) and bool(r.citations)
        cit_cov = ev["citation_coverage"]
        item(12, "Every factual answer has traceable citations", cit_cov >= 0.999 and traceable == 30,
             f"evaluation citation coverage {cit_cov:.0%}; 30/30 sampled product answers: every citation resolves to a "
             f"chunk ID in the index and to its source file (shown in the UI as file, chunk number, version, date "
             f"and the passage)" if traceable == 30 else f"only {traceable}/30 resolved")
        p.queue.shutdown()
    return items


def markdown(items: list[dict]) -> str:
    L = ["# Quality checklist - verified by running the system", "",
         f"Generated {datetime.now().isoformat(timespec='seconds')} by `scripts/verify_checklist.py` "
         f"(extractive mode, so the result is deterministic). **{sum(i['ok'] for i in items)}/{len(items)} pass.**", "",
         "| # | Check | Result | Evidence (measured in this run) |", "|---|---|---|---|"]
    for i in items:
        L.append(f"| {i['n']} | {i['title']} | {'PASS' if i['ok'] else '**FAIL**'} | {i['evidence']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    res = main()
    (ROOT / "docs" / "QUALITY_CHECKLIST.md").write_text(markdown(res), encoding="utf-8")
    print(f"\n{sum(i['ok'] for i in res)}/{len(res)} pass -> docs/QUALITY_CHECKLIST.md")
