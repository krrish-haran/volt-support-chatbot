"""RAG design experiments - chunking, Top-K and retrieval channel, measured on our own questions.

Nothing here is picked "because 500 characters is usual": every setting is compared on the evaluation questions in
tests/eval/eval_queries.json (answerable ones have the expected source document; unanswerable ones must be declined).

Retrieval metrics (per answerable question, document level, top K distinct documents):
  Hit@1        the expected document is ranked first
  Recall@K     an expected document is in the top K
  Precision@K  share of the top K documents that are expected documents
  MRR          1 / rank of the first expected document (0 if not in the top 10)
Answer-level metric (full pipeline, extractive so it is deterministic and free):
  decision acc answered when it should and declined when it should

Experiments:
  A. chunking: recursive character splitter (the usual baseline) vs our paragraph-aware word chunker, several sizes
  B. Top-K: 1, 3, 5, 8 on the chosen index
  C. retrieval channel: dense only (MiniLM + FAISS), sparse only (TF-IDF), hybrid at several weights

    python scripts/rag_experiments.py          # ~15-25 min on a laptop CPU the first time (new chunk sizes are embedded)
Writes docs/RAG_EXPERIMENTS.md and tests/eval/rag_experiments.json.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "docs").mkdir(exist_ok=True)   # generated reports go here (re-created if the folder was removed)
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SUPPORT_DEMO_PASSWORD", "Experiment-Only-Password-1")
os.environ["SUPPORT_DISABLE_SCHEDULER"] = "1"

from support_platform.clock import FakeClock  # noqa: E402
from support_platform.config import Config  # noqa: E402
from support_platform.kb import manager  # noqa: E402
from support_platform.platform import SupportPlatform  # noqa: E402
from support_platform.security.rbac import Principal  # noqa: E402

DECLINED = {"no_evidence", "not_in_catalog", "unknown_code", "refused_injection"}
CHUNKING = [
    ("recursive chars 500 / overlap 50", {"chunk_strategy": "recursive", "chunk_size_chars": 500, "chunk_overlap_chars": 50}),
    ("recursive chars 1000 / overlap 150", {"chunk_strategy": "recursive", "chunk_size_chars": 1000, "chunk_overlap_chars": 150}),
    ("paragraph words 120 / overlap 20", {"chunk_strategy": "paragraph", "chunk_size_words": 120, "chunk_overlap_words": 20}),
    ("paragraph words 180 / overlap 30 (current)", {"chunk_strategy": "paragraph", "chunk_size_words": 180, "chunk_overlap_words": 30}),
    ("paragraph words 300 / overlap 50", {"chunk_strategy": "paragraph", "chunk_size_words": 300, "chunk_overlap_words": 50}),
]
TOPK = [1, 3, 5, 8]
WEIGHTS = [("sparse only (TF-IDF)", 0.0), ("hybrid 0.35 dense", 0.35), ("hybrid 0.65 dense (current)", 0.65),
           ("dense only (MiniLM + FAISS)", 1.0)]


def build(tmp: Path, kb_over: dict) -> SupportPlatform:
    cfg = Config(overrides={"app": {"data_dir": str(tmp)}, "auth": {"scrypt_n": 4096}, "knowledge_base": kb_over})
    p = SupportPlatform(cfg, FakeClock(datetime(2026, 10, 29, 11, 0)), tmp, api_keys="x:customer:x",
                        jwt_secret="experiment-secret-0123456789abcdef0123")
    p.kb.bootstrap()
    return p


def ranked_docs(p: SupportPlatform, q: str, k: int = 10) -> list[str]:
    a = p.assistant()
    res = a.retriever.retrieve(q, Principal("x", "customer"), p.clock.now().date(), region="global",
                               k=30, opinion=None, mmr_lambda=1.0)
    out = []
    for h in res.hits:
        if h.chunk.doc_id not in out:
            out.append(h.chunk.doc_id)
        if len(out) >= k:
            break
    return out


def retrieval_metrics(p: SupportPlatform, cases: list[dict], ks=(1, 3, 5, 8)) -> dict:
    hit1, mrr, rec, prec = 0.0, 0.0, {k: 0.0 for k in ks}, {k: 0.0 for k in ks}
    for c in cases:
        exp = c["doc"] if isinstance(c["doc"], list) else [c["doc"]]
        docs = ranked_docs(p, c["q"])
        good = [any(d.startswith(e) for e in exp) for d in docs]
        hit1 += 1 if good[:1] == [True] else 0
        first = next((i for i, g in enumerate(good) if g), None)
        mrr += 1 / (first + 1) if first is not None else 0
        for k in ks:
            rec[k] += 1 if any(good[:k]) else 0
            prec[k] += sum(good[:k]) / k
    n = len(cases) or 1
    return {"hit@1": round(hit1 / n, 3), "mrr": round(mrr / n, 3),
            **{f"recall@{k}": round(rec[k] / n, 3) for k in ks}, **{f"precision@{k}": round(prec[k] / n, 3) for k in ks}}


def decision_accuracy(p: SupportPlatform, sup: list[dict], uns: list[dict]) -> float:
    a = p.assistant()
    ok = 0
    for c in sup:
        ok += a.answer(c["q"], Principal("x", "customer"), p.clock.now().date()).status == "answered"
    for c in uns:
        ok += a.answer(c["q"], Principal("x", "customer"), p.clock.now().date()).status in DECLINED
    return round(ok / (len(sup) + len(uns)), 3)


def main() -> dict:
    data = json.loads((ROOT / "tests" / "eval" / "eval_queries.json").read_text(encoding="utf-8"))
    sup = [c for c in data["supported"] if c.get("doc")]
    uns = data["unsupported"]
    manager.gate = lambda q, a, cfg: (True, "")       # experiments compare settings; the quality gate is not the point
    out = {"generated": datetime.now().isoformat(timespec="seconds"), "n_supported": len(sup), "n_unsupported": len(uns),
           "chunking": [], "topk": [], "channel": []}
    current = None
    for name, over in CHUNKING:
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.time()
            p = build(Path(tmp), over)
            build_s = time.time() - t0
            idx = p.assistant().index
            src = [c for c in idx.chunks if c.metadata.get("language", "en") == "en"]
            words = sorted(len(c.text.split()) for c in src)
            row = {"setting": name, "chunks": len(src), "median_words": words[len(words) // 2], "build_s": round(build_s, 1),
                   **retrieval_metrics(p, sup), "decision_acc": decision_accuracy(p, sup, uns)}
            print(row, flush=True)
            out["chunking"].append(row)
            if "(current)" in name:
                for k in TOPK:
                    m = retrieval_metrics(p, sup, ks=(k,))
                    out["topk"].append({"k": k, "recall": m[f"recall@{k}"], "precision": m[f"precision@{k}"]})
                emb = p.assistant().index.embedder
                for label, w in WEIGHTS:
                    emb.dense_weight = w
                    m = retrieval_metrics(p, sup, ks=(3,))
                    out["channel"].append({"channel": label, "hit@1": m["hit@1"], "mrr": m["mrr"],
                                           "recall@3": m["recall@3"], "decision_acc": decision_accuracy(p, sup, uns)})
                emb.dense_weight = 0.65
            p.queue.shutdown()
    return out


def markdown(r: dict) -> str:
    L = ["# RAG design experiments (measured, not assumed)", "",
         f"Generated {r['generated']} by `scripts/rag_experiments.py` on {r['n_supported']} answerable questions (with the "
         f"expected source document) and {r['n_unsupported']} questions that must be declined (`tests/eval/eval_queries.json`).",
         "Retrieval is scored at document level on the top K distinct documents. Decision accuracy runs the whole "
         "pipeline (threshold, catalogue gate, grounding check) in extractive mode.", "",
         "## A. Chunking strategy and size", "",
         "| Setting | Chunks | Median words/chunk | Hit@1 | MRR | Recall@3 | Precision@3 | Recall@5 | Decision acc. | Build s |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for x in r["chunking"]:
        L.append(f"| {x['setting']} | {x['chunks']} | {x['median_words']} | {x['hit@1']:.0%} | {x['mrr']:.3f} | "
                 f"{x['recall@3']:.0%} | {x['precision@3']:.0%} | {x['recall@5']:.0%} | {x['decision_acc']:.0%} | {x['build_s']} |")
    L += ["", "## B. Top-K (current chunking)", "", "| K | Recall@K | Precision@K |", "|---|---|---|"]
    for x in r["topk"]:
        L.append(f"| {x['k']} | {x['recall']:.0%} | {x['precision']:.0%} |")
    L += ["", "## C. Retrieval channel (current chunking)", "", "| Channel | Hit@1 | MRR | Recall@3 | Decision acc. |",
          "|---|---|---|---|---|"]
    for x in r["channel"]:
        L.append(f"| {x['channel']} | {x['hit@1']:.0%} | {x['mrr']:.3f} | {x['recall@3']:.0%} | {x['decision_acc']:.0%} |")
    L += ["", "## Reading the results", "", "(Interpretation and the decisions taken are written by hand under this table "
          "in docs/RAG_EXPERIMENTS.md after each run.)"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    res = main()
    (ROOT / "tests" / "eval" / "rag_experiments.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (ROOT / "docs" / "RAG_EXPERIMENTS.md").write_text(markdown(res), encoding="utf-8")
    print("-> docs/RAG_EXPERIMENTS.md")
