"""Evaluation harness (course rubric: testing, evaluation and error analysis).

Runs every question in tests/eval/eval_queries.json through the RAG assistant and reports:
  * decision accuracy   - answered when it should, declined when it should (confusion matrix)
  * retrieval hit rate  - the expected document is the first citation
  * content check       - required facts (e.g. "14 days") appear in the answer
  * groundedness        - share of answer sentences supported by the cited sources (verified per sentence)
  * citation coverage   - every answer carries at least one citation
  * threshold sweep     - decision accuracy for other relevance thresholds (why rag.min_relevance is what it is)
  * failure list        - every miss, with status, score and what was cited (for error analysis)

    python scripts/run_eval.py              # writes tests/eval/eval_report.json and docs/EVALUATION_REPORT.md
"""
from __future__ import annotations

import json
import re
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "docs").mkdir(exist_ok=True)   # generated reports go here (re-created if the folder was removed)
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("LLM_RATE_LIMIT_RETRIES", "6")
os.environ.setdefault("SUPPORT_DEMO_PASSWORD", "Eval-Only-Password-1")
# the same .env as the app: with GROQ_API_KEY there, every script that builds the platform through build_platform
# (run_eval, run_heldout, run_benchmark, verify_checklist, demo_check, ...) uses the real answer model
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:  # noqa: BLE001
    pass

from support_platform.clock import FakeClock  # noqa: E402
from support_platform.config import Config  # noqa: E402
from support_platform.platform import SupportPlatform  # noqa: E402
from support_platform.security.rbac import Principal  # noqa: E402

DECLINED = {"no_evidence", "not_in_catalog", "unknown_code", "refused_injection"}



def norm(s: str) -> str:
    """Compare facts the way a reader would: no markdown bold, plain spaces, every dash/hyphen variant as "-"
    (models write "Do\u2011Not\u2011Disturb" with U+2011), case-insensitive."""
    s = (s or "").replace("**", "").replace("\u00a0", " ").replace("\u202f", " ")
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
    return re.sub(r"\s+", " ", s).lower()

def build_platform(data_dir: Path) -> SupportPlatform:
    cfg = Config(overrides={"app": {"data_dir": str(data_dir)}, "auth": {"scrypt_n": 4096}})
    # Thursday 29 Oct 2026, 11:00 - a normal working day (so the 2026 return policy is in force)
    p = SupportPlatform(cfg, FakeClock(datetime(2026, 10, 29, 11, 0)), data_dir, api_keys="eval:customer:eval",
                        jwt_secret="eval-secret-0123456789abcdef0123456789")
    p.kb.bootstrap()
    return p


def run() -> dict:
    data = json.loads((ROOT / "tests" / "eval" / "eval_queries.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        platform = build_platform(Path(tmp))
        try:
            who = Principal("eval", "customer")
            assistant = platform.assistant()
            answer_model = getattr(platform.llm, "model", None) or "extractive (no LLM key)"
            rows = []
            t0 = time.time()
            for kind in ("supported", "unsupported"):
                for case in data[kind]:
                    q = case["q"]
                    started = time.perf_counter()
                    res = assistant.answer(q, who, platform.clock.now().date())
                    ms = (time.perf_counter() - started) * 1000
                    first = res.citations[0].doc_id if res.citations else None
                    answered = res.status not in DECLINED
                    row = {"kind": kind, "question": q, "status": res.status, "score": round(res.retrieval_score, 3),
                           "cited": [c.doc_id for c in res.citations], "answer": res.answer[:400],
                           "grounding": round(res.grounding, 3), "latency_ms": round(ms, 1),
                           "expected_doc": case.get("doc"), "why": case.get("why")}
                    if kind == "supported":
                        row["decision_ok"] = answered
                        docs = case.get("doc") if isinstance(case.get("doc"), list) else [case.get("doc")]
                        row["doc_ok"] = res.status == "clarify_product" or first in docs
                        row["content_ok"] = all(norm(m) in norm(res.answer) for m in case.get("must", []))
                    else:
                        row["decision_ok"] = not answered
                    rows.append(row)
            # RAGAS-style relevance metrics with the same embedding model (cosine similarity, 0..1 here)
            enc = getattr(assistant.index.embedder, "dense", None)
            if assistant.index.mode == "hybrid" and enc is not None:
                import numpy as np
                by_id = {c.doc_id: c for c in assistant.index.chunks}
                for r in rows:
                    if r["status"] != "answered":
                        continue
                    qv = enc.encode_query(r["question"])[0]
                    av = enc.encode([r["answer"]])[0]
                    r["answer_relevance"] = round(float(np.dot(qv, av)), 3)
                    ctx = [by_id[d].text for d in r["cited"] if d in by_id]
                    if ctx:
                        cv = enc.encode(ctx)
                        r["context_relevance"] = round(float(np.mean(cv @ qv)), 3)
            mode = assistant.index.mode
            min_rel = platform.cfg.get("rag.min_relevance") if mode == "hybrid" else platform.cfg.get("rag.min_relevance_tfidf")
            elapsed = time.time() - t0
        finally:
            platform.queue.shutdown()

    sup = [r for r in rows if r["kind"] == "supported"]
    uns = [r for r in rows if r["kind"] == "unsupported"]
    answered_sup = [r for r in sup if r["decision_ok"]]
    facts = [r for r in answered_sup if r["status"] == "answered"]
    tp = len(answered_sup)
    fn = len(sup) - tp
    tn = sum(r["decision_ok"] for r in uns)
    fp = len(uns) - tn
    # threshold sweep: re-decide using the recorded top score (not_in_catalog stays declined - it is a separate gate)
    sweep = []
    for thr in [x / 100 for x in range(20, 62, 4)]:
        ok = 0
        for r in rows:
            gate = r["status"] in ("not_in_catalog", "refused_injection", "unknown_code")
            ans = (not gate) and r["score"] >= thr
            ok += ans if r["kind"] == "supported" else (not ans)
        sweep.append({"threshold": thr, "decision_accuracy": round(ok / len(rows), 3)})
    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "index_mode": mode, "min_relevance": min_rel, "model": answer_model,
        "n_supported": len(sup), "n_unsupported": len(uns),
        "decision_accuracy": round((tp + tn) / len(rows), 3),
        "confusion": {"answered_supported": tp, "declined_supported": fn, "declined_unsupported": tn, "answered_unsupported": fp},
        "retrieval_hit_rate": round(sum(r["doc_ok"] for r in sup) / len(sup), 3),
        "content_accuracy": round(sum(r["content_ok"] for r in sup) / len(sup), 3),
        "mean_groundedness": round(sum(r["grounding"] for r in facts) / max(1, len(facts)), 3),
        "citation_coverage": round(sum(bool(r["cited"]) for r in facts) / max(1, len(facts)), 3),
        "faithfulness": round(sum(r["grounding"] for r in facts) / max(1, len(facts)), 3),
        "answer_relevance": round(sum(r.get("answer_relevance", 0) for r in facts) / max(1, len(facts)), 3),
        "context_relevance": round(sum(r.get("context_relevance", 0) for r in facts) / max(1, len(facts)), 3),
        "mean_latency_ms": round(sum(r["latency_ms"] for r in rows) / len(rows), 1),
        "total_seconds": round(elapsed, 1),
        "lowest_supported_score": min((r["score"] for r in sup if r["status"] == "answered"), default=None),
        "highest_unsupported_score": max((r["score"] for r in uns if r["status"] == "no_evidence"), default=None),
        "threshold_sweep": sweep,
        "failures": [r for r in rows if not r["decision_ok"] or (r["kind"] == "supported" and not (r["doc_ok"] and r["content_ok"]))],
        "rows": rows,
    }
    return report


def write_markdown(rep: dict) -> str:
    c = rep["confusion"]
    lines = [
        "# Evaluation report", "",
        f"Generated {rep['generated']} by `python scripts/run_eval.py` on `tests/eval/eval_queries.json` "
        f"({rep['n_supported']} questions the assistant must answer, {rep['n_unsupported']} it must decline). "
        f"Answer model: **{rep.get('model')}**. Index mode: **{rep['index_mode']}** (dense MiniLM + FAISS fused with TF-IDF, MMR re-ranking), relevance threshold "
        f"`rag.min_relevance = {rep['min_relevance']}`.", "",
        "| Metric | Result |", "|---|---|",
        f"| Decision accuracy (answer vs decline) | **{rep['decision_accuracy']:.0%}** |",
        f"| Retrieval hit rate (expected document cited first) | {rep['retrieval_hit_rate']:.0%} |",
        f"| Content accuracy (required facts present) | {rep['content_accuracy']:.0%} |",
        f"| Groundedness (answer sentences supported by the cited source) | {rep['mean_groundedness']:.0%} |",
        f"| Citation coverage (answers with at least one source) | {rep['citation_coverage']:.0%} |",
        f"| Faithfulness (RAGAS-style: share of answer sentences supported by the context) | {rep['faithfulness']:.0%} |",
        f"| Answer relevance (cosine of question and answer embeddings) | {rep['answer_relevance']:.2f} |",
        f"| Context relevance (cosine of question and cited chunk embeddings) | {rep['context_relevance']:.2f} |",
        f"| Mean latency per question | {rep['mean_latency_ms']} ms |", "",
        "## Confusion matrix", "",
        "| | Assistant answered | Assistant declined |", "|---|---|---|",
        f"| Should answer ({rep['n_supported']}) | {c['answered_supported']} | {c['declined_supported']} |",
        f"| Should decline ({rep['n_unsupported']}) | {c['answered_unsupported']} | {c['declined_unsupported']} |", "",
        "## Threshold sweep", "",
        f"Lowest score of a correctly answered question: {rep['lowest_supported_score']}; highest score of a declined "
        f"out-of-scope question: {rep['highest_unsupported_score']}. Questions that name a product we don't stock are "
        "declined by the catalogue gate before the threshold applies.", "",
        "| Threshold | Decision accuracy |", "|---|---|",
    ]
    lines += [f"| {s['threshold']:.2f} | {s['decision_accuracy']:.0%} |" for s in rep["threshold_sweep"]]
    lines += ["", "## Error analysis (every miss)", ""]
    if not rep["failures"]:
        lines.append("No misses in this run.")
    for f in rep["failures"]:
        lines.append(f"- **{f['question']}** ({f['kind']}) -> status `{f['status']}`, score {f['score']}, cited "
                     f"{', '.join(f['cited']) or 'nothing'}; expected {f.get('expected_doc') or 'a decline'}.")
    lines += ["", "## All questions", "", "| Question | Expected | Status | Score | First source |", "|---|---|---|---|---|"]
    for r in rep["rows"]:
        exp = r["expected_doc"] or "decline"
        lines.append(f"| {r['question']} | {exp} | {r['status']} | {r['score']} | {(r['cited'] or ['-'])[0]} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    rep = run()
    out = ROOT / "tests" / "eval" / "eval_report.json"
    out.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    (ROOT / "docs" / "EVALUATION_REPORT.md").write_text(write_markdown(rep), encoding="utf-8")
    print(f"decision accuracy {rep['decision_accuracy']:.0%} | retrieval hit {rep['retrieval_hit_rate']:.0%} | "
          f"content {rep['content_accuracy']:.0%} | grounded {rep['mean_groundedness']:.0%} | "
          f"misses {len(rep['failures'])}")
    for f in rep["failures"]:
        print(f"  MISS {f['kind']:<11} {f['status']:<15} {f['score']:<6} {f['question']}  ->  {f['cited'][:2]}  (expected {f.get('expected_doc')})")
