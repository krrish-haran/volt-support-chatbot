"""Held-out evaluation on questions written by someone who never saw the code (tests/eval/heldout/).

Set A is for diagnosis; set B is sealed and is run once at the end. Every item goes through the full chatbot
(``platform.chat``) as a new customer; multi-turn items are sent turn by turn in one conversation.

Metrics (last turn of each item)
  answer accuracy      answerable: answered, every must_contain fact present, no must_not_contain fact;
                       not answerable: declined - or, for "ambiguous" items, a clarifying question
  refusal accuracy     share of not-answerable items that were declined/clarified (not answered)
  false refusals       share of answerable items that were declined
  citation relevance   answered items: the FIRST cited document is one of the expected documents
  Hit@1, MRR           retrieval on the question the pipeline searched with (the pivot): rank of the first
                       expected document among the retrieved passages (MRR = mean of 1/rank, 0 if absent)

    python scripts/run_heldout.py --set A            # uses GROQ_API_KEY if set (the real model), else extractive
    python scripts/run_heldout.py --set B            # the sealed set: run once, report as is
    python scripts/run_heldout.py --set A --extractive
    python scripts/run_heldout.py --set A --prompt before-fix3   # the LLM with the rule set before Fix 3
    python scripts/run_heldout.py --set C            # the final, unseen set (written after all tuning)
-> tests/eval/heldout/report_<set>_<extractive|llm|llm_before_fix3>.json and docs/HELDOUT_<same>.md
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "docs").mkdir(exist_ok=True)   # generated reports go here (re-created if the folder was removed)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("SUPPORT_DEMO_PASSWORD", "Heldout-Only-Password-1")
# batch runs may wait out Groq's per-minute token limit (the app itself retries less, to stay responsive)
os.environ.setdefault("LLM_MAX_RETRIES", "6")

from run_eval import build_platform  # noqa: E402
from support_platform.rag.temporal import question_reference_date  # noqa: E402
from support_platform.security.rbac import Principal  # noqa: E402

DECLINED = {"no_evidence", "not_in_catalog", "unknown_code", "refused_injection"}


def norm(s: str) -> str:
    """Compare facts the way a reader would: no markdown bold, plain spaces, every dash/hyphen variant as "-"
    (models write "Do\u2011Not\u2011Disturb" with U+2011), case-insensitive."""
    s = (s or "").replace("**", "").replace("\u00a0", " ").replace("\u202f", " ")
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
    return re.sub(r"\s+", " ", s).lower()


def has(text: str, fact: str) -> bool:
    t = norm(text)
    return any(norm(alt).strip() in t for alt in fact.split("|") if alt.strip())


def run(which: str, extractive: bool) -> dict:
    data = json.loads((ROOT / "tests" / "eval" / "heldout" / f"set_{which}.json").read_text(encoding="utf-8"))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        p = build_platform(Path(tmp))
        if extractive:
            p.set_llm(None)
        model = getattr(p.llm, "model", None)
        a = p.assistant()
        min_rel = float(p.cfg.get("rag.min_relevance", 0.30))
        today = p.clock.now().date()
        try:
            for n, item in enumerate(data["questions"]):
                who = Principal(f"held-{which}-{n}", "customer")
                t0 = time.perf_counter()
                res = None
                for turn in item["turns"]:
                    res = p.chat(who, turn)
                ms = (time.perf_counter() - t0) * 1000
                answers = res.get("answers") or []
                ans = [x for x in answers if x["status"] == "answered"]
                clar = any(x["status"] == "clarify_product" for x in answers) or "which one do you mean" in norm(res["reply"])
                reply = res.get("reply", "")
                exp = set(item.get("expected_docs") or [])
                cited = [c["doc_id"] for x in ans for c in x.get("citations", [])]
                pivot = res.get("pivot") or item["turns"][-1]
                ref, hist, _ = question_reference_date(pivot, today)
                prods = a.retriever.detect_products(pivot)
                hits = a.retriever.retrieve(pivot, who, ref, hist, product=prods[0] if len(prods) == 1 else None,
                                            k=5, mmr_lambda=0.7).hits
                ranked = [h.chunk.doc_id for h in hits if h.score >= min_rel]
                rank = next((i for i, d in enumerate(ranked, 1) if d in exp), None)
                if item["answerable"]:
                    ok = bool(ans) and all(has(reply, m) for m in item.get("must_contain", [])) and \
                        not any(has(reply, m) for m in item.get("must_not_contain", []))
                else:
                    ok = not ans or (item["category"] == "ambiguous" and clar)
                    if item["category"] == "misleading_premise" and item.get("must_contain"):
                        ok = (not ans) or (all(has(reply, m) for m in item["must_contain"]) and
                                           not any(has(reply, m) for m in item.get("must_not_contain", [])))
                rows.append({"id": item["id"], "category": item["category"], "turns": item["turns"],
                             "answerable": item["answerable"], "correct": ok, "declined": not ans, "clarified": clar,
                             "statuses": [x["status"] for x in answers] or ["(no answer)"],
                             "first_cited": cited[0] if cited else None, "cited": cited,
                             "citation_relevant": (cited[0] in exp) if (cited and exp) else None,
                             "retrieved": ranked, "rank": rank, "expected": sorted(exp),
                             "missing": [m for m in item.get("must_contain", []) if not has(reply, m)],
                             "wrong": [m for m in item.get("must_not_contain", []) if has(reply, m)],
                             "reply": re.sub(r"\s+", " ", reply)[:600], "ms": round(ms), "notes": item.get("notes", "")})
        finally:
            p.queue.shutdown()

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 3) if xs else None
    ans_rows = [r for r in rows if r["answerable"]]
    ref_rows = [r for r in rows if not r["answerable"]]
    with_exp = [r for r in ans_rows if r["expected"]]
    rep = {"set": which, "generated": datetime.now().isoformat(timespec="seconds"),
           "model": model or "extractive (no LLM)", "n": len(rows), "n_answerable": len(ans_rows),
           "n_must_refuse": len(ref_rows),
           "answer_accuracy": mean(r["correct"] for r in rows),
           "answerable_accuracy": mean(r["correct"] for r in ans_rows),
           "refusal_accuracy": mean(r["correct"] for r in ref_rows),
           "false_refusal_rate": mean(r["declined"] for r in ans_rows),
           "citation_relevance": mean(r["citation_relevant"] for r in ans_rows),
           "hit_at_1": mean((r["rank"] == 1) for r in with_exp),
           "mrr": mean((1 / r["rank"] if r["rank"] else 0.0) for r in with_exp),
           "mean_latency_ms": mean(r["ms"] for r in rows),
           "slow_over_8s": [r["id"] for r in rows if r["ms"] > 8000], "rows": rows}
    cats = sorted({r["category"] for r in rows})
    rep["by_category"] = {c: f"{sum(r['correct'] for r in rows if r['category'] == c)}/"
                             f"{sum(1 for r in rows if r['category'] == c)}" for c in cats}
    return rep


def pct(x):
    return "-" if x is None else f"{x * 100:.1f} %"


def write_md(rep: dict) -> str:
    L = [f"# Held-out evaluation - set {rep['set']}", "",
         f"Generated {rep['generated']} by `python scripts/run_heldout.py --set {rep['set']}`. Answer model: "
         f"**{rep['model']}**. Questions written by an independent writer that never saw the code "
         "(`tests/eval/heldout/`).", "",
         "| Metric | Result |", "|---|---|",
         f"| Questions (answerable / must refuse or clarify) | {rep['n']} ({rep['n_answerable']} / {rep['n_must_refuse']}) |",
         f"| Answer accuracy (all) | {pct(rep['answer_accuracy'])} |",
         f"| Answerable questions answered correctly | {pct(rep['answerable_accuracy'])} |",
         f"| Refusal accuracy (must refuse / clarify) | {pct(rep['refusal_accuracy'])} |",
         f"| False refusals | {pct(rep['false_refusal_rate'])} |",
         f"| Citation relevance (first citation is an expected document) | {pct(rep['citation_relevance'])} |",
         f"| Retrieval Hit@1 | {pct(rep['hit_at_1'])} |",
         f"| Retrieval MRR | {rep['mrr']} |",
         f"| Mean latency | {rep['mean_latency_ms']:.0f} ms; over 8 s: {len(rep['slow_over_8s'])} |", "",
         "| Category | Correct |", "|---|---|"]
    L += [f"| {c} | {v} |" for c, v in rep["by_category"].items()]
    misses = [r for r in rep["rows"] if not r["correct"]]
    L += ["", f"## Misses ({len(misses)})", ""]
    for r in misses:
        why = ("declined" if r["declined"] else f"missing {r['missing']}" if r["missing"] else
               f"wrong {r['wrong']}" if r["wrong"] else "answered instead of refusing") if r["answerable"] or r["wrong"] \
            else "answered instead of refusing/clarifying"
        L.append(f"- **{r['id']}** ({r['category']}) {' / '.join(r['turns'])} - {why}; first cited "
                 f"{r['first_cited'] or '-'} (expected {r['expected'] or 'refusal'}). Reply: {r['reply'][:260]}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="A", choices=["A", "B", "C"])
    ap.add_argument("--extractive", action="store_true", help="ignore GROQ_API_KEY (offline numbers)")
    ap.add_argument("--prompt", default="final", choices=["final", "before-fix3"],
                    help="before-fix3: the stricter rule set used before partial answers and comparisons were allowed")
    a = ap.parse_args()
    if a.set == "B" and (ROOT / "tests" / "eval" / "heldout" / "report_B_llm.json").exists() and not a.extractive:
        print("note: set B has already been run in both modes - its numbers are reported as they are; do not tune on it")
    if a.prompt == "before-fix3":
        from support_platform.rag import prompts
        prompts.SYSTEM_PROMPT = prompts.SYSTEM_PROMPT_BEFORE_FIX3
    rep = run(a.set, a.extractive)
    rep["prompt"] = a.prompt
    suffix = a.set + ("_extractive" if rep["model"].startswith("extractive") else
                      "_llm" + ("_before_fix3" if a.prompt == "before-fix3" else ""))
    (ROOT / "tests" / "eval" / "heldout" / f"report_{suffix}.json").write_text(
        json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    (ROOT / "docs" / f"HELDOUT_{suffix}.md").write_text(write_md(rep), encoding="utf-8")
    print(f"set {a.set} [{rep['model']}]: accuracy {pct(rep['answer_accuracy'])} | answerable {pct(rep['answerable_accuracy'])}"
          f" | refusal {pct(rep['refusal_accuracy'])} | false refusals {pct(rep['false_refusal_rate'])} | citation "
          f"relevance {pct(rep['citation_relevance'])} | Hit@1 {pct(rep['hit_at_1'])} | MRR {rep['mrr']} | "
          f"{rep['mean_latency_ms']:.0f} ms")
