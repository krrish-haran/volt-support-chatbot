"""One source of truth for every number shown to faculty: reads the reports the scripts wrote and prints
docs/NUMBERS.md. README, PROJECT_REPORT, PRESENTATION_PLAN, VIVA_PREP and GUIDELINES_CHECKLIST point here.

    RUN_ALL_CHECKS.bat   (or the commands it lists) re-creates every report, then runs this script.
    python scripts/collect_numbers.py
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "docs").mkdir(exist_ok=True)   # generated reports go here (re-created if the folder was removed)
EV = ROOT / "tests" / "eval"


def load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def pct(x):
    return "-" if x is None else f"{x * 100:.1f} %"


def main() -> None:
    L = ["# Numbers - single source of truth", "",
         f"Collected {datetime.now():%Y-%m-%d %H:%M} by `python scripts/collect_numbers.py` from the reports below. "
         "Re-run `RUN_ALL_CHECKS.bat` to regenerate everything. Each line says which model produced it: "
         "**extractive** = no LLM key (quoted answers), otherwise the Groq model name.", ""]
    pyt = (EV / "pytest_summary.txt")
    if pyt.exists():
        m = re.search(r"(\d+) passed(?:, (\d+) failed)?", pyt.read_text(encoding="utf-8", errors="ignore"))
        L.append(f"- **Automated tests:** {m.group(1)} passed, {m.group(2) or 0} failed (`python -m pytest tests -q`, "
                 f"output in `tests/eval/pytest_summary.txt`)" if m else "- Automated tests: summary unreadable")
    ev = load(EV / "eval_report.json")
    if ev:
        L.append(f"- **Evaluation set** (90 questions written with the code - `docs/EVALUATION_REPORT.md`, model "
                 f"{ev.get('model', 'see report')}): decision accuracy {pct(ev['decision_accuracy'])}, retrieval hit "
                 f"{pct(ev['retrieval_hit_rate'])}, groundedness {pct(ev['mean_groundedness'])}")
    ts = load(EV / "test_set_report.json")
    if ts:
        s = ts.get("summary", ts)
        L.append(f"- **8-category test set** (`docs/TEST_SET_REPORT.md`): " +
                 ", ".join(f"{k} {v}" for k, v in s.items() if isinstance(v, (int, float, str)) and k != "generated")[:400])
    b = load(EV / "benchmark_report.json")
    if b:
        L.append(f"- **Benchmark** (112 questions written with the code, `docs/BENCHMARK_REPORT.md`, {b['generator']}): "
                 f"answer accuracy {pct(b['answer_accuracy'])}, refusal accuracy {pct(b['refusal_accuracy'])}, "
                 f"Precision@1 {pct(b['precision_at_1'])}, citation accuracy {pct(b['citation_accuracy'])}")
    for name in ("A", "B", "C"):
        for suffix in (name + "_extractive", name + "_llm_before_fix3", name + "_llm", name):
            h = load(EV / "heldout" / f"report_{suffix}.json")
            if h:
                L.append(f"- **Held-out set {name}** (written by an independent writer who never saw the code, "
                         f"`docs/HELDOUT_{suffix}.md`, {h['model']}{', prompt before Fix 3' if suffix.endswith('before_fix3') else ''}"
                         f"{', ' + str(round(h['mean_latency_ms'])) + ' ms/answer' if h.get('mean_latency_ms') else ''}): accuracy {pct(h['answer_accuracy'])}, answerable "
                         f"{pct(h['answerable_accuracy'])}, refusal {pct(h['refusal_accuracy'])}, false refusals "
                         f"{pct(h['false_refusal_rate'])}, citation relevance {pct(h['citation_relevance'])}, Hit@1 "
                         f"{pct(h['hit_at_1'])}, MRR {h['mrr']}, {h['n']} questions")
    # before/after table: set A is the tuning set, set C was written after all tuning (the final numbers)
    for name, title in (("A", "Held-out set A (tuning set)"), ("C", "Held-out set C (final, unseen)")):
        modes = [(f"{name}_extractive", "extractive (no LLM)"), (f"{name}_llm_before_fix3", "LLM, prompt before Fix 3"),
                 (f"{name}_llm", "LLM, final prompt")]
        got = [(lab, load(EV / "heldout" / f"report_{suf}.json")) for suf, lab in modes]
        got = [(lab, h) for lab, h in got if h]
        if got:
            L.append("")
            L.append(f"**{title}**")
            L.append("")
            L.append("| mode | accuracy | answerable | refusal | false refusals | citation relevance | Hit@1 | MRR | ms/answer |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for lab, h in got:
                L.append(f"| {lab} | {pct(h['answer_accuracy'])} | {pct(h['answerable_accuracy'])} | "
                         f"{pct(h['refusal_accuracy'])} | {pct(h['false_refusal_rate'])} | {pct(h['citation_relevance'])} | "
                         f"{pct(h['hit_at_1'])} | {h['mrr']} | {h.get('mean_latency_ms', 0):.0f} |")
            missing = [lab for suf, lab in modes if not load(EV / "heldout" / f"report_{suf}.json")]
            if missing:
                L.append(f"\n_Not run yet: {', '.join(missing)} (needs GROQ_API_KEY - RUN_ALL_CHECKS.bat runs them)._")
    L.append("")
    L.append("_Trade-off: with the LLM the bot refuses unanswerable questions much better than the extractive mode (it "
             "reads the passages and says when they do not answer the question), but before Fix 3 it also over-refused: "
             "the old rules forbade combining two sources and any calculation, so it answered INSUFFICIENT_EVIDENCE to "
             "comparisons ('which is cheaper?') and to questions resting on a wrong assumption instead of correcting "
             "them. Fix 3 allows comparisons (each figure with its own citation) and corrections. The price is latency: "
             "each LLM answer is a network call (and Groq's free tier rate-limits at ~8,000 tokens/min), against a few "
             "hundred ms for the extractive answer. Set B was used in both modes before Fix 3 and is reported as is; "
             "set C was written afterwards by a writer who never saw the code, and nothing was tuned on it._")
    se = ROOT / "docs" / "SENTIMENT_EVAL.md"
    if se.exists():
        rows = re.findall(r"\| (retrieval[^|]*|cue[^|]*) \| (\d+/\d+ = \d+%) \|", se.read_text(encoding="utf-8"))
        if rows:
            L.append("- **Sentiment on 40 held-out messages** (`docs/SENTIMENT_EVAL.md`): " +
                     "; ".join(f"{a.strip()} {b_}" for a, b_ in rows))
    pa = ROOT / "docs" / "PRODUCT_ACCURACY_REPORT.md"
    if pa.exists():
        m = re.search(r"(\d+)\s*/\s*(\d+) products pass", pa.read_text(encoding="utf-8"))
        if m:
            L.append(f"- **Product facts vs dataset** (`docs/PRODUCT_ACCURACY_REPORT.md`): {m.group(1)}/{m.group(2)} products pass")
    qc = ROOT / "docs" / "QUALITY_CHECKLIST.md"
    if qc.exists():
        n = len(re.findall(r"\| PASS \|", qc.read_text(encoding="utf-8")))
        L.append(f"- **12-point quality checklist** (`docs/QUALITY_CHECKLIST.md`): {n}/12 pass")
    L += ["", "Self-written sets (evaluation, benchmark) were used while fixing the code, so they overstate accuracy on "
          "new questions; the held-out sets are the honest measure (set B has been used in both modes and is reported as is; set C, written after all tuning, gives the final numbers)."]
    (ROOT / "docs" / "NUMBERS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
