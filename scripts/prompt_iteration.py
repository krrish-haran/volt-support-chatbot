"""Prompt iteration evidence: run prompt v1 -> v2 -> final on the same questions with an open-source model
and score each answer with the project's grounding verifier.

    python scripts/prompt_iteration.py                      # open model in-process (Qwen2.5-1.5B-Instruct, CPU)
    python scripts/prompt_iteration.py --provider groq      # gpt-oss-120b on Groq (needs GROQ_API_KEY)

Writes docs/PROMPT_ITERATION.md. For each answer it records: the raw model output, whether it cites its
sources, how many sentences the grounding verifier keeps / removes, whether every figure is copied from the
source, and whether the model declined when the sources didn't contain the answer.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
import time
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "docs").mkdir(exist_ok=True)   # generated reports go here (re-created if the folder was removed)
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SUPPORT_DEMO_PASSWORD", "Eval-Only-Password-1")

from support_platform.clock import FakeClock  # noqa: E402
from support_platform.config import Config  # noqa: E402
from support_platform.platform import SupportPlatform  # noqa: E402
from support_platform.rag.grounding import NUM, split_sentences, verify_answer  # noqa: E402
from support_platform.rag.llm import HFLocalLLM, LLMUnavailable, make_llm  # noqa: E402
from support_platform.rag.prompts import build_messages  # noqa: E402
from support_platform.security.rbac import Principal  # noqa: E402

CASES = [  # (question, should the model decline?)
    ("What is the return window for a product?", False),
    ("How much does Volt Care+ cost for the Samsung T7 Shield?", False),
    ("What do customers say about the comfort of the Koss UR20?", False),
    ("My earbuds keep disconnecting from my phone, what should I do?", False),
    ("How many years of warranty does the Galaxy Watch 3 come with?", True),   # the fact sheet doesn't say
]


def sources_for(platform, question: str) -> list[str]:
    a = platform.assistant()
    res = a.retriever.retrieve(question, Principal("eval", "customer"), date(2026, 10, 29), k=3,
                               product=(a.retriever.detect_products(question) or [None])[0])
    return [h.chunk.answer_text or h.chunk.text for h in res.hits[:2]]


def score(answer: str, sources: list[str], should_decline: bool) -> dict:
    declined = "INSUFFICIENT_EVIDENCE" in answer
    rep = verify_answer(answer, sources, 0.5)
    sents = split_sentences(answer)
    src_nums = {n.replace(",", "") for n in NUM.findall(" ".join(sources))}
    nums = [n.replace(",", "") for n in NUM.findall(re.sub(r"\[\d+\]", "", answer))]
    return {"declined": declined, "correct_decision": declined == should_decline,
            "sentences": len(sents), "kept": len([s for s in rep.supported if s not in rep.missing_citation]),
            "uncited": len(rep.missing_citation), "unsupported": len(rep.unsupported),
            "invented_figures": [n for n in nums if n not in src_nums]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="hf_local")
    ap.add_argument("--versions", default="v1,v2,final")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Config(overrides={"app": {"data_dir": tmp}, "auth": {"scrypt_n": 4096}, "llm": {"provider": "extractive"}})
        platform = SupportPlatform(cfg, FakeClock(datetime(2026, 10, 29, 11, 0)), Path(tmp), api_keys="e:customer:e",
                                   jwt_secret="eval-secret-0123456789abcdef0123456789")
        platform.kb.bootstrap()
        if args.provider == "hf_local":
            llm = HFLocalLLM()
        else:
            llm = make_llm(Config(overrides={"llm": {"provider": args.provider}}))
            if llm is None:
                print(f"provider {args.provider} unavailable (missing key?)")
                return 1
        rows = []
        for version in args.versions.split(","):
            for q, decline in CASES:
                src = sources_for(platform, q)
                t0 = time.time()
                try:
                    out = llm.chat(build_messages(q, src, version=version))
                except LLMUnavailable as exc:
                    out = f"(model error: {exc})"
                rows.append({"version": version, "q": q, "decline": decline, "out": out, "secs": time.time() - t0,
                             **score(out, src, decline)})
                print(version, f"{time.time() - t0:.0f}s", q[:50], "->", out[:90].replace("\n", " "))
        platform.queue.shutdown()
    model = getattr(llm, "model", args.provider)
    lines = ["# Prompt iteration: initial prompt -> refinement -> final prompt", "",
             f"Generated {datetime.now():%Y-%m-%d %H:%M} by `python scripts/prompt_iteration.py --provider {args.provider}` "
             f"with the open-source model **{model}**, temperature 0.1. Same five questions and the same retrieved "
             "sources for every version; the prompts are in `src/support_platform/rag/prompts.py`. Each answer is "
             "scored by the project's grounding verifier (a sentence is kept only if it cites a source that "
             "supports it, with every number copied from that source).", "",
             "| Version | Sentences kept by the verifier | Uncited sentences | Unsupported sentences | Invented figures | Correct answer/decline |",
             "|---|---|---|---|---|---|"]
    for v in args.versions.split(","):
        rs = [r for r in rows if r["version"] == v]
        lines.append(f"| {v} | {sum(r['kept'] for r in rs)}/{sum(r['sentences'] for r in rs)} | "
                     f"{sum(r['uncited'] for r in rs)} | {sum(r['unsupported'] for r in rs)} | "
                     f"{sum(len(r['invented_figures']) for r in rs)} | {sum(r['correct_decision'] for r in rs)}/{len(rs)} |")
    lines += ["", "## Raw outputs", ""]
    for r in rows:
        lines += [f"**{r['version']} - {r['q']}**" + (" *(sources don't contain the answer: should decline)*" if r["decline"] else ""),
                  "", "> " + r["out"].replace("\n", "\n> "), "",
                  f"kept {r['kept']}/{r['sentences']}, uncited {r['uncited']}, unsupported {r['unsupported']}, "
                  f"invented figures {r['invented_figures'] or 'none'}, declined: {r['declined']}", ""]
    out = ROOT / "docs" / "PROMPT_ITERATION_RUN.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
