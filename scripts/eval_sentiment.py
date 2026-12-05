"""Measure the mood classifier on messages it has never seen (tests/eval/sentiment_heldout.json).

Compares: retrieval vote only, cue features only, and the combination used by the chatbot.
    python scripts/eval_sentiment.py      # -> docs/SENTIMENT_EVAL.md
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "docs").mkdir(exist_ok=True)   # generated reports go here (re-created if the folder was removed)
sys.path.insert(0, str(ROOT / "src"))

from support_platform.sentiment.analyzer import LABELS, SentimentAnalyzer  # noqa: E402
from support_platform.sentiment.rag_classifier import shared  # noqa: E402


def main() -> None:
    items = json.loads((ROOT / "tests" / "eval" / "sentiment_heldout.json").read_text(encoding="utf-8"))["items"]
    rs = shared()
    full, cues = SentimentAnalyzer(), SentimentAnalyzer(retrieval=False)
    res = {"retrieval vote only": [], "cue features only": [], "retrieval + cues (used)": []}
    rows = []
    for text, gold in items:
        p, nb, _how = rs.classify(text)
        r_only = max(p, key=p.get)
        c_only = cues.analyze_message(text).label
        used = full.analyze_message(text)
        res["retrieval vote only"].append(r_only == gold)
        res["cue features only"].append(c_only == gold)
        res["retrieval + cues (used)"].append(used.label == gold)
        rows.append((text, gold, r_only, c_only, used.label, nb[0][2][:45], nb[0][1]))
    conf = Counter((g, u) for _t, g, _r, _c, u, _n, _l in rows)
    L = ["# Sentiment (mood) evaluation - held-out messages", "",
         f"{len(items)} messages that are not in the example bank, in English, Hindi/Hinglish, Spanish and French. "
         f"Example bank: {len(rs.bank)} labelled examples (team-labelled support messages + Amazon review titles "
         "labelled by star rating). Run `python scripts/eval_sentiment.py`.", "",
         "| Method | Accuracy |", "|---|---|"]
    for k, v in res.items():
        L.append(f"| {k} | {sum(v)}/{len(v)} = {sum(v) / len(v):.0%} |")
    L += ["", "With `GROQ_API_KEY` set, the LLM makes the final call from the retrieved examples (few-shot); this "
          "table measures the offline path.", "", "## Confusion (gold -> used)", "",
          "| gold \\ predicted | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    for g in LABELS:
        L.append(f"| {g} | " + " | ".join(str(conf.get((g, p), 0)) for p in LABELS) + " |")
    L += ["", "## Every message", "", "| Message | Gold | Retrieval | Cues | Used | Nearest example |", "|---|---|---|---|---|---|"]
    for t, g, r, c, u, n, nl in rows:
        L.append(f"| {t} | {g} | {r} | {c} | {'**' + u + '**' if u != g else u} | {n} ({nl}) |")
    (ROOT / "docs" / "SENTIMENT_EVAL.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print({k: f"{sum(v)}/{len(v)}" for k, v in res.items()})


if __name__ == "__main__":
    main()
