"""Weekly feedback review: every thumbs-down / "didn't fix it", with the question, what was retrieved and what was
answered, plus the questions the knowledge base could not answer - the list to patch the KB or the retrieval rules.

    python scripts/review_feedback.py [--days 7] [--data data]   -> docs/FEEDBACK_REVIEW.md
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "docs").mkdir(exist_ok=True)   # generated reports go here (re-created if the folder was removed)


def main(days: int, data: Path) -> None:
    db = sqlite3.connect(data / "support.db")
    db.row_factory = sqlite3.Row
    since = (datetime.now() - timedelta(days=days)).isoformat()
    fb = db.execute("SELECT * FROM feedback WHERE ts >= ? ORDER BY ts", (since,)).fetchall()
    bad = [f for f in fb if not f["solved"]]
    L = [f"# Feedback review - last {days} days", "", f"Generated {datetime.now():%Y-%m-%d %H:%M}.", "",
         f"Feedback received: {len(fb)} · solved {len(fb) - len(bad)} · **not solved {len(bad)}**", ""]
    L += ["## Not solved - check each answer against its retrieval", "",
          "| When | Flow / cause | Question | Cited | Logged answer | Retrieved (score) |", "|---|---|---|---|---|---|"]
    for f in bad:
        qa = db.execute("SELECT * FROM qa_log WHERE session_id=? AND ts <= ? ORDER BY ts DESC LIMIT 1",
                        (f["session_id"], f["ts"])).fetchone()
        hits = json.loads(qa["retrieved"]) if qa and qa["retrieved"] else []
        L.append(f"| {f['ts'][:16]} | {f['flow'] or '-'} / {f['cause'] or '-'} | {(qa['question'] if qa else f['question']) or '-'} | "
                 f"{(qa['cited'] if qa else f['sources']) or '-'} | {((qa['answer'] if qa else '') or '-')[:160]} | "
                 f"{', '.join(h['doc'] + ' (' + str(h['score']) + ')' for h in hits[:3]) or '-'} |")
    un = db.execute("SELECT question, status, top_score, COUNT(*) n FROM unanswered WHERE ts >= ? "
                    "GROUP BY question ORDER BY n DESC LIMIT 50", (since,)).fetchall()
    L += ["", "## Knowledge gaps - questions we declined", "", "| Asked | Status | Best score | Question |", "|---|---|---|---|"]
    L += [f"| {u['n']}x | {u['status']} | {u['top_score']} | {u['question']} |" for u in un]
    weak = db.execute("SELECT question, cited, top_score FROM qa_log WHERE ts >= ? AND evidence='limited' "
                      "ORDER BY top_score LIMIT 30", (since,)).fetchall()
    L += ["", "## Answered on limited evidence - review these sources", "", "| Score | Cited | Question |", "|---|---|---|"]
    L += [f"| {w['top_score']} | {w['cited']} | {w['question']} |" for w in weak]
    (ROOT / "docs" / "FEEDBACK_REVIEW.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{len(bad)} not solved, {len(un)} knowledge gaps -> docs/FEEDBACK_REVIEW.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--data", default=str(ROOT / "data"))
    a = ap.parse_args()
    main(a.days, Path(a.data))
