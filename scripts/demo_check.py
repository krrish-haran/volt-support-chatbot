"""Demo rehearsal - run on the presentation laptop WITH the Groq key in .env, the day before the viva.

1. The 6 planned demo conversations (docs/PRESENTATION_PLAN.md), 3 times each, timed per message.
2. 20 random questions from the sealed held-out set B, as if faculty typed them, timed.
3. Failure drills: Groq timing out, Groq rate-limiting (HTTP 429), no internet - the reply must still come,
   from the checked documents, with no error text.
Anything slower than 8 seconds is flagged. Same code path as the Streamlit chat (platform.chat).

    python scripts/demo_check.py            -> docs/DEMO_CHECK.md
"""
from __future__ import annotations

import json
import os
import random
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
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:  # noqa: BLE001
    pass
os.environ.setdefault("LLM_MAX_RETRIES", "6")
os.environ.setdefault("SUPPORT_DEMO_PASSWORD", "Demo-Check-Password-1")

from run_eval import build_platform  # noqa: E402
from support_platform.security.rbac import Principal  # noqa: E402

DEMO = [
    ["What is the return window?"],
    ["How much does Volt Care+ cost?", "both"],
    ["Tell me about the JBL Flip 4", "how much does it cost?", "and the Charge 3?"],
    ["मेरा रिफंड कब आएगा?"],
    ["Is the Galaxy Watch 5 waterproof?"],
    ["I was charged twice for order VLT-2026-10452"],
]
SLOW_MS = 8000


def short(t: str, n: int = 220) -> str:
    return re.sub(r"\s+", " ", t or "")[:n]


def main() -> None:
    L = [f"# Demo check - {datetime.now():%Y-%m-%d %H:%M}", ""]
    with tempfile.TemporaryDirectory() as tmp:
        p = build_platform(Path(tmp))
        model = getattr(p.llm, "model", None)
        L += [f"Answer model: **{model or 'NONE - extractive (GROQ_API_KEY not set?)'}**", ""]
        slow, n_msgs = [], 0
        L += ["## 1. The 6 demo conversations x 3", "", "| Run | Message | Status | ms | Reply |", "|---|---|---|---|---|"]
        for run in range(1, 4):
            for i, conv in enumerate(DEMO, 1):
                who = Principal(f"demo-{run}-{i}", "customer")
                for msg in conv:
                    t0 = time.perf_counter()
                    r = p.chat(who, msg)
                    ms = (time.perf_counter() - t0) * 1000
                    n_msgs += 1
                    st = ",".join(a["status"] for a in r.get("answers", [])) or "-"
                    if ms > SLOW_MS:
                        slow.append((msg, ms))
                    L.append(f"| {run} | {msg} | {st} | {ms:.0f}{' **SLOW**' if ms > SLOW_MS else ''} | {short(r['reply'])} |")
        sealed = json.loads((ROOT / "tests" / "eval" / "heldout" / "set_B.json").read_text(encoding="utf-8"))["questions"]
        pick = random.Random(int(time.time())).sample(sealed, min(20, len(sealed)))
        L += ["", "## 2. 20 random questions from sealed set B (as faculty would type them)", "",
              "| ID | Messages | Status | ms | Reply | Expected |", "|---|---|---|---|---|---|"]
        for it in pick:
            who = Principal(f"demo-b-{it['id']}", "customer")
            t0 = time.perf_counter()
            for msg in it["turns"]:
                r = p.chat(who, msg)
            ms = (time.perf_counter() - t0) * 1000
            if ms > SLOW_MS:
                slow.append((it["turns"][-1], ms))
            st = ",".join(a["status"] for a in r.get("answers", [])) or "-"
            exp = ", ".join(it.get("must_contain") or []) or ("refuse/clarify" if not it["answerable"] else "-")
            L.append(f"| {it['id']} | {' / '.join(it['turns'])} | {st} | {ms:.0f} | {short(r['reply'])} | {exp} |")
        # 3. failure drills
        import requests
        real_post = requests.post
        L += ["", "## 3. Failure drills", "", "| Drill | Status | Generator | ms | Reply |", "|---|---|---|---|---|"]

        class R429:
            status_code = 429

            def raise_for_status(self):
                raise requests.HTTPError("429 Too Many Requests")

        drills = {"Groq timeout": lambda *a, **k: (_ for _ in ()).throw(requests.Timeout("timed out")),
                  "Groq rate limit (429)": lambda *a, **k: R429(),
                  "no internet": lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("offline"))}
        for name, fake in drills.items():
            requests.post = fake
            try:
                t0 = time.perf_counter()
                r = p.chat(Principal(f"drill-{name}", "customer"), "How long does a refund take?")
                ms = (time.perf_counter() - t0) * 1000
                a = (r.get("answers") or [{}])[0]
                L.append(f"| {name} | {a.get('status')} | {a.get('generator')} | {ms:.0f} | {short(r['reply'], 160)} |")
            finally:
                requests.post = real_post
        p.queue.shutdown()
    L += ["", f"Messages timed: {n_msgs + 20}. Slower than 8 s: {len(slow)}"]
    L += [f"- {m} - {ms / 1000:.1f} s" for m, ms in slow]
    (ROOT / "docs" / "DEMO_CHECK.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"model {model}; slow (>8 s): {len(slow)} -> docs/DEMO_CHECK.md")


if __name__ == "__main__":
    main()
