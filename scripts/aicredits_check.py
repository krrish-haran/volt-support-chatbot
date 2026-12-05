r"""Check the AICredits key and pick the fastest model for the chatbot.

    cd C:\Users\haran\Downloads\consumer-electronics-support-chatbot
    python scripts\aicredits_check.py

Reads AICREDITS_API_KEY from .env (never prints it), lists the model IDs the key may use, then times one short
support answer with each candidate model.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

KEY = os.environ.get("AICREDITS_API_KEY")
BASE = os.environ.get("AICREDITS_BASE_URL", "https://api.aicredits.in/v1")
CANDIDATES = ["google/gemini-2.5-flash", "google/gemini-2.5-flash-lite", "anthropic/claude-haiku-4.5",
              "anthropic/claude-haiku-5.5"]
if not KEY:
    sys.exit("AICREDITS_API_KEY is not set - add a line AICREDITS_API_KEY=... to .env")
H = {"Authorization": f"Bearer {KEY}"}

try:
    r = requests.get(f"{BASE}/models", headers=H, timeout=20)
    ids = [m.get("id") for m in r.json().get("data", [])] if r.ok else []
    print(f"/models: HTTP {r.status_code}, {len(ids)} models")
    for c in CANDIDATES:
        near = [i for i in ids if c.split("/")[1].replace(".", "")[:12] in i.replace(".", "")]
        print(f"  {c:32s} {'listed' if c in ids else 'not listed as-is; similar: ' + ', '.join(near[:3])}")
except Exception as exc:  # noqa: BLE001
    print("could not list models:", type(exc).__name__)

msg = [{"role": "system", "content": "Answer in one sentence and end it with [1]."},
       {"role": "user", "content": "SOURCES:\n[1] Customers can return a product within 14 days of delivery.\n\n"
                                   "QUESTION: What is the return window?"}]
for model in CANDIDATES:
    body = {"model": model, "messages": msg, "temperature": 0.1, "max_tokens": 200}
    if "gemini-2.5" in model:
        body["reasoning_effort"] = "none"
    t0 = time.time()
    try:
        r = requests.post(f"{BASE}/chat/completions", json=body, headers=H, timeout=60)
        if r.status_code == 400 and "reasoning_effort" in body:
            body.pop("reasoning_effort")
            r = requests.post(f"{BASE}/chat/completions", json=body, headers=H, timeout=60)
        dt = time.time() - t0
        if r.ok:
            text = (r.json()["choices"][0]["message"].get("content") or "").strip().replace("\n", " ")
            print(f"{model:32s} {dt:5.2f}s  OK  {text[:80]}")
        else:
            print(f"{model:32s} {dt:5.2f}s  HTTP {r.status_code}: {r.text[:120]}")
    except Exception as exc:  # noqa: BLE001
        print(f"{model:32s} failed: {type(exc).__name__}")
print("\nUse the fastest OK model: put AICREDITS_MODEL=<id> in .env (and in the Streamlit secrets online).")
