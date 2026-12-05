r"""Why do Groq calls fail? Calls each model the chatbot uses once and prints the HTTP status, Groq's error message
and the rate-limit headers. The key itself is never printed.

    .venv\Scripts\python.exe scripts\groq_check.py
"""
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:  # noqa: BLE001
    pass
sys.path.insert(0, str(ROOT / "src"))

key = os.environ.get("GROQ_API_KEY", "")
print("GROQ_API_KEY found:", bool(key), f"(length {len(key)}, starts with {key[:4]!r})" if key else "")
models = []
try:
    import yaml
    cfg = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))
    models.append(("answers", (cfg.get("llm") or {}).get("groq_model") or "openai/gpt-oss-120b"))
    models.append(("mood", (cfg.get("sentiment") or {}).get("llm_model") or "openai/gpt-oss-20b"))
except Exception:  # noqa: BLE001
    models = [("answers", "openai/gpt-oss-120b"), ("mood", "llama-3.1-8b-instant")]
for role, model in models:
    for max_tokens in (300,):
        try:
            r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                              headers={"Authorization": f"Bearer {key}"},
                              json={"model": model, "max_tokens": max_tokens, "temperature": 0,
                                    **({"reasoning_effort": "low"} if "gpt-oss" in model else {}),
                                    "messages": [{"role": "user", "content": "Reply with the word ok."}]},
                              timeout=30)
            h = r.headers
            print(f"\n[{role}] model={model} max_tokens={max_tokens} -> HTTP {r.status_code}")
            if r.status_code != 200:
                print("  Groq says:", r.text[:400])
            else:
                print("  reply:", (r.json()["choices"][0]["message"].get("content") or "")[:60])
            print("  limits: requests left/min", h.get("x-ratelimit-remaining-requests"), "| tokens left/min",
                  h.get("x-ratelimit-remaining-tokens"), "| retry-after", h.get("retry-after"))
        except Exception as exc:  # noqa: BLE001
            print(f"\n[{role}] model={model} -> {type(exc).__name__}: {exc}")
