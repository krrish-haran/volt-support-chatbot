"""LLM providers for answer generation.

* ``groq`` (default when GROQ_API_KEY is set): open-weight models served over Groq's OpenAI-compatible API -
  ``openai/gpt-oss-120b`` (Apache 2.0) by default. Free API key: https://console.groq.com/keys
* ``ollama``: any open model running locally in Ollama (http://localhost:11434), no key, fully offline.
* ``openai_compatible``: any other OpenAI-compatible endpoint (OpenRouter, Together, LM Studio, vLLM...).
* ``hf_local``: a small open model run in-process with Hugging Face transformers (slow on a laptop CPU).
* ``gemini``: Google Gemini over REST (GOOGLE_API_KEY).
* ``extractive``: no model at all - sentences copied from the cited source. Also the automatic fallback
  whenever a provider has no key, is unreachable, times out or returns nothing usable.

The prompt is in rag/prompts.py (with its earlier versions). Whatever the provider, the output goes through
grounding verification (rag/grounding.py) before it reaches the customer.
"""
from __future__ import annotations

import os
import re
import time

import requests

from ..security.injection import wrap_untrusted
from ..security.logging_setup import get_logger

log = get_logger("llm")

from .prompts import SYSTEM_PROMPT, build_messages  # noqa: E402


def _lang_name(code: str) -> str:
    from ..language.choice import NAMES
    return NAMES.get(code, code)


class LLMUnavailable(Exception):
    pass


class GeminiLLM:
    endpoint = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str, temperature: float = 0.1, timeout: float = 20, api_key: str | None = None):
        self.model, self.temperature, self.timeout = model, temperature, timeout
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise LLMUnavailable("GOOGLE_API_KEY not set")

    def chat(self, messages: list[dict]) -> str:
        system = " ".join(m["content"] for m in messages if m["role"] == "system")
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in messages if m["role"] != "system"]
        return self._post({"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                           "generationConfig": {"temperature": self.temperature}})

    def _post(self, body: dict) -> str:
        try:
            r = requests.post(self.endpoint.format(model=self.model), json=body, timeout=self.timeout,
                              headers={"x-goog-api-key": self.api_key})
            r.raise_for_status()
            return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
            log.warning("gemini call failed: %s", exc.__class__.__name__)
            raise LLMUnavailable(str(exc.__class__.__name__)) from exc

    def generate(self, question: str, sources: list[str], tone: str = "neutral", language: str = "en",
                 history: list[dict] | None = None) -> str:
        ctx = "\n\n".join(wrap_untrusted(f"SOURCE [{i}]", s) for i, s in enumerate(sources, 1))
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT.format(tone=tone, language=_lang_name(language))}]},
            "contents": [{"role": "user", "parts": [{"text": f"SOURCES:\n{ctx}\n\n{wrap_untrusted('CUSTOMER MESSAGE', question)}"}]}],
            "generationConfig": {"temperature": self.temperature},
        }
        try:
            r = requests.post(self.endpoint.format(model=self.model), json=body, timeout=self.timeout,
                              headers={"x-goog-api-key": self.api_key})
            r.raise_for_status()
            data = r.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
            log.warning("gemini call failed: %s", exc.__class__.__name__)
            raise LLMUnavailable(str(exc.__class__.__name__)) from exc


class OpenAICompatibleLLM:
    """Chat-completions client for any OpenAI-compatible server (Groq, Ollama, OpenRouter, Together, vLLM...)."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, temperature: float = 0.1,
                 timeout: float = 30, max_tokens: int = 1200, extra: dict | None = None, name: str = "openai_compatible",
                 fallback_models: list[str] | None = None):
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        # models to switch to when the gateway says the current one is gone or not allowed on this key (404/403)
        self.fallback_models = [m for m in (fallback_models or []) if m and m != model]
        self.temperature, self.timeout, self.max_tokens = temperature, timeout, max_tokens
        self.extra, self.name = dict(extra or {}), name

    def chat(self, messages: list[dict]) -> str:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens, **self.extra}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            r = requests.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
            while r.status_code in (403, 404) and self.fallback_models and \
                    re.search(r"model", str(getattr(r, "text", "")), re.I):
                # "google/gemini-2.5-flash is no longer available" / "not permitted to use model": next model, and
                # remember it so later calls go straight there
                log.warning("%s model %s unavailable (HTTP %s), switching to %s", self.name, self.model,
                            r.status_code, self.fallback_models[0])
                self.model = self.fallback_models.pop(0)
                self.extra = fast_extra(self.model) if self.name.startswith("aicredits") else self.extra
                body = {**{k: v for k, v in body.items() if k not in ("reasoning_effort",)}, "model": self.model,
                        **self.extra}
                r = requests.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
            if r.status_code == 400 and self.extra:
                # an optional parameter the model doesn't accept (e.g. reasoning_format): retry without extras
                body = {k: v for k, v in body.items() if k not in self.extra}
                r = requests.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
            retries = int(os.environ.get("LLM_MAX_RETRIES") or os.environ.get("LLM_RATE_LIMIT_RETRIES") or 6)
            for attempt in range(retries):
                if r.status_code != 429:
                    break
                # rate limit (Groq free tier: ~8,000 tokens per minute per model): wait as Groq says
                # (retry-after), else back off 1, 2, 4, 8... seconds, never more than 60; give up only after the retries
                try:
                    wait = float((getattr(r, "headers", None) or {}).get("retry-after") or 2 ** attempt)
                except ValueError:
                    wait = float(2 ** attempt)
                wait = min(max(wait, 0.0), float(os.environ.get("LLM_MAX_WAIT") or 60.0))
                log.warning("%s rate limited, retrying in %.0fs (attempt %d of %d)", self.name, wait, attempt + 1, retries)
                time.sleep(wait)
                r = requests.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
            if r.status_code >= 400:
                log.warning("%s HTTP %s: %s", self.name, r.status_code, str(getattr(r, "text", ""))[:200].replace("\n", " "))
            r.raise_for_status()
            text = (r.json()["choices"][0]["message"].get("content") or "").strip()
        except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
            log.warning("%s call failed: %s", self.name, exc.__class__.__name__)
            raise LLMUnavailable(exc.__class__.__name__) from exc
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()   # reasoning models (Qwen, DeepSeek)
        if not text:
            raise LLMUnavailable("empty response")
        return text

    def generate(self, question: str, sources: list[str], tone: str = "neutral", language: str = "en",
                 history: list[dict] | None = None, qtype: str | None = None) -> str:
        return self.chat(build_messages(question, sources, tone, _lang_name(language), history=history, qtype=qtype))


class HFLocalLLM:
    """A small open model run in-process with transformers (no server, no key). Slow on CPU; for offline demos."""
    _pipes: dict = {}

    def __init__(self, model: str = "Qwen/Qwen2.5-1.5B-Instruct", max_tokens: int = 350, temperature: float = 0.1):
        self.model, self.max_tokens, self.temperature, self.name = model, max_tokens, temperature, "hf_local"

    def chat(self, messages: list[dict]) -> str:
        try:
            if self.model not in self._pipes:
                from transformers import pipeline
                self._pipes[self.model] = pipeline("text-generation", model=self.model, device="cpu")
            out = self._pipes[self.model](messages, max_new_tokens=self.max_tokens, do_sample=False)
            text = out[0]["generated_text"][-1]["content"].strip()
        except Exception as exc:  # noqa: BLE001 - any failure means "fall back to extractive"
            log.warning("hf_local generation failed: %s", exc.__class__.__name__)
            raise LLMUnavailable(exc.__class__.__name__) from exc
        if not text:
            raise LLMUnavailable("empty response")
        return text

    def generate(self, question: str, sources: list[str], tone: str = "neutral", language: str = "en",
                 history: list[dict] | None = None, qtype: str | None = None) -> str:
        return self.chat(build_messages(question, sources, tone, _lang_name(language), history=history, qtype=qtype))


# models tried in order on the AICredits gateway (the first one that the key may use and that is still served)
AICREDITS_MODELS = ["anthropic/claude-haiku-4.5", "anthropic/claude-haiku-5.5", "google/gemini-2.5-flash",
                    "google/gemini-2.5-flash-lite"]


def fast_extra(model: str) -> dict:
    """Gemini 2.5 models think before answering by default; for a support reply that only rewrites retrieved
    passages, thinking is switched off (much lower latency). If a gateway rejects the field, the client retries
    without it (see chat())."""
    return {"reasoning_effort": "none"} if "gemini-2.5" in model else {}


def make_llm(cfg):
    """The configured generator, or None (= extractive answers). ``auto`` picks Groq when GROQ_API_KEY is set."""
    provider = str(cfg.get("llm.provider", "auto")).lower()
    temp = float(cfg.get("llm.temperature", 0.1))
    timeout = float(cfg.get("llm.timeout_seconds", 30))
    if provider == "auto":
        provider = "aicredits" if os.environ.get("AICREDITS_API_KEY") else \
            "groq" if os.environ.get("GROQ_API_KEY") else "extractive"
    try:
        if provider == "aicredits":
            # paid OpenAI-compatible gateway (aicredits.in): fast hosted models such as Gemini 2.5 Flash / Claude Haiku
            key = os.environ.get("AICREDITS_API_KEY")
            if not key:
                raise LLMUnavailable("AICREDITS_API_KEY not set")
            model = os.environ.get("AICREDITS_MODEL") or cfg.get("llm.aicredits_model", AICREDITS_MODELS[0])
            base = os.environ.get("AICREDITS_BASE_URL") or cfg.get("llm.aicredits_base_url", "https://api.aicredits.in/v1")
            return OpenAICompatibleLLM(base, model, key, temp, timeout, max_tokens=900,
                                       extra=fast_extra(model), name="aicredits", fallback_models=list(AICREDITS_MODELS))
        if provider == "groq":
            key = os.environ.get("GROQ_API_KEY")
            if not key:
                raise LLMUnavailable("GROQ_API_KEY not set")
            model = cfg.get("llm.groq_model", "openai/gpt-oss-120b")
            extra = {"reasoning_effort": "low", "reasoning_format": "hidden"} if "gpt-oss" in model else {}
            return OpenAICompatibleLLM("https://api.groq.com/openai/v1", model, key, temp, timeout, extra=extra, name="groq")
        if provider == "ollama":
            return OpenAICompatibleLLM(cfg.get("llm.ollama_url", "http://localhost:11434/v1"),
                                       cfg.get("llm.ollama_model", "llama3.2"), None, temp, timeout, name="ollama")
        if provider == "openai_compatible":
            return OpenAICompatibleLLM(cfg.get("llm.base_url"), cfg.get("llm.model"),
                                       os.environ.get("LLM_API_KEY"), temp, timeout)
        if provider == "hf_local":
            return HFLocalLLM(cfg.get("llm.hf_model", "Qwen/Qwen2.5-1.5B-Instruct"), temperature=temp)
        if provider == "gemini":
            return GeminiLLM(cfg.get("llm.gemini_model"), temp, timeout)
    except LLMUnavailable as exc:
        log.warning("LLM disabled, falling back to extractive answers: %s", exc)
    return None


TRANSLATION_PROMPT = (
    "You are a professional translator for a consumer-electronics support desk. Translate the user's text into "
    "{language}. Rules: (1) translate everything, write naturally the way a native speaker would; (2) do not add, "
    "remove, explain or answer anything - you only translate; (3) keep product names, brand names, model numbers, "
    "SKUs, order IDs, error codes, URLs and every citation marker like [1] exactly as written; (4) write all numbers "
    "with Western digits 0-9 exactly as in the source; (5) these exact strings must appear unchanged: {keep}; "
    "(6) output only the translation, no quotes, no notes.")


def translate_with_llm(llm, text: str, target_lang: str, protected: list[str]) -> str:
    """Translate an already-verified answer with a dedicated translation prompt (not the RAG answer prompt).
    Citations [n], protected spans and every number must survive unchanged, or the translation is rejected."""
    from ..language.choice import NAMES
    keep = ", ".join(protected) if protected else "none"
    name = NAMES.get(target_lang, target_lang)
    messages = [{"role": "system", "content": TRANSLATION_PROMPT.format(language=name, keep=keep)},
                {"role": "user", "content": text}]
    out = llm.chat(messages).strip().strip('"')
    numbers = re.findall(r"\d+(?:[.,]\d+)?", re.sub(r"\[\d+\]", "", text))
    missing = [p for p in protected if p not in out] + [m for m in re.findall(r"\[\d+\]", text) if m not in out] + \
        [n for n in numbers if n not in out]          # a translation may not change a figure
    if missing or "INSUFFICIENT_EVIDENCE" in out or not out:
        log.warning("translation rejected: missing %s", missing[:5])
        raise LLMUnavailable("translation dropped protected content")
    # the reply must really be in the customer's language (not English echoed back, not another language)
    from ..language.detect import detect_language
    plain = re.sub(r"\[\d+\]|\*\*|https?://\S+", " ", out)
    for p in protected:
        plain = plain.replace(p, " ")
    got = detect_language(plain, [target_lang, "en", "hi", "hi-Latn", "es", "fr"])
    if got.language != target_lang and got.confidence >= 0.5 and len(plain.split()) >= 6:
        log.warning("translation rejected: came back in %s, expected %s", got.language, target_lang)
        raise LLMUnavailable("translation is not in the requested language")
    return out
