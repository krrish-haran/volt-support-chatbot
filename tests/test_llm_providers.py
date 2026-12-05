"""Open-model answer generation: provider selection, the request sent to an OpenAI-compatible API (Groq,
Ollama), fallback to extractive answers, and the grounding check on generated text."""
from datetime import date

import pytest

from support_platform.config import Config
from support_platform.rag import llm as llm_mod
from support_platform.rag.assistant import KnowledgeAssistant
from support_platform.rag.llm import LLMUnavailable, OpenAICompatibleLLM, make_llm
from support_platform.rag.prompts import SYSTEM_PROMPT, build_messages
from support_platform.security.rbac import Principal


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return self._payload


def test_auto_provider_uses_groq_only_when_a_key_is_set(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert make_llm(Config(overrides={"llm": {"provider": "auto"}})) is None          # extractive
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    llm = make_llm(Config(overrides={"llm": {"provider": "auto"}}))
    assert llm.name == "groq" and llm.model == "openai/gpt-oss-120b" and "groq.com" in llm.base_url


def test_request_carries_the_grounded_prompt_and_the_sources(monkeypatch):
    sent = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.update(url=url, body=json, headers=headers)
        return FakeResponse(200, {"choices": [{"message": {"content": "Returns are accepted within 14 days. [1]"}}]})

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    llm = OpenAICompatibleLLM("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "gsk_test", name="groq")
    out = llm.generate("What is the return window?", ["Return window. Customers can return within 14 days."])
    assert out.endswith("[1]")
    assert sent["url"].endswith("/chat/completions") and sent["headers"]["Authorization"] == "Bearer gsk_test"
    msgs = sent["body"]["messages"]
    assert msgs[0]["role"] == "system" and "INSUFFICIENT_EVIDENCE" in msgs[0]["content"]
    assert "14 days" in msgs[-1]["content"] and sent["body"]["temperature"] == 0.1


def test_provider_errors_fall_back_to_extractive_answers(platform, monkeypatch):
    def broken(*a, **k):
        import requests
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(llm_mod.requests, "post", broken)
    llm = OpenAICompatibleLLM("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "gsk_test", name="groq")
    with pytest.raises(LLMUnavailable):
        llm.generate("q", ["s"])
    kb = KnowledgeAssistant(platform.store.load_index(1), platform.cfg, llm)
    r = kb.answer("What is the return window for a product?", Principal("u", "customer"), date(2026, 10, 29))
    assert r.status == "answered" and "14 days" in r.answer and r.generator.startswith("extractive")


def test_generated_answer_is_kept_only_where_grounded(platform, monkeypatch):
    def fake_post(url, json=None, headers=None, timeout=None):
        return FakeResponse(200, {"choices": [{"message": {"content":
            "Customers can return a product for a full refund within 14 days of delivery if it is unused. [1] "
            "Volt also gives every customer a free 3-year extended warranty. [1]"}}]})

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    llm = OpenAICompatibleLLM("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "gsk_test", name="groq")
    kb = KnowledgeAssistant(platform.store.load_index(1), platform.cfg, llm)
    r = kb.answer("What is the return window for a product?", Principal("u", "customer"), date(2026, 10, 29))
    assert "14 days" in r.answer and "extended warranty" not in r.answer       # the invented sentence is removed
    assert r.generator.startswith("openai/gpt-oss-120b") and r.citations


def test_final_prompt_versions_exist_and_differ():
    v1 = build_messages("q", ["s"], version="v1")
    final = build_messages("q", ["s"])
    assert len(v1) == 1 and "INSUFFICIENT_EVIDENCE" not in v1[0]["content"]
    assert final[0]["content"].startswith("You are Volt Assist") and len(final) == 4      # system + example + question
    assert "Copy numbers" in SYSTEM_PROMPT and "one buyer's opinion" in SYSTEM_PROMPT


def test_rate_limit_waits_and_retries_until_success(monkeypatch, caplog):
    """Two HTTP 429 answers, then 200: the client waits (retry-after, else 1 s, 2 s ...) and returns the answer."""
    import logging
    import requests
    from support_platform.rag import llm as llm_mod

    class Resp:
        def __init__(self, code, headers=None):
            self.status_code, self.headers, self.text = code, headers or {}, ""

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(str(self.status_code))

        def json(self):
            return {"choices": [{"message": {"content": "The return window is 14 days."}}]}

    replies = [Resp(429, {"retry-after": "3"}), Resp(429), Resp(200)]
    calls, waits = [], []
    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append(1) or replies[len(calls) - 1])
    monkeypatch.setattr(llm_mod.time, "sleep", waits.append)
    monkeypatch.setenv("LLM_MAX_RETRIES", "6")
    client = llm_mod.OpenAICompatibleLLM("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "k", name="groq")
    with caplog.at_level(logging.WARNING):
        assert client.chat([{"role": "user", "content": "hi"}]) == "The return window is 14 days."
    assert len(calls) == 3 and waits == [3.0, 2.0]
    assert "rate limited, retrying in 3s" in caplog.text


def test_rate_limit_gives_up_after_max_retries(monkeypatch):
    import pytest
    import requests
    from support_platform.rag import llm as llm_mod

    class Resp:
        status_code, headers, text = 429, {"retry-after": "120"}, ""

        def raise_for_status(self):
            raise requests.HTTPError("429")

    calls, waits = [], []
    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append(1) or Resp())
    monkeypatch.setattr(llm_mod.time, "sleep", waits.append)
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")
    client = llm_mod.OpenAICompatibleLLM("https://api.groq.com/openai/v1", "m", "k", name="groq")
    with pytest.raises(llm_mod.LLMUnavailable):
        client.chat([{"role": "user", "content": "hi"}])
    assert len(calls) == 3 and waits == [60.0, 60.0]          # retry-after capped at 60 s


def test_aicredits_key_is_preferred_and_uses_fast_models(monkeypatch, cfg):
    """A paid AICredits key wins over Groq: Gemini 2.5 Flash answers with thinking off, Flash Lite reads the mood."""
    from support_platform.rag.llm import make_llm
    monkeypatch.setenv("AICREDITS_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.delenv("AICREDITS_MODEL", raising=False)
    llm = make_llm(cfg)
    assert llm.name == "aicredits" and llm.base_url == "https://api.aicredits.in/v1"
    assert llm.model == "google/gemini-2.5-flash" and llm.extra == {"reasoning_effort": "none"}
    monkeypatch.setenv("AICREDITS_MODEL", "anthropic/claude-haiku-4.5")
    assert make_llm(cfg).model == "anthropic/claude-haiku-4.5" and make_llm(cfg).extra == {}
