"""Voice support: a spoken question becomes text, then goes through the normal chat pipeline (language detection,
retrieval, grounding, diagnosis), so a spoken troubleshooting query gets exactly the same checked answer as a typed one.

Speech-to-text engines, in order:
  * Groq Whisper (``whisper-large-v3-turbo``) when ``GROQ_API_KEY`` is set - the same key as the answer model;
    multilingual (English, Hindi, Spanish, French, ...).
  * faster-whisper on this computer, if installed (``pip install faster-whisper``) - offline.
If neither is available the app says so and the customer types instead; nothing is guessed.
The audio is sent for transcription only and is not stored.
"""
from __future__ import annotations

import io
import os

import requests

from .security.logging_setup import get_logger

log = get_logger("support.voice")
MAX_BYTES = 20 * 1024 * 1024


class VoiceUnavailable(RuntimeError):
    pass


def available() -> str | None:
    """Name of the speech-to-text engine that would be used, or None."""
    if os.environ.get("GROQ_API_KEY"):
        return "groq whisper-large-v3-turbo"
    try:
        import faster_whisper  # noqa: F401
        return "faster-whisper (local)"
    except Exception:  # noqa: BLE001
        return None


def transcribe(data: bytes, filename: str = "question.wav", model: str = "whisper-large-v3-turbo",
               timeout: float = 60.0) -> dict:
    """Return {"text", "language", "engine"}. Raises VoiceUnavailable when no engine can transcribe."""
    if not data:
        raise VoiceUnavailable("empty recording")
    if len(data) > MAX_BYTES:
        raise VoiceUnavailable("recording too long - please keep it under about 2 minutes")
    key = os.environ.get("GROQ_API_KEY")
    if key:
        try:
            r = requests.post("https://api.groq.com/openai/v1/audio/transcriptions",
                              headers={"Authorization": f"Bearer {key}"},
                              files={"file": (filename, data)},
                              data={"model": model, "response_format": "verbose_json", "temperature": "0"},
                              timeout=timeout)
            r.raise_for_status()
            js = r.json()
            return {"text": (js.get("text") or "").strip(), "language": js.get("language"), "engine": f"groq {model}"}
        except requests.RequestException as exc:
            log.warning("Groq transcription failed: %s", exc)
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:  # noqa: BLE001
        raise VoiceUnavailable("voice input needs GROQ_API_KEY in .env (or faster-whisper installed)") from exc
    m = WhisperModel("small", device="cpu", compute_type="int8")
    segments, info = m.transcribe(io.BytesIO(data))
    return {"text": " ".join(s.text.strip() for s in segments).strip(), "language": info.language,
            "engine": "faster-whisper small (local)"}
