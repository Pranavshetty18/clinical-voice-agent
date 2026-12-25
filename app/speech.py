"""Pluggable speech-to-text and text-to-speech backends.

Core service and tests need no audio hardware, no model download, no network:
- STT default: transcript passthrough (caller supplies text).
- STT optional: faster-whisper (requirements-optional.txt), lazily imported,
  model size via WHISPER_MODEL (default 'tiny').
- TTS default: text fallback (returns the text with backend='text').
- TTS optional: gTTS (network) via TTS_BACKEND=gtts, lazily imported.
"""
from __future__ import annotations
import io, os
from typing import Protocol

class STTBackend(Protocol):
    name: str
    def transcribe(self, audio: bytes, filename: str = "audio.wav") -> str: ...

class TranscriptBackend:
    """Fallback when no audio model is configured: transcript supplied as text."""
    name = "transcript"
    def transcribe(self, audio: bytes, filename: str = "audio.wav") -> str:
        raise RuntimeError("No STT model configured; supply a transcript or install "
                           "faster-whisper and set STT_BACKEND=faster-whisper")

class FasterWhisperBackend:
    name = "faster-whisper"
    def __init__(self, model_size: str | None = None):
        self.model_size = model_size or os.getenv("WHISPER_MODEL", "tiny")
        self._model = None
    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # optional dependency
            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        return self._model
    def transcribe(self, audio: bytes, filename: str = "audio.wav") -> str:
        segments, _info = self._load().transcribe(io.BytesIO(audio))
        return " ".join(s.text.strip() for s in segments).strip()

def get_stt_backend() -> STTBackend:
    if os.getenv("STT_BACKEND") == "faster-whisper":
        return FasterWhisperBackend()
    return TranscriptBackend()

class TextTTSBackend:
    """Always-available fallback: returns text, clearly labelled as not audio."""
    name = "text"
    def synthesise(self, text: str) -> dict:
        return {"backend": self.name, "audio_base64": None, "text": text}

class GTTSBackend:
    name = "gtts"
    def synthesise(self, text: str) -> dict:
        import base64
        from gtts import gTTS  # optional dependency, needs network
        buf = io.BytesIO()
        gTTS(text=text, lang="en").write_to_fp(buf)
        return {"backend": self.name,
                "audio_base64": base64.b64encode(buf.getvalue()).decode(),
                "text": text}

def get_tts_backend():
    if os.getenv("TTS_BACKEND") == "gtts":
        return GTTSBackend()
    return TextTTSBackend()
