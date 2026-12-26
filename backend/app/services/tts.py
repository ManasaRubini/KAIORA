"""Optional local Piper TTS service wrapper (open-source MIT, zero cloud APIs).

Privacy & security guarantees:
- Runs strictly locally via the `piper` CLI (`shell=False`, text passed on stdin).
- Never persists generated speech audio to disk beyond an immediate temp file
  cleaned up in `finally`.
- Never fabricates audio when `piper` or a local `.onnx` voice model is missing.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from app.models.session_repository import InvalidSessionInputError, validate_language

MAX_TTS_LENGTH = 1000


class PiperTTSService:
    """Synthesizes optional Tamil or English speech locally using Piper ONNX voices."""

    def __init__(
        self,
        voice_models: dict[str, str | Path] | None = None,
        piper_binary: str | None = None,
        timeout_seconds: int = 15,
    ) -> None:
        self.piper_binary = piper_binary or shutil.which("piper")
        self.timeout_seconds = timeout_seconds

        if voice_models is not None:
            self.voice_models = {k: Path(v) for k, v in voice_models.items() if v}
        else:
            self.voice_models = {}
            for lang, env_key in (("en", "PIPER_VOICE_EN"), ("ta", "PIPER_VOICE_TA")):
                raw = os.getenv(env_key, "").strip()
                if raw:
                    self.voice_models[lang] = Path(raw)

    def get_status(self) -> dict[str, Any]:
        """Report actual local binary and voice-model availability honestly."""
        voices: dict[str, bool] = {}
        for lang in ("en", "ta"):
            path = self.voice_models.get(lang)
            voices[lang] = bool(path and path.exists() and path.is_file())
        return {
            "engine": "piper_local",
            "binary_available": bool(self.piper_binary),
            "voices_available": voices,
            "processing_location": "local" if self.piper_binary else "inactive",
        }

    def synthesize_wav(self, text: str, language: str = "en") -> dict[str, Any]:
        """Synthesize text into ephemeral WAV bytes when Piper + voice model exist."""
        lang = validate_language(language)
        if not isinstance(text, str) or not text.strip():
            raise InvalidSessionInputError("text must be a non-empty string.")
        cleaned = text.strip()
        if len(cleaned) > MAX_TTS_LENGTH:
            raise InvalidSessionInputError(
                f"TTS text must be {MAX_TTS_LENGTH} characters or fewer."
            )

        if not self.piper_binary:
            return {
                "synthesized": False,
                "language": lang,
                "audio_bytes": None,
                "engine": "unavailable_local_tts",
                "processing_location": "inactive",
                "reason": "Piper TTS binary is not installed on PATH.",
            }

        voice_path = self.voice_models.get(lang)
        if not voice_path or not voice_path.exists():
            return {
                "synthesized": False,
                "language": lang,
                "audio_bytes": None,
                "engine": "unavailable_local_tts",
                "processing_location": "inactive",
                "reason": (
                    f"Local Piper ONNX voice model for {lang!r} is not configured "
                    f"(set PIPER_VOICE_{lang.upper()} in .env)."
                ),
            }

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)

            proc = subprocess.run(
                [self.piper_binary, "--model", str(voice_path), "--output_file", str(tmp_path)],
                input=cleaned.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout_seconds,
                shell=False,
                check=False,
            )
            if proc.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
                return {
                    "synthesized": False,
                    "language": lang,
                    "audio_bytes": None,
                    "engine": "piper_local",
                    "processing_location": "local",
                    "reason": "Piper TTS exited without producing audio.",
                }

            wav_bytes = tmp_path.read_bytes()
            return {
                "synthesized": True,
                "language": lang,
                "audio_bytes": wav_bytes,
                "content_type": "audio/wav",
                "engine": "piper_local",
                "processing_location": "local",
            }
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
