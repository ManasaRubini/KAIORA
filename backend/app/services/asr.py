"""Local speech-to-text (ASR) wrapper using faster-whisper (open-source MIT).

Privacy & security guarantees:
- Runs strictly locally on CPU/GPU (zero paid cloud ASR APIs).
- Loads weights lazily with `local_files_only=True` by default (no silent downloads).
- Writes incoming audio only to a short-lived temp file deleted immediately in `finally`.
- Never stores microphone recordings or transcripts.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

from app.models.session_repository import (
    SUPPORTED_LANGUAGES,
    InvalidSessionInputError,
    validate_language,
)

logger = logging.getLogger(__name__)

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB cap for short spoken turns
ALLOWED_AUDIO_EXTS = frozenset({".wav", ".webm", ".ogg", ".mp3", ".m4a"})


class FasterWhisperService:
    """Lazy local Tamil/English speech recognizer with honest availability reporting."""

    def __init__(
        self,
        model_path_or_size: str | None = None,
        device: str = "cpu",
        compute_type: str = "int8",
        local_files_only: bool = True,
        transcribe_fn: Callable[[Path, str | None], dict[str, Any]] | None = None,
    ) -> None:
        self.model_ref = (
            model_path_or_size
            or os.getenv("WHISPER_MODEL_PATH", "").strip()
            or os.getenv("WHISPER_MODEL_SIZE", "small").strip()
        )
        self.device = device
        self.compute_type = compute_type
        self.local_files_only = local_files_only
        self._model: Any = None
        self._unavailable_reason: str | None = None
        self._transcribe_override = transcribe_fn

    def _ensure_model(self) -> Any | None:
        if self._model is not None:
            return self._model
        if self._unavailable_reason is not None:
            return None
        try:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_ref,
                device=self.device,
                compute_type=self.compute_type,
                local_files_only=self.local_files_only,
            )
            return self._model
        except Exception as exc:
            self._unavailable_reason = str(exc)
            logger.info("Local faster-whisper model unavailable: %s", exc)
            return None

    def get_status(self) -> dict[str, Any]:
        if self._transcribe_override is not None:
            state = "mock_injected"
        elif self._model is not None:
            state = "loaded_local"
        elif self._unavailable_reason is not None:
            state = "unavailable"
        else:
            state = "not_loaded"
        return {
            "engine": "faster_whisper_local",
            "model_ref": self.model_ref,
            "state": state,
            "local_files_only": self.local_files_only,
            "processing_location": "local" if state in {"loaded_local", "mock_injected"} else "inactive",
        }

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language_hint: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe short ephemeral audio bytes into Tamil/English text."""
        if not isinstance(audio_bytes, (bytes, bytearray)) or len(audio_bytes) == 0:
            raise InvalidSessionInputError("Audio payload cannot be empty.")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise InvalidSessionInputError(
                f"Audio payload exceeds maximum size ({MAX_AUDIO_BYTES // (1024 * 1024)} MB)."
            )

        lang: str | None = None
        if language_hint is not None and str(language_hint).strip():
            lang = validate_language(language_hint)

        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_AUDIO_EXTS:
            suffix = ".wav"

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = Path(tmp.name)

            if self._transcribe_override is not None:
                raw = self._transcribe_override(tmp_path, lang)
            else:
                model = self._ensure_model()
                if model is None:
                    return {
                        "transcribed": False,
                        "text": "",
                        "detected_language": None,
                        "supported_language": False,
                        "engine": "unavailable_local_asr",
                        "processing_location": "inactive",
                        "reason": (
                            "Local faster-whisper model weights are not cached/configured. "
                            "Set WHISPER_MODEL_PATH in .env or cache weights locally."
                        ),
                    }
                segments, info = model.transcribe(
                    str(tmp_path),
                    language=lang,
                    vad_filter=True,
                )
                text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
                raw = {
                    "text": text,
                    "detected_language": info.language,
                    "language_probability": round(float(info.language_probability or 0.0), 4),
                }

            detected = str(raw.get("detected_language") or "").lower() or None
            supported = bool(detected in SUPPORTED_LANGUAGES)
            return {
                "transcribed": True,
                "text": str(raw.get("text", "")).strip(),
                "detected_language": detected,
                "language_probability": raw.get("language_probability"),
                "supported_language": supported,
                "engine": "faster_whisper_local",
                "processing_location": "local",
            }
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
