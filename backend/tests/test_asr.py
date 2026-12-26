"""Unit tests for Phase 5 Task 5.1: local faster-whisper ASR service wrapper."""

from __future__ import annotations

import pytest

from app.models.session_repository import InvalidSessionInputError
from app.services.asr import MAX_AUDIO_BYTES, FasterWhisperService


def test_asr_validates_empty_oversized_and_bad_language():
    svc = FasterWhisperService(transcribe_fn=lambda *_: {"text": "ok", "detected_language": "en"})
    with pytest.raises(InvalidSessionInputError):
        svc.transcribe_bytes(b"")
    with pytest.raises(InvalidSessionInputError):
        svc.transcribe_bytes(b"x" * (MAX_AUDIO_BYTES + 1))
    with pytest.raises(InvalidSessionInputError):
        svc.transcribe_bytes(b"abc", language_hint="es")


def test_asr_mocked_transcription_and_temp_cleanup():
    captured_paths = []

    def fake_transcribe(path, lang):
        captured_paths.append(path)
        assert path.exists()
        assert lang == "ta"
        return {"text": "வணக்கம்", "detected_language": "ta", "language_probability": 0.94}

    svc = FasterWhisperService(transcribe_fn=fake_transcribe)
    res = svc.transcribe_bytes(b"RIFFfakewav", filename="clip.wav", language_hint="ta")

    assert res["transcribed"] is True
    assert res["text"] == "வணக்கம்"
    assert res["detected_language"] == "ta"
    assert res["supported_language"] is True
    assert res["processing_location"] == "local"
    # Temp file MUST be deleted immediately after transcription
    assert captured_paths and not captured_paths[0].exists()


def test_asr_flags_unsupported_detected_language():
    svc = FasterWhisperService(
        transcribe_fn=lambda *_: {"text": "bonjour", "detected_language": "fr", "language_probability": 0.88}
    )
    res = svc.transcribe_bytes(b"RIFFfakewav")
    assert res["detected_language"] == "fr"
    assert res["supported_language"] is False


def test_asr_reports_unavailable_honestly_when_weights_missing(monkeypatch):
    svc = FasterWhisperService(model_path_or_size="nonexistent-local-model-xyz", local_files_only=True)
    res = svc.transcribe_bytes(b"RIFFfakewav")
    assert res["transcribed"] is False
    assert res["engine"] == "unavailable_local_asr"
    assert res["processing_location"] == "inactive"
