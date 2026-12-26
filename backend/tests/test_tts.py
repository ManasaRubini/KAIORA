"""Unit tests for Phase 4 Task 4.3: optional local Piper TTS service wrapper."""

from __future__ import annotations

import pytest

from app.models.session_repository import InvalidSessionInputError
from app.services.tts import MAX_TTS_LENGTH, PiperTTSService


def test_tts_reports_honest_unavailable_when_binary_missing():
    svc = PiperTTSService(voice_models={}, piper_binary="")
    # Force unavailable even if piper exists on host
    svc.piper_binary = None
    status = svc.get_status()
    assert status["binary_available"] is False
    assert status["processing_location"] == "inactive"

    res = svc.synthesize_wav("Hello.", "en")
    assert res["synthesized"] is False
    assert res["audio_bytes"] is None
    assert res["engine"] == "unavailable_local_tts"


def test_tts_reports_missing_voice_model_honestly(tmp_path):
    svc = PiperTTSService(voice_models={}, piper_binary="piper-fake")
    res = svc.synthesize_wav("வணக்கம்.", "ta")
    assert res["synthesized"] is False
    assert "PIPER_VOICE_TA" in res["reason"]


def test_tts_validates_inputs_strictly():
    svc = PiperTTSService(voice_models={}, piper_binary=None)
    with pytest.raises(InvalidSessionInputError):
        svc.synthesize_wav("   ", "en")
    with pytest.raises(InvalidSessionInputError):
        svc.synthesize_wav("a" * (MAX_TTS_LENGTH + 1), "en")
    with pytest.raises(InvalidSessionInputError):
        svc.synthesize_wav("Hello", "de")
