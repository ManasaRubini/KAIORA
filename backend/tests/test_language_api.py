"""Integration tests for Phase 4 Task 4.4: /api/language REST endpoints."""

from __future__ import annotations

import pytest

from app import create_app
from app.services.translation import TranslationService
from app.services.tts import PiperTTSService


@pytest.fixture()
def lang_client():
    tx_svc = TranslationService(backend_translate_fn=lambda *_: None)
    tts_svc = PiperTTSService(voice_models={}, piper_binary=None)
    tts_svc.piper_binary = None
    app = create_app(
        config_override={
            "FLASK_ENV": "testing",
            "TESTING": True,
            "DEBUG": False,
            "ALLOWED_ORIGINS": ["http://localhost:5173"],
        },
        translation_service=tx_svc,
        tts_service=tts_svc,
    )
    return app.test_client()


def test_language_status_endpoint(lang_client):
    res = lang_client.get("/api/language/status")
    assert res.status_code == 200
    data = res.get_json()
    assert data["supported_modes"] == ["en->en", "en->ta", "ta->en", "ta->ta"]
    assert data["supported_gloss_count"] == 9
    assert data["tts"]["processing_location"] == "inactive"


def test_interpret_endpoint_valid_and_invalid(lang_client):
    ok = lang_client.post(
        "/api/language/interpret",
        json={"glosses": ["HELLO", "HOW_ARE_YOU"], "target_language": "ta"},
    )
    assert ok.status_code == 200
    body = ok.get_json()
    assert body["requires_confirmation"] is True
    assert "வணக்கம்" in body["provisional_text"]

    bad = lang_client.post("/api/language/interpret", json={"glosses": []})
    assert bad.status_code == 400


def test_translate_endpoint_phrase_and_fallback(lang_client):
    hit = lang_client.post(
        "/api/language/translate",
        json={"text": "Thank you.", "source_language": "en", "target_language": "ta"},
    )
    assert hit.status_code == 200
    assert hit.get_json()["translated_text"] == "நன்றி."

    miss = lang_client.post(
        "/api/language/translate",
        json={"text": "Unknown sentence.", "source_language": "en", "target_language": "ta"},
    )
    assert miss.status_code == 200
    assert miss.get_json()["translated"] is False
    assert miss.get_json()["translated_text"] == "Unknown sentence."


def test_tts_endpoint_returns_503_when_local_piper_unavailable(lang_client):
    res = lang_client.post(
        "/api/language/tts",
        json={"text": "Hello.", "language": "en"},
    )
    assert res.status_code == 503
    assert res.get_json()["error"] == "tts_unavailable"
