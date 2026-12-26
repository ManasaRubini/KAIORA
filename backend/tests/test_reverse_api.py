"""Integration tests for Phase 5 Task 5.3: /api/reverse synchronized endpoints."""

from __future__ import annotations

import io
import json

import pytest

from app import create_app
from app.services.asr import FasterWhisperService
from app.services.isl_videos import ISLVideoCatalog
from app.services.translation import TranslationService


@pytest.fixture()
def reverse_client(tmp_path):
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    (videos_dir / "hello.mp4").write_bytes(b"mp4bytes")

    manifest = {
        "assets": [
            {
                "gloss_key": "HELLO",
                "language": "ta",
                "display_text": "வணக்கம்",
                "video_filename": "hello.mp4",
                "validation_status": "approved",
            },
            {
                "gloss_key": "THANKS",
                "language": "en",
                "display_text": "Thank you",
                "video_filename": "thanks.mp4",
                "validation_status": "pending",
            },
        ]
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    asr_svc = FasterWhisperService(
        transcribe_fn=lambda *_: {
            "text": "Hello.",
            "detected_language": "en",
            "language_probability": 0.96,
        }
    )
    tx_svc = TranslationService(backend_translate_fn=lambda *_: None)
    video_cat = ISLVideoCatalog(manifest_path=manifest_path, videos_dir=videos_dir)

    app = create_app(
        config_override={
            "FLASK_ENV": "testing",
            "TESTING": True,
            "DEBUG": False,
            "ALLOWED_ORIGINS": ["http://localhost:5173"],
        },
        asr_service=asr_svc,
        translation_service=tx_svc,
        isl_video_catalog=video_cat,
    )
    return app.test_client()


def test_reverse_status_and_coverage(reverse_client):
    res = reverse_client.get("/api/reverse/status")
    assert res.status_code == 200
    data = res.get_json()
    assert data["asr"]["engine"] == "faster_whisper_local"
    assert data["isl_videos"]["approved_with_file_count"] == 1
    assert data["isl_videos"]["pending_count"] == 1


def test_synchronized_asr_translate_and_video_bundle(reverse_client):
    res = reverse_client.post(
        "/api/reverse/asr",
        data={
            "audio": (io.BytesIO(b"RIFFfake"), "turn.wav"),
            "target_language": "ta",
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["message_id"]
    assert body["asr"]["text"] == "Hello."
    assert body["caption_text"] == "வணக்கம்."
    assert body["isl_video"]["found"] is True
    assert body["isl_video"]["video_url"] == "/api/reverse/isl-videos/file/hello.mp4"


def test_serve_approved_video_and_block_pending_or_missing(reverse_client):
    ok = reverse_client.get("/api/reverse/isl-videos/file/hello.mp4")
    assert ok.status_code == 200
    assert ok.data == b"mp4bytes"

    pending = reverse_client.get("/api/reverse/isl-videos/file/thanks.mp4")
    assert pending.status_code == 404

    lookup = reverse_client.post(
        "/api/reverse/isl-videos/lookup",
        json={"text": "Unsupported sentence", "language": "en"},
    )
    assert lookup.status_code == 200
    assert lookup.get_json()["found"] is False
