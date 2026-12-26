"""Unit tests for Phase 5 Task 5.2: validated ISL signing video catalog & safety checks."""

from __future__ import annotations

import json

import pytest

from app.models.session_repository import InvalidSessionInputError
from app.services.isl_videos import ISLVideoCatalog


def _build_catalog(tmp_path):
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    (videos_dir / "hello.mp4").write_bytes(b"fake-mp4-data")

    manifest = {
        "assets": [
            {
                "gloss_key": "HELLO",
                "language": "en",
                "display_text": "Hello",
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
            {
                "gloss_key": "GHOST",
                "language": "ta",
                "display_text": "வணக்கம்",
                "video_filename": "missing.mp4",
                "validation_status": "approved",
            },
        ]
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return ISLVideoCatalog(manifest_path=manifest_path, videos_dir=videos_dir)


def test_lookup_returns_only_approved_existing_clip(tmp_path):
    cat = _build_catalog(tmp_path)
    ok = cat.lookup("Hello!", "en")
    assert ok["found"] is True
    assert ok["video_url"] == "/api/reverse/isl-videos/file/hello.mp4"

    pending = cat.lookup("Thank you", "en")
    assert pending["found"] is False
    assert pending["validation_status"] == "pending"

    missing = cat.lookup("வணக்கம்", "ta")
    assert missing["found"] is False
    assert missing["validation_status"] == "missing_file"

    unsupported = cat.lookup("Where is the train?", "en")
    assert unsupported["found"] is False
    assert unsupported["validation_status"] == "unsupported"


def test_path_traversal_and_unapproved_file_blocked(tmp_path):
    cat = _build_catalog(tmp_path)
    assert cat.resolve_approved_file("../secret.mp4") is None
    assert cat.resolve_approved_file("thanks.mp4") is None
    assert cat.resolve_approved_file("hello.mp4") is not None


def test_coverage_and_invalid_inputs(tmp_path):
    cat = _build_catalog(tmp_path)
    cov = cat.get_coverage()
    assert cov["total_entries"] == 3
    assert cov["approved_count"] == 2
    assert cov["approved_with_file_count"] == 1
    assert cov["pending_count"] == 1
    assert cov["playable_phrases_by_language"]["en"] == ["Hello"]

    with pytest.raises(InvalidSessionInputError):
        cat.lookup("   ", "en")
    with pytest.raises(InvalidSessionInputError):
        cat.lookup("Hello", "fr")
