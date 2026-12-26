"""REST endpoints for reverse communication: local ASR, captions & validated ISL videos."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify, request, send_file

from app.models.session_repository import InvalidSessionInputError, validate_language

reverse_bp = Blueprint("reverse", __name__)


def _parse_json_object() -> dict:
    payload = request.get_json(silent=True)
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise InvalidSessionInputError("Request body must be a JSON object.")
    return payload


@reverse_bp.get("/status")
def get_reverse_status():
    """Return honest local status of ASR and validated ISL video coverage."""
    asr_svc = current_app.extensions["asr_service"]
    video_cat = current_app.extensions["isl_video_catalog"]
    return (
        jsonify(
            {
                "asr": asr_svc.get_status(),
                "isl_videos": video_cat.get_coverage(),
            }
        ),
        200,
    )


@reverse_bp.post("/asr")
def transcribe_and_prepare_response():
    """Transcribe short ephemeral audio, optionally translate, and look up approved ISL video.

    Returns a single synchronized communication-turn bundle (`message_id` binds
    caption text, translation metadata, and ISL video lookup together).
    """
    audio_file = request.files.get("audio")
    if audio_file is None:
        return (
            jsonify({"error": "invalid_input", "message": "Missing multipart 'audio' file."}),
            400,
        )

    language_hint = request.form.get("language") or None
    target_language_raw = request.form.get("target_language") or None
    audio_bytes = audio_file.read()

    asr_svc = current_app.extensions["asr_service"]
    tx_svc = current_app.extensions["translation_service"]
    video_cat = current_app.extensions["isl_video_catalog"]

    try:
        target_language = (
            validate_language(target_language_raw) if target_language_raw else None
        )
        asr_result = asr_svc.transcribe_bytes(
            audio_bytes=audio_bytes,
            filename=audio_file.filename or "audio.wav",
            language_hint=language_hint,
        )
    except InvalidSessionInputError as exc:
        return jsonify({"error": "invalid_input", "message": str(exc)}), 400

    if not asr_result.get("transcribed"):
        return (
            jsonify(
                {
                    "error": "asr_unavailable",
                    "engine": asr_result.get("engine"),
                    "processing_location": asr_result.get("processing_location"),
                    "message": asr_result.get("reason", "Local ASR is unavailable."),
                }
            ),
            503,
        )

    transcript = asr_result["text"]
    detected_lang = asr_result.get("detected_language")
    effective_src = detected_lang if detected_lang in {"en", "ta"} else (language_hint or "en")
    effective_tgt = target_language or effective_src

    translation_result = None
    caption_text = transcript
    if transcript:
        translation_result = tx_svc.translate(
            text=transcript,
            source_language=effective_src,
            target_language=effective_tgt,
        )
        caption_text = translation_result["translated_text"]

    isl_video = (
        video_cat.lookup(caption_text, language=effective_tgt)
        if caption_text
        else {
            "found": False,
            "supported": False,
            "validation_status": "empty",
            "video_url": None,
        }
    )

    return (
        jsonify(
            {
                "message_id": str(uuid.uuid4()),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "asr": asr_result,
                "translation": translation_result,
                "caption_text": caption_text,
                "target_language": effective_tgt,
                "isl_video": isl_video,
            }
        ),
        200,
    )


@reverse_bp.post("/isl-videos/lookup")
def lookup_isl_video():
    """Look up an expert-validated ISL signing clip for the given text/language."""
    try:
        payload = _parse_json_object()
        video_cat = current_app.extensions["isl_video_catalog"]
        result = video_cat.lookup(
            text=payload.get("text"),
            language=payload.get("language", "en"),
        )
        return jsonify(result), 200
    except InvalidSessionInputError as exc:
        return jsonify({"error": "invalid_input", "message": str(exc)}), 400


@reverse_bp.get("/isl-videos/coverage")
def get_isl_video_coverage():
    """Return honest coverage counts of approved vs pending/rejected ISL clips."""
    video_cat = current_app.extensions["isl_video_catalog"]
    return jsonify(video_cat.get_coverage()), 200


@reverse_bp.get("/isl-videos/file/<filename>")
def serve_approved_isl_video(filename: str):
    """Serve ONLY approved, existing ISL video files (blocks traversal & pending clips)."""
    video_cat = current_app.extensions["isl_video_catalog"]
    path = video_cat.resolve_approved_file(filename)
    if path is None:
        return (
            jsonify(
                {
                    "error": "not_found",
                    "message": "No approved ISL video file found for that identifier.",
                }
            ),
            404,
        )
    response = send_file(path, conditional=True)
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response
