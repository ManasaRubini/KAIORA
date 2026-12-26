"""REST endpoints for gloss interpretation, Tamil/English translation, and optional local TTS."""

from __future__ import annotations

from flask import Blueprint, Response, current_app, jsonify, request

from app.models.session_repository import InvalidSessionInputError
from app.services.interpretation import (
    SUPPORTED_GLOSS_PHRASES,
    interpret_gloss_sequence,
)

language_bp = Blueprint("language", __name__)


def _parse_json_object() -> dict:
    payload = request.get_json(silent=True)
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise InvalidSessionInputError("Request body must be a JSON object.")
    return payload


@language_bp.get("/status")
def get_language_status():
    """Return honest local status of interpretation, translation, and TTS services."""
    translation_svc = current_app.extensions["translation_service"]
    tts_svc = current_app.extensions["tts_service"]
    return (
        jsonify(
            {
                "supported_modes": ["en->en", "en->ta", "ta->en", "ta->ta"],
                "supported_gloss_count": len(SUPPORTED_GLOSS_PHRASES),
                "translation": translation_svc.get_status(),
                "tts": tts_svc.get_status(),
            }
        ),
        200,
    )


@language_bp.post("/interpret")
def interpret_glosses():
    """Convert confirmed/provisional ISL gloss labels into a provisional sentence."""
    try:
        payload = _parse_json_object()
        result = interpret_gloss_sequence(
            glosses=payload.get("glosses"),
            target_language=payload.get("target_language", "en"),
        )
        return jsonify(result), 200
    except InvalidSessionInputError as exc:
        return jsonify({"error": "invalid_input", "message": str(exc)}), 400


@language_bp.post("/translate")
def translate_text():
    """Translate text across en->en, en->ta, ta->en, or ta->ta with honest fallback."""
    try:
        payload = _parse_json_object()
        translation_svc = current_app.extensions["translation_service"]
        result = translation_svc.translate(
            text=payload.get("text"),
            source_language=payload.get("source_language", "en"),
            target_language=payload.get("target_language", "ta"),
        )
        return jsonify(result), 200
    except InvalidSessionInputError as exc:
        return jsonify({"error": "invalid_input", "message": str(exc)}), 400


@language_bp.post("/tts")
def synthesize_speech():
    """Synthesize optional local WAV speech (ephemeral, Cache-Control: no-store)."""
    try:
        payload = _parse_json_object()
        tts_svc = current_app.extensions["tts_service"]
        result = tts_svc.synthesize_wav(
            text=payload.get("text"),
            language=payload.get("language", "en"),
        )
    except InvalidSessionInputError as exc:
        return jsonify({"error": "invalid_input", "message": str(exc)}), 400

    if not result.get("synthesized"):
        return (
            jsonify(
                {
                    "error": "tts_unavailable",
                    "engine": result.get("engine"),
                    "processing_location": result.get("processing_location"),
                    "message": result.get("reason", "Local TTS is unavailable."),
                }
            ),
            503,
        )

    response = Response(result["audio_bytes"], mimetype="audio/wav", status=200)
    response.headers["Cache-Control"] = "no-store"
    return response
