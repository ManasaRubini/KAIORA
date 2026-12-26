"""REST endpoints for paired session creation, joining, preferences, and closing."""

from __future__ import annotations

import logging

from flask import Blueprint, current_app, jsonify, request

from app.models.session_repository import (
    InvalidSessionInputError,
    SessionClosedError,
    SessionExpiredError,
    SessionFullError,
    SessionNotFoundError,
)
from app.utils.auth import extract_bearer_token

logger = logging.getLogger(__name__)
sessions_bp = Blueprint("sessions", __name__)


def _check_rate_limit(scope: str, limit_key: str):
    limiter = current_app.extensions.get("rate_limiter")
    if limiter is None:
        return None
    client_ip = request.remote_addr or "unknown"
    limit = int(current_app.config[limit_key])
    window = int(current_app.config["RATE_LIMIT_WINDOW_SECONDS"])
    allowed, retry_after = limiter.allow(scope, client_ip, limit, window)
    if not allowed:
        logger.warning("Rate limit exceeded (scope=%s)", scope)
        response = jsonify(
            {
                "error": "rate_limited",
                "message": "Too many requests. Please wait before trying again.",
                "retry_after_seconds": retry_after,
            }
        )
        response.headers["Retry-After"] = str(retry_after)
        return response, 429
    return None


def _get_repo():
    return current_app.extensions["session_repo"]


def _get_authenticated_context():
    token = extract_bearer_token(request.headers)
    if not token:
        return None, (
            jsonify(
                {
                    "error": "unauthorized",
                    "message": "Missing Authorization Bearer token.",
                }
            ),
            401,
        )
    context = _get_repo().authenticate_token(token)
    if not context:
        return None, (
            jsonify(
                {
                    "error": "unauthorized",
                    "message": "Invalid, closed, or expired session token.",
                }
            ),
            401,
        )
    return context, None


def _parse_json_object() -> dict:
    payload = request.get_json(silent=True)
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise InvalidSessionInputError("Request body must be a JSON object.")
    return payload


@sessions_bp.post("")
def create_session():
    """Create a new paired communication session and return host token once."""
    limited = _check_rate_limit("create_session", "RATE_LIMIT_CREATE_SESSION")
    if limited:
        return limited
    try:
        payload = _parse_json_object()
        preferred_language = payload.get("preferred_language", "en")
        result = _get_repo().create_session(
            preferred_language=preferred_language,
            ttl_minutes=current_app.config["SESSION_TOKEN_TTL_MINUTES"],
        )
        logger.info("Session created (code=%s)", result["session_code"])
        return jsonify(result), 201
    except InvalidSessionInputError as exc:
        return jsonify({"error": "invalid_input", "message": str(exc)}), 400


@sessions_bp.post("/join")
def join_session():
    """Join an existing active session by pairing code as guest."""
    limited = _check_rate_limit("join_session", "RATE_LIMIT_JOIN_SESSION")
    if limited:
        return limited
    try:
        payload = _parse_json_object()
        session_code = payload.get("session_code", "")
        preferred_language = payload.get("preferred_language", "en")
        result = _get_repo().join_session(
            session_code=session_code,
            preferred_language=preferred_language,
        )
        logger.info("Participant joined session (role=guest)")
        return jsonify(result), 200
    except InvalidSessionInputError as exc:
        return jsonify({"error": "invalid_input", "message": str(exc)}), 400
    except SessionNotFoundError as exc:
        return jsonify({"error": "not_found", "message": str(exc)}), 404
    except SessionClosedError as exc:
        return jsonify({"error": "session_closed", "message": str(exc)}), 409
    except SessionFullError as exc:
        return jsonify({"error": "session_full", "message": str(exc)}), 409
    except SessionExpiredError as exc:
        return jsonify({"error": "session_expired", "message": str(exc)}), 410


@sessions_bp.get("/me")
def get_my_session():
    """Return authenticated participant and session metadata (no token hash)."""
    context, error = _get_authenticated_context()
    if error:
        return error
    return jsonify(context), 200


@sessions_bp.patch("/me/preferences")
def update_my_preferences():
    """Update authenticated participant's language and/or Kaiora enabled flag."""
    context, error = _get_authenticated_context()
    if error:
        return error
    try:
        payload = _parse_json_object()
        updated = _get_repo().update_participant_preferences(
            participant_id=context["participant"]["id"],
            preferred_language=payload.get("preferred_language"),
            kaiora_enabled=payload.get("kaiora_enabled"),
        )
        return jsonify({"participant": updated}), 200
    except InvalidSessionInputError as exc:
        return jsonify({"error": "invalid_input", "message": str(exc)}), 400
    except SessionNotFoundError as exc:
        return jsonify({"error": "not_found", "message": str(exc)}), 404


@sessions_bp.post("/me/close")
def close_my_session():
    """Close the authenticated participant's session explicitly."""
    context, error = _get_authenticated_context()
    if error:
        return error
    try:
        _get_repo().close_session(context["session_id"])
        return jsonify({"status": "closed", "session_id": context["session_id"]}), 200
    except SessionNotFoundError as exc:
        return jsonify({"error": "not_found", "message": str(exc)}), 404
