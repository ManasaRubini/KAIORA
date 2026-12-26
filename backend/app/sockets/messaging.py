"""Flask-SocketIO handlers for authenticated, ephemeral two-way messaging.

Privacy & security guarantees:
- Requires a valid session token on connect (never unauthenticated room access).
- Relays messages strictly within the paired session room in memory.
- Protects against duplicate delivery using bounded per-session client_message_id tracking.
- Never persists or logs plaintext message contents or session tokens.
"""

from __future__ import annotations

import logging
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any

from flask import current_app, request
from flask_socketio import SocketIO, emit, join_room, leave_room

from app.models.session_repository import (
    InvalidSessionInputError,
    SessionNotFoundError,
    validate_language,
)

logger = logging.getLogger(__name__)

MAX_RECENT_MESSAGE_IDS = 256
MAX_CLIENT_MESSAGE_ID_LENGTH = 64


def _find_peer_context(
    active_connections: dict[str, dict[str, Any]],
    session_id: str,
    sender_id: str,
) -> dict[str, Any] | None:
    for ctx in active_connections.values():
        if ctx["session_id"] == session_id and ctx["participant"]["id"] != sender_id:
            return ctx
    return None


def _record_message_id(
    seen_by_session: dict[str, OrderedDict[tuple[str, str], None]],
    session_id: str,
    sender_id: str,
    client_message_id: str,
) -> bool:
    """Record client_message_id if unseen. Returns False if duplicate."""
    seen = seen_by_session.setdefault(session_id, OrderedDict())
    key = (sender_id, client_message_id)
    if key in seen:
        return False
    seen[key] = None
    if len(seen) > MAX_RECENT_MESSAGE_IDS:
        seen.popitem(last=False)
    return True


def register_socket_handlers(socketio: SocketIO, session_repo: Any) -> dict[str, dict[str, Any]]:
    """Register authenticated Socket.IO events on the provided SocketIO server.

    Returns the in-memory active connection registry (useful for inspection/tests).
    """
    active_connections: dict[str, dict[str, Any]] = {}
    seen_message_ids: dict[str, OrderedDict[tuple[str, str], None]] = {}

    @socketio.on("connect")
    def handle_connect(auth: Any = None):
        if not isinstance(auth, dict):
            return False
        token = auth.get("token")
        if not isinstance(token, str) or not token.strip():
            return False

        context = session_repo.authenticate_token(token)
        if not context:
            return False

        sid = request.sid
        session_id = context["session_id"]
        active_connections[sid] = context
        join_room(session_id)

        emit("session_ready", context)
        emit(
            "participant_status",
            {
                "session_id": session_id,
                "participant": context["participant"],
                "status": "connected",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            to=session_id,
            skip_sid=sid,
        )
        logger.info("Participant connected (role=%s)", context["participant"]["role"])
        return True

    @socketio.on("disconnect")
    def handle_disconnect():
        sid = request.sid
        context = active_connections.pop(sid, None)
        if not context:
            return

        session_id = context["session_id"]
        leave_room(session_id)

        # Clean up ephemeral dedup cache once both participants have disconnected
        still_active = any(
            ctx["session_id"] == session_id for ctx in active_connections.values()
        )
        if not still_active:
            seen_message_ids.pop(session_id, None)

        emit(
            "participant_status",
            {
                "session_id": session_id,
                "participant": context["participant"],
                "status": "disconnected",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            to=session_id,
        )
        logger.info("Participant disconnected (role=%s)", context["participant"]["role"])

    @socketio.on("send_message")
    def handle_send_message(payload: Any):
        sid = request.sid
        context = active_connections.get(sid)
        if not context:
            return {"ok": False, "error": "unauthorized"}

        if not isinstance(payload, dict):
            return {"ok": False, "error": "invalid_payload"}

        raw_text = payload.get("text")
        if not isinstance(raw_text, str):
            return {"ok": False, "error": "text_required"}

        text = raw_text.strip()
        if not text:
            return {"ok": False, "error": "empty_message"}

        max_len = int(current_app.config["MAX_MESSAGE_LENGTH"])
        if len(text) > max_len:
            return {
                "ok": False,
                "error": "message_too_long",
                "max_length": max_len,
            }

        raw_lang = payload.get("source_language")
        try:
            source_language = (
                validate_language(raw_lang)
                if raw_lang is not None
                else context["participant"]["preferred_language"]
            )
        except InvalidSessionInputError:
            return {"ok": False, "error": "invalid_language"}

        participant = context["participant"]
        session_id = context["session_id"]

        raw_client_msg_id = payload.get("client_message_id")
        client_message_id: str | None = None
        if raw_client_msg_id is not None:
            if not isinstance(raw_client_msg_id, str) or not raw_client_msg_id.strip():
                return {"ok": False, "error": "invalid_client_message_id"}
            client_message_id = raw_client_msg_id.strip()
            if len(client_message_id) > MAX_CLIENT_MESSAGE_ID_LENGTH:
                return {"ok": False, "error": "invalid_client_message_id"}
            if not _record_message_id(
                seen_message_ids, session_id, participant["id"], client_message_id
            ):
                return {"ok": False, "error": "duplicate_message"}

        peer_ctx = _find_peer_context(active_connections, session_id, participant["id"])
        target_language = peer_ctx["participant"]["preferred_language"] if peer_ctx else None
        delivery_status = "delivered" if peer_ctx else "sent"

        message_id = str(uuid.uuid4())
        timestamp = datetime.now(timezone.utc).isoformat()

        message = {
            "id": message_id,
            "client_message_id": client_message_id,
            "session_id": session_id,
            "sender_id": participant["id"],
            "sender_role": participant["role"],
            "sender_label": participant["display_label"],
            "source_language": source_language,
            "target_language": target_language,
            "text": text,
            "message_type": "typed",
            "confirmation_status": "confirmed",
            "delivery_status": delivery_status,
            "timestamp": timestamp,
        }

        emit("receive_message", message, to=session_id)
        return {
            "ok": True,
            "message_id": message_id,
            "delivery_status": delivery_status,
            "timestamp": timestamp,
        }

    @socketio.on("update_preferences")
    def handle_update_preferences(payload: Any):
        sid = request.sid
        context = active_connections.get(sid)
        if not context:
            return {"ok": False, "error": "unauthorized"}

        if not isinstance(payload, dict):
            return {"ok": False, "error": "invalid_payload"}

        try:
            updated = session_repo.update_participant_preferences(
                participant_id=context["participant"]["id"],
                preferred_language=payload.get("preferred_language"),
                kaiora_enabled=payload.get("kaiora_enabled"),
            )
        except InvalidSessionInputError as exc:
            return {"ok": False, "error": "invalid_input", "message": str(exc)}
        except SessionNotFoundError as exc:
            return {"ok": False, "error": "not_found", "message": str(exc)}

        context["participant"] = updated
        active_connections[sid] = context

        emit(
            "participant_updated",
            {
                "session_id": context["session_id"],
                "participant": updated,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            to=context["session_id"],
        )
        return {"ok": True, "participant": updated}

    return active_connections
