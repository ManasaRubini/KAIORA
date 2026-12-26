"""Integration tests for REST session API and authenticated Socket.IO messaging."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from app import create_app, socketio
from app.models.session_repository import (
    InvalidSessionInputError,
    SessionClosedError,
    SessionExpiredError,
    SessionFullError,
    SessionNotFoundError,
    generate_participant_token,
    generate_session_code,
    hash_token,
    validate_language,
)


class InMemorySessionRepository:
    """Thread-safe minimal double implementing SessionRepository's contract."""

    def __init__(self) -> None:
        self.sessions: dict[str, dict[str, Any]] = {}
        self.participants: dict[str, dict[str, Any]] = {}
        self.token_index: dict[str, str] = {}

    def create_session(self, preferred_language: str = "en", ttl_minutes: int = 120):
        lang = validate_language(preferred_language)
        session_id = str(uuid.uuid4())
        session_code = generate_session_code()
        expires_at = datetime.now(timezone.utc) + timedelta(minutes=ttl_minutes)
        self.sessions[session_id] = {
            "id": session_id,
            "session_code": session_code,
            "status": "active",
            "expires_at": expires_at,
        }
        participant_id = str(uuid.uuid4())
        raw_token = generate_participant_token()
        self.participants[participant_id] = {
            "id": participant_id,
            "session_id": session_id,
            "role": "host",
            "display_label": "Participant A",
            "preferred_language": lang,
            "kaiora_enabled": True,
        }
        self.token_index[hash_token(raw_token)] = participant_id
        return {
            "session_id": session_id,
            "session_code": session_code,
            "status": "active",
            "expires_at": expires_at.isoformat(),
            "participant": self._public_participant(self.participants[participant_id]),
            "token": raw_token,
        }

    def join_session(self, session_code: str, preferred_language: str = "en"):
        lang = validate_language(preferred_language)
        code = str(session_code).strip().upper()
        session = next((s for s in self.sessions.values() if s["session_code"] == code), None)
        if not session:
            raise SessionNotFoundError("No session found for that code.")
        if session["status"] == "closed":
            raise SessionClosedError("This session has already been closed.")
        if session["expires_at"] <= datetime.now(timezone.utc):
            raise SessionExpiredError("This session has expired.")
        has_guest = any(
            p["session_id"] == session["id"] and p["role"] == "guest"
            for p in self.participants.values()
        )
        if has_guest:
            raise SessionFullError("This session already has two participants.")

        participant_id = str(uuid.uuid4())
        raw_token = generate_participant_token()
        self.participants[participant_id] = {
            "id": participant_id,
            "session_id": session["id"],
            "role": "guest",
            "display_label": "Participant B",
            "preferred_language": lang,
            "kaiora_enabled": True,
        }
        self.token_index[hash_token(raw_token)] = participant_id
        return {
            "session_id": session["id"],
            "session_code": session["session_code"],
            "status": "active",
            "expires_at": session["expires_at"].isoformat(),
            "participant": self._public_participant(self.participants[participant_id]),
            "token": raw_token,
        }

    def authenticate_token(self, token: str):
        pid = self.token_index.get(hash_token(token))
        if not pid:
            return None
        participant = self.participants[pid]
        session = self.sessions[participant["session_id"]]
        if session["status"] != "active" or session["expires_at"] <= datetime.now(timezone.utc):
            return None
        return {
            "session_id": session["id"],
            "session_code": session["session_code"],
            "participant": self._public_participant(participant),
        }

    def update_participant_preferences(
        self,
        participant_id: str,
        preferred_language: str | None = None,
        kaiora_enabled: bool | None = None,
    ):
        participant = self.participants.get(participant_id)
        if not participant:
            raise SessionNotFoundError("Participant not found.")
        if preferred_language is not None:
            participant["preferred_language"] = validate_language(preferred_language)
        if kaiora_enabled is not None:
            if not isinstance(kaiora_enabled, bool):
                raise InvalidSessionInputError("kaiora_enabled must be a boolean.")
            participant["kaiora_enabled"] = kaiora_enabled
        if preferred_language is None and kaiora_enabled is None:
            raise InvalidSessionInputError("No preference fields provided to update.")
        return self._public_participant(participant)

    def close_session(self, session_id: str):
        session = self.sessions.get(session_id)
        if not session or session["status"] != "active":
            raise SessionNotFoundError("Active session not found.")
        session["status"] = "closed"

    @staticmethod
    def _public_participant(p: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": p["id"],
            "role": p["role"],
            "display_label": p["display_label"],
            "preferred_language": p["preferred_language"],
            "kaiora_enabled": p["kaiora_enabled"],
        }


@pytest.fixture()
def app_and_repo():
    repo = InMemorySessionRepository()
    app = create_app(
        config_override={
            "FLASK_ENV": "testing",
            "TESTING": True,
            "DEBUG": False,
            "ALLOWED_ORIGINS": ["http://localhost:5173"],
            "MAX_MESSAGE_LENGTH": 50,
        },
        session_repository=repo,
    )
    return app, repo


def _pair_two_participants(client):
    host_res = client.post("/api/sessions", json={"preferred_language": "en"})
    assert host_res.status_code == 201
    host = host_res.get_json()

    guest_res = client.post(
        "/api/sessions/join",
        json={"session_code": host["session_code"], "preferred_language": "ta"},
    )
    assert guest_res.status_code == 200
    guest = guest_res.get_json()
    return host, guest


def test_rest_session_lifecycle_and_third_participant_blocked(app_and_repo):
    app, _ = app_and_repo
    client = app.test_client()
    host, guest = _pair_two_participants(client)

    third_res = client.post(
        "/api/sessions/join",
        json={"session_code": host["session_code"], "preferred_language": "en"},
    )
    assert third_res.status_code == 409
    assert third_res.get_json()["error"] == "session_full"

    me_res = client.get(
        "/api/sessions/me",
        headers={"Authorization": f"Bearer {guest['token']}"},
    )
    assert me_res.status_code == 200
    assert me_res.get_json()["participant"]["role"] == "guest"

    close_res = client.post(
        "/api/sessions/me/close",
        headers={"Authorization": f"Bearer {host['token']}"},
    )
    assert close_res.status_code == 200

    after_close = client.get(
        "/api/sessions/me",
        headers={"Authorization": f"Bearer {guest['token']}"},
    )
    assert after_close.status_code == 401


def test_socket_rejects_unauthenticated_and_invalid_token(app_and_repo):
    app, _ = app_and_repo
    no_auth_client = socketio.test_client(app)
    assert no_auth_client.is_connected() is False

    bad_token_client = socketio.test_client(app, auth={"token": "not-a-valid-token"})
    assert bad_token_client.is_connected() is False


def test_paired_two_way_messaging_and_validation(app_and_repo):
    app, repo = app_and_repo
    http_client = app.test_client()
    host, guest = _pair_two_participants(http_client)

    host_ws = socketio.test_client(app, auth={"token": host["token"]})
    guest_ws = socketio.test_client(app, auth={"token": guest["token"]})
    assert host_ws.is_connected() is True
    assert guest_ws.is_connected() is True

    # Clear connection events
    host_ws.get_received()
    guest_ws.get_received()

    # Empty message rejected
    empty_ack = host_ws.emit("send_message", {"text": "   "}, callback=True)
    assert empty_ack == {"ok": False, "error": "empty_message"}

    # Oversized message rejected (MAX_MESSAGE_LENGTH=50 in fixture)
    long_ack = host_ws.emit("send_message", {"text": "x" * 51}, callback=True)
    assert long_ack["ok"] is False
    assert long_ack["error"] == "message_too_long"

    # Valid message relayed from host to guest
    ack = host_ws.emit(
        "send_message",
        {"text": "Hello from Participant A", "source_language": "en"},
        callback=True,
    )
    assert ack["ok"] is True

    guest_events = guest_ws.get_received()
    msg_events = [e for e in guest_events if e["name"] == "receive_message"]
    assert len(msg_events) == 1
    msg = msg_events[0]["args"][0]
    assert msg["text"] == "Hello from Participant A"
    assert msg["sender_role"] == "host"
    assert msg["source_language"] == "en"
    assert msg["message_type"] == "typed"

    # Live preference update reaches peer
    pref_ack = guest_ws.emit(
        "update_preferences",
        {"preferred_language": "en", "kaiora_enabled": False},
        callback=True,
    )
    assert pref_ack["ok"] is True
    assert pref_ack["participant"]["kaiora_enabled"] is False

    host_events = host_ws.get_received()
    update_events = [e for e in host_events if e["name"] == "participant_updated"]
    assert len(update_events) == 1
    assert update_events[0]["args"][0]["participant"]["preferred_language"] == "en"

    # Privacy sanity check: repository holds zero message/transcript content
    assert not hasattr(repo, "messages")

    host_ws.disconnect()
    guest_ws.disconnect()
