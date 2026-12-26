"""Tests for Task 1.7: rate limiting, strict code validation, dedup & cross-session isolation."""

from __future__ import annotations

import pytest

from app import create_app, socketio
from app.models.session_repository import InvalidSessionInputError, normalize_session_code
from tests.test_messaging import InMemorySessionRepository


@pytest.fixture()
def secured_app():
    repo = InMemorySessionRepository()
    app = create_app(
        config_override={
            "FLASK_ENV": "testing",
            "TESTING": True,
            "DEBUG": False,
            "ALLOWED_ORIGINS": ["http://localhost:5173"],
            "RATE_LIMIT_WINDOW_SECONDS": 60,
            "RATE_LIMIT_CREATE_SESSION": 3,
            "RATE_LIMIT_JOIN_SESSION": 2,
        },
        session_repository=repo,
    )
    return app, repo


@pytest.mark.parametrize(
    "bad_code",
    ["", "   ", "INVALID", "KAI-1234", "KAI-0000", "KAI-OOOO", "KAI-AB", "KAI-ABCDE"],
)
def test_strict_pairing_code_rejects_malformed_codes(bad_code):
    with pytest.raises(InvalidSessionInputError):
        normalize_session_code(bad_code)


def test_rate_limiting_create_and_join_endpoints(secured_app):
    app, _ = secured_app
    client = app.test_client()

    for _ in range(3):
        assert client.post("/api/sessions", json={"preferred_language": "en"}).status_code == 201

    blocked = client.post("/api/sessions", json={"preferred_language": "en"})
    assert blocked.status_code == 429
    assert blocked.get_json()["error"] == "rate_limited"
    assert int(blocked.headers["Retry-After"]) >= 1

    # Join endpoint enforces its own separate limit (2 allowed)
    assert client.post("/api/sessions/join", json={"session_code": "KAI-ZZZZ"}).status_code == 404
    assert client.post("/api/sessions/join", json={"session_code": "KAI-ZZZZ"}).status_code == 404
    join_blocked = client.post("/api/sessions/join", json={"session_code": "KAI-ZZZZ"})
    assert join_blocked.status_code == 429


def test_duplicate_message_id_suppressed_and_metadata_populated(secured_app):
    app, _ = secured_app
    client = app.test_client()

    host = client.post("/api/sessions", json={"preferred_language": "en"}).get_json()
    guest = client.post(
        "/api/sessions/join",
        json={"session_code": host["session_code"], "preferred_language": "ta"},
    ).get_json()

    host_ws = socketio.test_client(app, auth={"token": host["token"]})
    # Sent before peer connects -> delivery_status == "sent", target_language == None
    solo_ack = host_ws.emit(
        "send_message",
        {"text": "Waiting message", "client_message_id": "msg-solo-1"},
        callback=True,
    )
    assert solo_ack["ok"] is True
    assert solo_ack["delivery_status"] == "sent"
    host_events = host_ws.get_received()
    solo_msg = [e for e in host_events if e["name"] == "receive_message"][0]["args"][0]
    assert solo_msg["target_language"] is None
    assert solo_msg["confirmation_status"] == "confirmed"

    # Connect guest -> delivery_status == "delivered", target_language == "ta"
    guest_ws = socketio.test_client(app, auth={"token": guest["token"]})
    host_ws.get_received()
    guest_ws.get_received()

    first_ack = host_ws.emit(
        "send_message",
        {"text": "Hello peer", "client_message_id": "msg-dup-1"},
        callback=True,
    )
    assert first_ack["ok"] is True
    assert first_ack["delivery_status"] == "delivered"

    dup_ack = host_ws.emit(
        "send_message",
        {"text": "Hello peer", "client_message_id": "msg-dup-1"},
        callback=True,
    )
    assert dup_ack == {"ok": False, "error": "duplicate_message"}

    guest_msgs = [
        e["args"][0] for e in guest_ws.get_received() if e["name"] == "receive_message"
    ]
    assert len(guest_msgs) == 1
    assert guest_msgs[0]["client_message_id"] == "msg-dup-1"
    assert guest_msgs[0]["target_language"] == "ta"
    assert guest_msgs[0]["delivery_status"] == "delivered"

    host_ws.disconnect()
    guest_ws.disconnect()


def test_cross_session_message_isolation(secured_app):
    app, _ = secured_app
    client = app.test_client()

    host_a = client.post("/api/sessions", json={"preferred_language": "en"}).get_json()
    host_b = client.post("/api/sessions", json={"preferred_language": "ta"}).get_json()

    ws_a = socketio.test_client(app, auth={"token": host_a["token"]})
    ws_b = socketio.test_client(app, auth={"token": host_b["token"]})
    ws_a.get_received()
    ws_b.get_received()

    ack = ws_a.emit(
        "send_message",
        {"text": "Secret to session A", "client_message_id": "iso-1"},
        callback=True,
    )
    assert ack["ok"] is True

    # Session B must receive zero messages from Session A
    b_msgs = [e for e in ws_b.get_received() if e["name"] == "receive_message"]
    assert b_msgs == []

    ws_a.disconnect()
    ws_b.disconnect()
