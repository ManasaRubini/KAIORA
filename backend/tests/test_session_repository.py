"""Unit tests for Kaiora minimal session repository and DB config guards."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from app.models.session_repository import (
    InvalidSessionInputError,
    SessionClosedError,
    SessionExpiredError,
    SessionFullError,
    SessionNotFoundError,
    SessionRepository,
    generate_session_code,
    hash_token,
    validate_language,
)
from app.utils.config import load_config


class FakeCursor:
    """Minimal in-memory cursor double for verifying SQL contracts without MySQL."""

    def __init__(self, responses: list[Any] | None = None) -> None:
        self.executed: list[tuple[str, tuple[Any, ...]]] = []
        self._responses = list(responses or [])
        self.rowcount = 1

    def __enter__(self) -> "FakeCursor":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        self.executed.append((sql, params))

    def fetchone(self) -> Any:
        if self._responses:
            return self._responses.pop(0)
        return None


class FakeConnection:
    def __init__(self, cursor: FakeCursor) -> None:
        self._cursor = cursor
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def cursor(self) -> FakeCursor:
        return self._cursor

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        self.closed = True


def test_validate_language():
    assert validate_language("en") == "en"
    assert validate_language(" TA ") == "ta"
    with pytest.raises(InvalidSessionInputError):
        validate_language("fr")


def test_generate_session_code_format():
    code = generate_session_code()
    assert code.startswith("KAI-")
    assert len(code) == 8


def test_create_session_stores_only_hashed_token():
    cursor = FakeCursor()
    conn = FakeConnection(cursor)
    repo = SessionRepository(lambda: conn)

    result = repo.create_session(preferred_language="ta", ttl_minutes=60)

    assert conn.committed is True
    assert conn.closed is True
    assert result["participant"]["role"] == "host"
    assert result["participant"]["preferred_language"] == "ta"
    raw_token = result["token"]
    expected_hash = hash_token(raw_token)

    participant_insert = cursor.executed[1]
    params = participant_insert[1]
    assert raw_token not in params
    assert expected_hash in params


def test_join_missing_session_raises_not_found():
    cursor = FakeCursor(responses=[None])
    conn = FakeConnection(cursor)
    repo = SessionRepository(lambda: conn)

    with pytest.raises(SessionNotFoundError):
        repo.join_session("KAI-ZZZZ", "en")
    assert conn.rolled_back is True
    assert conn.closed is True


def test_join_closed_session_raises_closed():
    future = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1)
    cursor = FakeCursor(
        responses=[
            {"id": "s1", "session_code": "KAI-TEST", "status": "closed", "expires_at": future}
        ]
    )
    conn = FakeConnection(cursor)
    repo = SessionRepository(lambda: conn)

    with pytest.raises(SessionClosedError):
        repo.join_session("KAI-TEST", "en")
    assert conn.rolled_back is True


def test_join_expired_session_marks_expired_and_raises():
    past = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=1)
    cursor = FakeCursor(
        responses=[
            {"id": "s1", "session_code": "KAI-EXPR", "status": "active", "expires_at": past}
        ]
    )
    conn = FakeConnection(cursor)
    repo = SessionRepository(lambda: conn)

    with pytest.raises(SessionExpiredError):
        repo.join_session("KAI-EXPR", "ta")
    assert conn.committed is True
    assert "status = 'expired'" in cursor.executed[1][0]


def test_join_full_session_raises_full():
    future = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1)
    cursor = FakeCursor(
        responses=[
            {"id": "s1", "session_code": "KAI-FULL", "status": "active", "expires_at": future},
            {"guest_count": 1},
        ]
    )
    conn = FakeConnection(cursor)
    repo = SessionRepository(lambda: conn)

    with pytest.raises(SessionFullError):
        repo.join_session("KAI-FULL", "en")
    assert conn.rolled_back is True


def test_authenticate_token_rejects_unknown_token():
    cursor = FakeCursor(responses=[None])
    conn = FakeConnection(cursor)
    repo = SessionRepository(lambda: conn)

    assert repo.authenticate_token("unknown-token") is None


def test_update_preferences_rejects_invalid_enabled_flag():
    cursor = FakeCursor()
    conn = FakeConnection(cursor)
    repo = SessionRepository(lambda: conn)

    with pytest.raises(InvalidSessionInputError):
        repo.update_participant_preferences("p1", kaiora_enabled="yes")  # type: ignore[arg-type]


def test_production_config_rejects_placeholder_db_password():
    with pytest.raises(ValueError, match="DB_PASSWORD"):
        load_config(
            override={
                "FLASK_ENV": "production",
                "SECRET_KEY": "a" * 64,
                "DB_PASSWORD": "CHANGE_ME_LOCAL_DB_PASSWORD",
            }
        )
