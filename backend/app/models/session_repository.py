"""Repository for minimal, privacy-preserving session and participant metadata.

Stores NO chat transcripts, audio, or video. Plaintext session tokens are
generated with CSPRNG and returned once; only SHA-256 token hashes are persisted.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import pymysql

SUPPORTED_LANGUAGES = frozenset({"en", "ta"})
# Excludes ambiguous characters (0, O, 1, I) for human-friendly pairing codes
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
SESSION_CODE_PATTERN = re.compile(r"^KAI-[ABCDEFGHJKLMNPQRSTUVWXYZ23456789]{4}$")


class SessionError(Exception):
    """Base domain error for session repository operations."""


class InvalidSessionInputError(SessionError):
    """Raised when caller supplies an invalid language, code, or update."""


class SessionNotFoundError(SessionError):
    """Raised when a session code or ID cannot be found."""


class SessionClosedError(SessionError):
    """Raised when attempting to join or use a closed session."""


class SessionExpiredError(SessionError):
    """Raised when attempting to join or use an expired session."""


class SessionFullError(SessionError):
    """Raised when a second participant tries to join a two-person session."""


def validate_language(language: str) -> str:
    """Validate supported UI/communication language ('en' or 'ta')."""
    if not isinstance(language, str):
        raise InvalidSessionInputError("Language must be a string ('en' or 'ta').")
    normalized = language.strip().lower()
    if normalized not in SUPPORTED_LANGUAGES:
        raise InvalidSessionInputError(
            f"Unsupported language {language!r}. Allowed values: 'en', 'ta'."
        )
    return normalized


def normalize_session_code(code: str) -> str:
    """Normalize and strictly validate pairing code format ('KAI-XXXX')."""
    if not isinstance(code, str) or not code.strip():
        raise InvalidSessionInputError("Session code is required.")
    normalized = code.strip().upper()
    if not SESSION_CODE_PATTERN.fullmatch(normalized):
        raise InvalidSessionInputError(
            "Invalid pairing code format. Expected format: KAI-XXXX (no 0, O, 1, or I)."
        )
    return normalized


def generate_session_code() -> str:
    """Generate a pairing code like 'KAI-7X2M'."""
    suffix = "".join(secrets.choice(CODE_ALPHABET) for _ in range(4))
    return f"KAI-{suffix}"


def generate_participant_token() -> str:
    """Generate a cryptographically strong URL-safe auth token."""
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    """Compute SHA-256 hex digest of a session token for database storage."""
    if not isinstance(token, str) or not token.strip():
        raise InvalidSessionInputError("Authentication token cannot be empty.")
    return hashlib.sha256(token.strip().encode("utf-8")).hexdigest()


def _utc_now_naive() -> datetime:
    """Return current UTC datetime without tzinfo to match MySQL DATETIME(6)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class SessionRepository:
    """Parameterized MySQL data access for paired communication sessions."""

    def __init__(self, connection_factory: Callable[[], Any]) -> None:
        self._connection_factory = connection_factory

    def create_session(
        self,
        preferred_language: str = "en",
        ttl_minutes: int = 120,
    ) -> dict[str, Any]:
        """Create a new active session with a host participant."""
        lang = validate_language(preferred_language)
        if ttl_minutes <= 0:
            raise InvalidSessionInputError("ttl_minutes must be a positive integer.")

        session_id = str(uuid.uuid4())
        participant_id = str(uuid.uuid4())
        raw_token = generate_participant_token()
        token_digest = hash_token(raw_token)
        now = _utc_now_naive()
        expires_at = now + timedelta(minutes=ttl_minutes)

        conn = self._connection_factory()
        try:
            with conn.cursor() as cursor:
                session_code = self._insert_unique_session(
                    cursor=cursor,
                    session_id=session_id,
                    created_at=now,
                    expires_at=expires_at,
                )
                cursor.execute(
                    """
                    INSERT INTO session_participants
                        (id, session_id, role, display_label, preferred_language,
                         kaiora_enabled, token_hash, joined_at, last_seen_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        participant_id,
                        session_id,
                        "host",
                        "Participant A",
                        lang,
                        1,
                        token_digest,
                        now,
                        now,
                    ),
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        return {
            "session_id": session_id,
            "session_code": session_code,
            "status": "active",
            "expires_at": expires_at.replace(tzinfo=timezone.utc).isoformat(),
            "participant": {
                "id": participant_id,
                "role": "host",
                "display_label": "Participant A",
                "preferred_language": lang,
                "kaiora_enabled": True,
            },
            "token": raw_token,
        }

    def _insert_unique_session(
        self,
        cursor: Any,
        session_id: str,
        created_at: datetime,
        expires_at: datetime,
        max_attempts: int = 5,
    ) -> str:
        for _ in range(max_attempts):
            candidate = generate_session_code()
            try:
                cursor.execute(
                    """
                    INSERT INTO communication_sessions
                        (id, session_code, status, created_at, expires_at)
                    VALUES (%s, %s, 'active', %s, %s)
                    """,
                    (session_id, candidate, created_at, expires_at),
                )
                return candidate
            except pymysql.IntegrityError:
                continue
        raise SessionError("Unable to generate a unique session code. Please retry.")

    def join_session(
        self,
        session_code: str,
        preferred_language: str = "en",
    ) -> dict[str, Any]:
        """Join an existing active session as the second (guest) participant."""
        code = normalize_session_code(session_code)
        lang = validate_language(preferred_language)
        now = _utc_now_naive()

        conn = self._connection_factory()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT id, session_code, status, expires_at
                    FROM communication_sessions
                    WHERE session_code = %s
                    FOR UPDATE
                    """,
                    (code,),
                )
                session = cursor.fetchone()
                if not session:
                    raise SessionNotFoundError("No session found for that code.")
                if session["status"] == "closed":
                    raise SessionClosedError("This session has already been closed.")
                if session["status"] == "expired" or session["expires_at"] <= now:
                    cursor.execute(
                        "UPDATE communication_sessions SET status = 'expired' WHERE id = %s",
                        (session["id"],),
                    )
                    conn.commit()
                    raise SessionExpiredError("This session has expired.")

                cursor.execute(
                    """
                    SELECT COUNT(*) AS guest_count
                    FROM session_participants
                    WHERE session_id = %s AND role = 'guest'
                    """,
                    (session["id"],),
                )
                guest_row = cursor.fetchone()
                if guest_row and guest_row["guest_count"] > 0:
                    raise SessionFullError("This session already has two participants.")

                participant_id = str(uuid.uuid4())
                raw_token = generate_participant_token()
                token_digest = hash_token(raw_token)

                try:
                    cursor.execute(
                        """
                        INSERT INTO session_participants
                            (id, session_id, role, display_label, preferred_language,
                             kaiora_enabled, token_hash, joined_at, last_seen_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            participant_id,
                            session["id"],
                            "guest",
                            "Participant B",
                            lang,
                            1,
                            token_digest,
                            now,
                            now,
                        ),
                    )
                except pymysql.IntegrityError as exc:
                    raise SessionFullError(
                        "This session already has two participants."
                    ) from exc

            conn.commit()
        except (SessionNotFoundError, SessionClosedError, SessionFullError):
            conn.rollback()
            raise
        except SessionExpiredError:
            raise
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        return {
            "session_id": session["id"],
            "session_code": session["session_code"],
            "status": "active",
            "expires_at": session["expires_at"].replace(tzinfo=timezone.utc).isoformat(),
            "participant": {
                "id": participant_id,
                "role": "guest",
                "display_label": "Participant B",
                "preferred_language": lang,
                "kaiora_enabled": True,
            },
            "token": raw_token,
        }

    def authenticate_token(self, token: str) -> dict[str, Any] | None:
        """Resolve a participant token to an active, non-expired session context."""
        token_digest = hash_token(token)
        now = _utc_now_naive()

        conn = self._connection_factory()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        p.id AS participant_id,
                        p.session_id,
                        p.role,
                        p.display_label,
                        p.preferred_language,
                        p.kaiora_enabled,
                        s.session_code,
                        s.status AS session_status,
                        s.expires_at
                    FROM session_participants p
                    INNER JOIN communication_sessions s ON s.id = p.session_id
                    WHERE p.token_hash = %s
                    """,
                    (token_digest,),
                )
                row = cursor.fetchone()
                if not row:
                    return None
                if row["session_status"] != "active" or row["expires_at"] <= now:
                    return None

                cursor.execute(
                    "UPDATE session_participants SET last_seen_at = %s WHERE id = %s",
                    (now, row["participant_id"]),
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        return {
            "session_id": row["session_id"],
            "session_code": row["session_code"],
            "participant": {
                "id": row["participant_id"],
                "role": row["role"],
                "display_label": row["display_label"],
                "preferred_language": row["preferred_language"],
                "kaiora_enabled": bool(row["kaiora_enabled"]),
            },
        }

    def update_participant_preferences(
        self,
        participant_id: str,
        preferred_language: str | None = None,
        kaiora_enabled: bool | None = None,
    ) -> dict[str, Any]:
        """Update language preference and/or Kaiora enabled toggle."""
        updates: list[str] = []
        params: list[Any] = []

        if preferred_language is not None:
            updates.append("preferred_language = %s")
            params.append(validate_language(preferred_language))

        if kaiora_enabled is not None:
            if not isinstance(kaiora_enabled, bool):
                raise InvalidSessionInputError("kaiora_enabled must be a boolean.")
            updates.append("kaiora_enabled = %s")
            params.append(1 if kaiora_enabled else 0)

        if not updates:
            raise InvalidSessionInputError("No preference fields provided to update.")

        updates.append("last_seen_at = %s")
        params.append(_utc_now_naive())
        params.append(participant_id)

        conn = self._connection_factory()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    f"UPDATE session_participants SET {', '.join(updates)} WHERE id = %s",
                    tuple(params),
                )
                cursor.execute(
                    """
                    SELECT id, role, display_label, preferred_language, kaiora_enabled
                    FROM session_participants
                    WHERE id = %s
                    """,
                    (participant_id,),
                )
                row = cursor.fetchone()
                if not row:
                    raise SessionNotFoundError("Participant not found.")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        return {
            "id": row["id"],
            "role": row["role"],
            "display_label": row["display_label"],
            "preferred_language": row["preferred_language"],
            "kaiora_enabled": bool(row["kaiora_enabled"]),
        }

    def close_session(self, session_id: str) -> None:
        """Close an active session explicitly."""
        now = _utc_now_naive()
        conn = self._connection_factory()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE communication_sessions
                    SET status = 'closed', closed_at = %s
                    WHERE id = %s AND status = 'active'
                    """,
                    (now, session_id),
                )
                if cursor.rowcount == 0:
                    raise SessionNotFoundError("Active session not found.")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
