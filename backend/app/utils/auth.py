"""HTTP bearer token extraction helpers."""

from __future__ import annotations

from typing import Mapping


def extract_bearer_token(headers: Mapping[str, str]) -> str | None:
    """Extract token from an 'Authorization: Bearer <token>' header."""
    auth_header = headers.get("Authorization", "").strip()
    if not auth_header:
        return None
    parts = auth_header.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None
