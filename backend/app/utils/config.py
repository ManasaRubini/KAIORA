"""Environment-driven configuration loader for the Kaiora backend."""

from __future__ import annotations

import logging
import os
import secrets
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Project root: C:\Projects\Kaiora
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

PLACEHOLDER_PREFIX = "CHANGE_ME"


def _parse_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    normalized = raw.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def _parse_port(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        port = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer value for {name}: {raw!r}") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"Port {name} must be between 1 and 65535, got {port}")
    return port


def _parse_positive_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer value for {name}: {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def _parse_origins(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    if not origins:
        raise ValueError(f"{name} must contain at least one origin if specified")
    if "*" in origins:
        raise ValueError(
            f"Wildcard '*' is not allowed in {name}; specify explicit origins."
        )
    return origins


def load_config(override: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load and validate configuration from environment variables and `.env`.

    Explicit OS environment variables always take precedence over `.env`, and
    `override` (used by tests) takes highest precedence.
    """
    if DEFAULT_ENV_PATH.exists():
        load_dotenv(dotenv_path=DEFAULT_ENV_PATH, override=False)

    env = (override or {}).get("FLASK_ENV") or os.getenv("FLASK_ENV", "development").strip().lower()
    if env not in {"development", "testing", "production"}:
        raise ValueError(
            f"FLASK_ENV must be 'development', 'testing', or 'production', got {env!r}"
        )

    raw_secret = (override or {}).get("SECRET_KEY")
    if raw_secret is None:
        raw_secret = os.getenv("SECRET_KEY", "").strip()

    is_placeholder = not raw_secret or raw_secret.startswith(PLACEHOLDER_PREFIX)
    if is_placeholder:
        if env == "production":
            raise ValueError(
                "SECRET_KEY must be set to a strong non-placeholder value in production."
            )
        # Ephemeral random secret for local development / testing only.
        raw_secret = secrets.token_hex(32)
        if env == "development":
            logger.warning(
                "SECRET_KEY is missing or uses a placeholder; generated an ephemeral "
                "development key. Set SECRET_KEY in .env for persistent local sessions."
            )

    default_origins = ["http://127.0.0.1:5173", "http://localhost:5173"]

    config: dict[str, Any] = {
        "APP_VERSION": "0.1.0",
        "FLASK_ENV": env,
        "DEBUG": env == "development",
        "TESTING": env == "testing",
        "FLASK_HOST": os.getenv("FLASK_HOST", "127.0.0.1").strip() or "127.0.0.1",
        "FLASK_PORT": _parse_port("FLASK_PORT", 5000),
        "SECRET_KEY": raw_secret,
        "ALLOWED_ORIGINS": _parse_origins("ALLOWED_ORIGINS", default_origins),
        # Privacy defaults — disabled unless explicitly consented & changed later
        "STORE_TRANSCRIPTS": _parse_bool("STORE_TRANSCRIPTS", False),
        "STORE_RAW_MEDIA": _parse_bool("STORE_RAW_MEDIA", False),
        # Communication limits
        "SESSION_TOKEN_TTL_MINUTES": _parse_positive_int("SESSION_TOKEN_TTL_MINUTES", 120),
        "MAX_MESSAGE_LENGTH": _parse_positive_int("MAX_MESSAGE_LENGTH", 1000),
        # Basic rate limiting (in-memory sliding window)
        "RATE_LIMIT_WINDOW_SECONDS": _parse_positive_int("RATE_LIMIT_WINDOW_SECONDS", 60),
        "RATE_LIMIT_CREATE_SESSION": _parse_positive_int("RATE_LIMIT_CREATE_SESSION", 10),
        "RATE_LIMIT_JOIN_SESSION": _parse_positive_int("RATE_LIMIT_JOIN_SESSION", 15),
        # MySQL Community Edition (used starting Task 1.3)
        "DB_HOST": os.getenv("DB_HOST", "127.0.0.1").strip() or "127.0.0.1",
        "DB_PORT": _parse_port("DB_PORT", 3306),
        "DB_NAME": os.getenv("DB_NAME", "kaiora_dev").strip() or "kaiora_dev",
        "DB_USER": os.getenv("DB_USER", "kaiora_app").strip() or "kaiora_app",
        "DB_PASSWORD": os.getenv("DB_PASSWORD", ""),
    }

    if override:
        config.update(override)

    # Re-validate key invariants after overrides
    if config["FLASK_ENV"] == "production":
        secret = str(config.get("SECRET_KEY", "")).strip()
        if not secret or secret.startswith(PLACEHOLDER_PREFIX):
            raise ValueError(
                "SECRET_KEY must be set to a strong non-placeholder value in production."
            )
        db_password = str(config.get("DB_PASSWORD", "")).strip()
        if not db_password or db_password.startswith(PLACEHOLDER_PREFIX):
            raise ValueError(
                "DB_PASSWORD must be set to a non-placeholder value in production."
            )
    if "*" in config["ALLOWED_ORIGINS"]:
        raise ValueError("Wildcard '*' is not allowed in ALLOWED_ORIGINS.")

    return config
