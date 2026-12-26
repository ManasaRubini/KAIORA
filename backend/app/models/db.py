"""PyMySQL connection helpers driven by validated Kaiora config."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import pymysql
from pymysql.cursors import DictCursor


def _require_db_password(config: dict[str, Any]) -> str:
    password = str(config.get("DB_PASSWORD", ""))
    if not password or password.startswith("CHANGE_ME"):
        raise ValueError(
            "DB_PASSWORD is missing or uses a placeholder. Update C:\\Projects\\Kaiora\\.env."
        )
    return password


def get_connection(config: dict[str, Any]) -> pymysql.connections.Connection:
    """Open a new MySQL connection using DictCursor and explicit UTF-8mb4."""
    password = _require_db_password(config)
    return pymysql.connect(
        host=config["DB_HOST"],
        port=int(config["DB_PORT"]),
        user=config["DB_USER"],
        password=password,
        database=config["DB_NAME"],
        charset="utf8mb4",
        cursorclass=DictCursor,
        autocommit=False,
        connect_timeout=5,
        read_timeout=10,
        write_timeout=10,
    )


@contextmanager
def db_session(config: dict[str, Any]) -> Iterator[pymysql.connections.Connection]:
    """Yield a transactional MySQL connection and close it reliably."""
    conn = get_connection(config)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def check_db_connection(config: dict[str, Any]) -> bool:
    """Return True if MySQL responds to a lightweight SELECT 1 ping."""
    conn = get_connection(config)
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT 1 AS ok")
            row = cursor.fetchone()
            return bool(row and row.get("ok") == 1)
    finally:
        conn.close()
