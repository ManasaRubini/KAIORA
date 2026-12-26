"""Apply SQL migrations in backend/database/migrations/ using .env settings."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly: python database/apply_migrations.py
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models.db import get_connection
from app.utils.config import load_config

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def _split_sql_statements(sql_text: str) -> list[str]:
    """Split SQL file into individual statements while stripping comment lines."""
    lines = []
    for line in sql_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        lines.append(line)
    cleaned = "\n".join(lines)
    return [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]


def main() -> None:
    config = load_config()
    migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    if not migration_files:
        print("No migration files found.")
        return

    print(
        f"Applying {len(migration_files)} migration(s) to "
        f"{config['DB_HOST']}:{config['DB_PORT']}/{config['DB_NAME']} ..."
    )
    conn = get_connection(config)
    try:
        with conn.cursor() as cursor:
            for sql_file in migration_files:
                statements = _split_sql_statements(sql_file.read_text(encoding="utf-8"))
                for statement in statements:
                    cursor.execute(statement)
                print(f"  Applied: {sql_file.name} ({len(statements)} statements)")
        conn.commit()
        print("Migrations completed successfully.")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
