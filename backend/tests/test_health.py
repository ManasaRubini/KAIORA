"""Unit tests for Kaiora backend core, config validation, and health endpoint."""

from __future__ import annotations

import pytest

from app import create_app
from app.utils.config import load_config


@pytest.fixture()
def client():
    app = create_app(
        config_override={
            "FLASK_ENV": "testing",
            "TESTING": True,
            "DEBUG": False,
            "ALLOWED_ORIGINS": ["http://localhost:5173"],
            "STORE_TRANSCRIPTS": False,
            "STORE_RAW_MEDIA": False,
        }
    )
    return app.test_client()


def test_health_endpoint_ok(client):
    response = client.get("/api/health")
    assert response.status_code == 200

    data = response.get_json()
    assert data["status"] == "ok"
    assert data["service"] == "kaiora-backend"
    assert data["version"] == "0.1.0"
    assert data["environment"] == "testing"
    assert "timestamp" in data
    assert data["privacy"] == {
        "store_transcripts": False,
        "store_raw_media": False,
    }

    # Verify baseline security headers
    assert response.headers.get("X-Content-Type-Options") == "nosniff"
    assert response.headers.get("X-Frame-Options") == "DENY"
    assert response.headers.get("Referrer-Policy") == "no-referrer"


def test_unknown_route_returns_json_404(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    data = response.get_json()
    assert data["error"] == "not_found"


def test_disallowed_method_returns_json_405(client):
    response = client.post("/api/health")
    assert response.status_code == 405
    data = response.get_json()
    assert data["error"] == "method_not_allowed"


def test_cors_allows_configured_origin_only(client):
    allowed = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert allowed.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"

    blocked = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert blocked.headers.get("Access-Control-Allow-Origin") is None


def test_production_rejects_placeholder_secret_key():
    with pytest.raises(ValueError, match="SECRET_KEY"):
        load_config(
            override={
                "FLASK_ENV": "production",
                "SECRET_KEY": "CHANGE_ME_GENERATE_RANDOM_HEX_SECRET",
            }
        )


def test_invalid_port_raises_value_error(monkeypatch):
    monkeypatch.setenv("FLASK_PORT", "not-a-port")
    with pytest.raises(ValueError, match="FLASK_PORT"):
        load_config(override={"FLASK_ENV": "testing"})


def test_wildcard_cors_rejected(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "*")
    with pytest.raises(ValueError, match="Wildcard"):
        load_config(override={"FLASK_ENV": "testing"})
