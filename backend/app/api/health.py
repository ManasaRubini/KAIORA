"""Health check REST endpoint for verifying backend readiness."""

from __future__ import annotations

from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify

health_bp = Blueprint("health", __name__)


@health_bp.get("/health")
def get_health():
    """Return service status and non-sensitive privacy configuration flags."""
    return jsonify(
        {
            "status": "ok",
            "service": "kaiora-backend",
            "version": current_app.config["APP_VERSION"],
            "environment": current_app.config["FLASK_ENV"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "privacy": {
                "store_transcripts": current_app.config["STORE_TRANSCRIPTS"],
                "store_raw_media": current_app.config["STORE_RAW_MEDIA"],
            },
        }
    ), 200
