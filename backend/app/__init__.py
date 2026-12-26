"""Flask application factory and Socket.IO setup for Kaiora."""

from __future__ import annotations

import logging
from typing import Any

from flask import Flask, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO
from werkzeug.exceptions import HTTPException

from app.api.evaluation import evaluation_bp
from app.api.health import health_bp
from app.api.language import language_bp
from app.api.reverse import reverse_bp
from app.api.sessions import sessions_bp
from app.models.db import get_connection
from app.models.session_repository import SessionRepository
from app.services.asr import FasterWhisperService
from app.services.isl_videos import ISLVideoCatalog
from app.services.translation import TranslationService
from app.services.tts import PiperTTSService
from app.sockets.messaging import register_socket_handlers
from app.utils.config import load_config
from app.utils.rate_limiter import InMemoryRateLimiter

logger = logging.getLogger(__name__)

# Shared Socket.IO instance (initialized inside create_app).
# async_mode="threading" avoids heavy eventlet/gevent compatibility issues on Python 3.13.
socketio = SocketIO()


def _register_security_headers(app: Flask) -> None:
    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response


def _register_error_handlers(app: Flask) -> None:
    @app.errorhandler(400)
    def handle_bad_request(err: HTTPException):
        return (
            jsonify(
                {
                    "error": "bad_request",
                    "message": err.description or "Invalid request.",
                }
            ),
            400,
        )

    @app.errorhandler(404)
    def handle_not_found(_err: HTTPException):
        return (
            jsonify(
                {
                    "error": "not_found",
                    "message": "The requested endpoint does not exist.",
                }
            ),
            404,
        )

    @app.errorhandler(405)
    def handle_method_not_allowed(_err: HTTPException):
        return (
            jsonify(
                {
                    "error": "method_not_allowed",
                    "message": "HTTP method not allowed for this endpoint.",
                }
            ),
            405,
        )

    @app.errorhandler(Exception)
    def handle_unexpected_error(err: Exception):
        if isinstance(err, HTTPException):
            return (
                jsonify(
                    {
                        "error": err.name.lower().replace(" ", "_"),
                        "message": err.description,
                    }
                ),
                err.code or 500,
            )
        logger.exception("Unhandled server error: %s", err)
        return (
            jsonify(
                {
                    "error": "internal_server_error",
                    "message": "An unexpected internal error occurred.",
                }
            ),
            500,
        )


def create_app(
    config_override: dict[str, Any] | None = None,
    session_repository: Any | None = None,
    translation_service: TranslationService | None = None,
    tts_service: PiperTTSService | None = None,
    asr_service: FasterWhisperService | None = None,
    isl_video_catalog: ISLVideoCatalog | None = None,
) -> Flask:
    """Create and configure the Flask app and authenticated Socket.IO server."""
    config = load_config(override=config_override)

    app = Flask(__name__)
    app.config.update(config)

    if session_repository is None:
        session_repository = SessionRepository(lambda: get_connection(app.config))
    app.extensions["session_repo"] = session_repository
    app.extensions["rate_limiter"] = InMemoryRateLimiter()
    app.extensions["translation_service"] = translation_service or TranslationService()
    app.extensions["tts_service"] = tts_service or PiperTTSService()
    app.extensions["asr_service"] = asr_service or FasterWhisperService()
    app.extensions["isl_video_catalog"] = isl_video_catalog or ISLVideoCatalog()

    # Restrict CORS strictly to configured explicit origins
    CORS(
        app,
        resources={
            r"/api/*": {
                "origins": app.config["ALLOWED_ORIGINS"],
                "methods": ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                "allow_headers": ["Content-Type", "Authorization"],
            }
        },
        supports_credentials=False,
    )

    app.register_blueprint(health_bp, url_prefix="/api")
    app.register_blueprint(sessions_bp, url_prefix="/api/sessions")
    app.register_blueprint(language_bp, url_prefix="/api/language")
    app.register_blueprint(reverse_bp, url_prefix="/api/reverse")
    app.register_blueprint(evaluation_bp, url_prefix="/api/evaluation")

    socketio.init_app(
        app,
        cors_allowed_origins=app.config["ALLOWED_ORIGINS"],
        async_mode="threading",
        logger=False,
        engineio_logger=False,
    )
    app.extensions["active_connections"] = register_socket_handlers(
        socketio, session_repository
    )

    _register_security_headers(app)
    _register_error_handlers(app)

    return app
