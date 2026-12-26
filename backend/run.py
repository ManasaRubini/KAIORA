"""Local development entry point for the Kaiora backend (REST + Socket.IO)."""

from __future__ import annotations

import logging

from app import create_app, socketio


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    app = create_app()
    host = app.config["FLASK_HOST"]
    port = app.config["FLASK_PORT"]
    debug = app.config["DEBUG"]

    logging.getLogger(__name__).info(
        "Starting Kaiora backend (REST + WebSocket) on http://%s:%s (env=%s)",
        host,
        port,
        app.config["FLASK_ENV"],
    )
    socketio.run(
        app,
        host=host,
        port=port,
        debug=debug,
        allow_unsafe_werkzeug=True,
    )


if __name__ == "__main__":
    main()
