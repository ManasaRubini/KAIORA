import React, { useState } from "react";

const SESSION_LABELS = {
  connected: "Connected",
  connecting: "Connecting",
  disconnected: "Disconnected",
};

export function PrivacyControlCenter({
  hasSession,
  connectionState,
  kaioraEnabled,
  onToggleEnabled,
  onClearMessages,
  onEndSession,
  messageCount,
  busy,
}) {
  const [expanded, setExpanded] = useState(false);
  const [statusNote, setStatusNote] = useState("");

  const handleClear = () => {
    onClearMessages();
    setStatusNote("Temporary messages cleared from this window.");
    setTimeout(() => setStatusNote(""), 2500);
  };

  const sessionStatusText = hasSession
    ? SESSION_LABELS[connectionState] || "Disconnected"
    : "Inactive";

  return (
    <section className="privacy-banner" aria-label="Privacy Control Center">
      <div className="privacy-row">
        <div className="sensor-pills">
          <span className="pill pill-off" title="Camera is not requested in Phase 1">
            Cam: Disabled
          </span>
          <span className="pill pill-off" title="Microphone is not requested in Phase 1">
            Mic: Disabled
          </span>
          <span className="pill pill-safe" title="Transcripts are not persisted by default">
            Storage: Off
          </span>
        </div>
        <div className="privacy-actions">
          {hasSession && (
            <button
              type="button"
              className={`toggle-btn ${kaioraEnabled ? "toggle-on" : "toggle-off"}`}
              onClick={() => onToggleEnabled(!kaioraEnabled)}
              aria-pressed={kaioraEnabled}
              aria-label={kaioraEnabled ? "Pause Kaiora processing" : "Resume Kaiora processing"}
            >
              {kaioraEnabled ? "Kaiora: ON" : "Kaiora: PAUSED"}
            </button>
          )}
          <button
            type="button"
            className="btn-link privacy-toggle"
            onClick={() => setExpanded((prev) => !prev)}
            aria-expanded={expanded}
            aria-controls="privacy-details-panel"
          >
            {expanded ? "Hide Privacy ▲" : "Privacy ▼"}
          </button>
        </div>
      </div>

      {expanded && (
        <div id="privacy-details-panel" className="privacy-panel">
          <dl className="privacy-grid">
            <dt>Camera</dt>
            <dd>Disabled (not requested in Phase 1)</dd>
            <dt>Microphone</dt>
            <dd>Disabled (not requested in Phase 1)</dd>
            <dt>AI Processing</dt>
            <dd>Inactive (Phase 1 text-only)</dd>
            <dt>Session</dt>
            <dd>{sessionStatusText}</dd>
            <dt>Transcript Storage</dt>
            <dd>Disabled by default</dd>
            <dt>Data Sharing</dt>
            <dd>User-controlled (paired peer only)</dd>
            <dt>Permissions</dt>
            <dd>Chrome storage + loopback 127.0.0.1:5000 only</dd>
          </dl>

          <div className="privacy-controls">
            <button
              type="button"
              className="btn btn-secondary btn-small"
              onClick={handleClear}
              disabled={messageCount === 0}
            >
              Clear Temporary Data ({messageCount})
            </button>
            {hasSession && (
              <button
                type="button"
                className="btn btn-danger-outline btn-small"
                onClick={onEndSession}
                disabled={busy}
              >
                End Session
              </button>
            )}
          </div>
          {statusNote && (
            <p className="privacy-feedback" role="status" aria-live="polite">
              {statusNote}
            </p>
          )}
          <p className="privacy-note">
            Localhost HTTP/WS is for development only and does not provide TLS (HTTPS/WSS)
            guarantees. Academic prototype — not a replacement for human ISL interpreters.
          </p>
        </div>
      )}
    </section>
  );
}
