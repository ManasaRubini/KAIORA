import React from "react";

export function PrivacyBanner({ kaioraEnabled, onToggleEnabled, hasSession }) {
  return (
    <section className="privacy-banner" aria-label="Privacy and sensor status">
      <div className="privacy-row">
        <div className="sensor-pills">
          <span className="pill pill-off" title="Camera is not accessed in Phase 1">
            Cam: Off
          </span>
          <span className="pill pill-off" title="Microphone is not accessed in Phase 1">
            Mic: Off
          </span>
          <span className="pill pill-safe" title="Messages are relayed in memory only">
            No Transcript Storage
          </span>
        </div>
        {hasSession && (
          <button
            type="button"
            className={`toggle-btn ${kaioraEnabled ? "toggle-on" : "toggle-off"}`}
            onClick={() => onToggleEnabled(!kaioraEnabled)}
            aria-pressed={kaioraEnabled}
          >
            {kaioraEnabled ? "Kaiora: ON" : "Kaiora: OFF"}
          </button>
        )}
      </div>
      <p className="privacy-note">
        Academic research prototype — local processing first. Not a replacement for
        qualified human ISL interpreters.
      </p>
    </section>
  );
}
