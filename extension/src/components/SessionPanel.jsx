import React, { useState } from "react";
import { SUPPORTED_LANGUAGES } from "../utils/validation";

export function SessionPanel({
  serverUrl,
  onServerUrlChange,
  healthStatus,
  preferredLanguage,
  onLanguageChange,
  session,
  peerStatus,
  connectionState,
  busy,
  onCreateSession,
  onJoinSession,
  onEndSession,
}) {
  const [joinCode, setJoinCode] = useState("");
  const [copied, setCopied] = useState(false);

  const handleCopyCode = async () => {
    if (!session?.session_code) return;
    try {
      await navigator.clipboard.writeText(session.session_code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  if (session) {
    return (
      <section className="card session-active" aria-label="Active session">
        <div className="session-header">
          <div>
            <span className="label-small">Pairing Code</span>
            <div className="code-row">
              <strong className="session-code">{session.session_code}</strong>
              <button type="button" className="btn-link" onClick={handleCopyCode}>
                {copied ? "Copied!" : "Copy"}
              </button>
            </div>
          </div>
          <button
            type="button"
            className="btn btn-danger-outline"
            onClick={onEndSession}
            disabled={busy}
          >
            End Session
          </button>
        </div>

        <div className="session-meta">
          <span className={`status-dot dot-${connectionState}`} />
          <span>
            You: <strong>{session.participant.display_label}</strong> (
            {session.participant.role})
          </span>
          <span className="meta-sep">•</span>
          <span>
            Peer:{" "}
            <strong className={peerStatus === "connected" ? "text-ok" : "text-muted"}>
              {peerStatus === "connected" ? "Connected" : "Waiting"}
            </strong>
          </span>
        </div>

        <div className="lang-row">
          <label htmlFor="active-lang">Your language</label>
          <select
            id="active-lang"
            value={preferredLanguage}
            onChange={(e) => onLanguageChange(e.target.value)}
            disabled={busy}
          >
            {SUPPORTED_LANGUAGES.map((lang) => (
              <option key={lang.code} value={lang.code}>
                {lang.label}
              </option>
            ))}
          </select>
        </div>
      </section>
    );
  }

  return (
    <section className="card" aria-label="Start or join session">
      <div className="field-group">
        <label htmlFor="server-url">Local Backend URL</label>
        <div className="inline-row">
          <input
            id="server-url"
            type="url"
            value={serverUrl}
            onChange={(e) => onServerUrlChange(e.target.value)}
            placeholder="http://127.0.0.1:5000"
          />
          <span
            className={`health-badge health-${healthStatus}`}
            title={`Backend health: ${healthStatus}`}
          >
            {healthStatus === "ok"
              ? "Online"
              : healthStatus === "checking"
                ? "..."
                : "Offline"}
          </span>
        </div>
      </div>

      <div className="field-group">
        <label htmlFor="preferred-lang">Preferred Language</label>
        <select
          id="preferred-lang"
          value={preferredLanguage}
          onChange={(e) => onLanguageChange(e.target.value)}
        >
          {SUPPORTED_LANGUAGES.map((lang) => (
            <option key={lang.code} value={lang.code}>
              {lang.label}
            </option>
          ))}
        </select>
      </div>

      <button
        type="button"
        className="btn btn-primary btn-full"
        onClick={onCreateSession}
        disabled={busy || healthStatus !== "ok"}
      >
        {busy ? "Working..." : "Create New Session"}
      </button>

      <div className="divider">
        <span>or join with a pairing code</span>
      </div>

      <form
        className="inline-row"
        onSubmit={(e) => {
          e.preventDefault();
          onJoinSession(joinCode);
        }}
      >
        <input
          type="text"
          value={joinCode}
          onChange={(e) => setJoinCode(e.target.value.toUpperCase())}
          placeholder="KAI-XXXX"
          maxLength={16}
          aria-label="Session pairing code"
        />
        <button
          type="submit"
          className="btn btn-secondary"
          disabled={busy || healthStatus !== "ok" || !joinCode.trim()}
        >
          Join
        </button>
      </form>
    </section>
  );
}
