import React, { useEffect, useRef, useState } from "react";
import { MAX_MESSAGE_LENGTH, validateMessageText } from "../utils/validation";

function formatTime(isoString) {
  try {
    return new Date(isoString).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "";
  }
}

export function MessagePanel({
  messages,
  currentParticipantId,
  disabled,
  onSendMessage,
}) {
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const [localError, setLocalError] = useState("");
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length]);

  const handleSubmit = async (event) => {
    event.preventDefault();
    setLocalError("");

    const check = validateMessageText(draft);
    if (!check.valid) {
      setLocalError(check.error);
      return;
    }

    setSending(true);
    try {
      const ok = await onSendMessage(check.text);
      if (ok) {
        setDraft("");
      }
    } finally {
      setSending(false);
    }
  };

  return (
    <section className="card message-card" aria-label="Live session messages">
      <div className="message-header">
        <strong>Typed Messages (Fallback)</strong>
        <span className="label-small">Ephemeral • Not saved</span>
      </div>

      <div className="message-list" role="log" aria-live="polite">
        {messages.length === 0 ? (
          <p className="empty-state">
            No messages yet. Share the pairing code with the second participant and send a
            message to test two-way delivery.
          </p>
        ) : (
          messages.map((msg) => {
            const isMine = msg.sender_id === currentParticipantId;
            return (
              <div
                key={msg.id}
                className={`bubble ${isMine ? "bubble-mine" : "bubble-peer"}`}
              >
                <div className="bubble-meta">
                  <span>{isMine ? "You" : msg.sender_label}</span>
                  <span className="lang-tag">
                    {String(msg.source_language || "en").toUpperCase()}
                  </span>
                  <span className="status-tag">
                    {msg.confirmation_status === "provisional"
                      ? "Provisional"
                      : "Confirmed"}
                  </span>
                  <span>{formatTime(msg.timestamp)}</span>
                  {isMine && msg.delivery_status && (
                    <span>
                      • {msg.delivery_status === "delivered" ? "Delivered" : "Sent"}
                    </span>
                  )}
                </div>
                <div className="bubble-text">{msg.text}</div>
              </div>
            );
          })
        )}
        <div ref={bottomRef} />
      </div>

      {localError && <p className="inline-error">{localError}</p>}

      <form className="composer" onSubmit={handleSubmit}>
        <input
          type="text"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder={disabled ? "Reconnect to send..." : "Type in English or தமிழ்..."}
          maxLength={MAX_MESSAGE_LENGTH}
          disabled={disabled || sending}
          aria-label="Message text"
        />
        <button
          type="submit"
          className="btn btn-primary"
          disabled={disabled || sending || !draft.trim()}
        >
          Send
        </button>
      </form>
    </section>
  );
}
