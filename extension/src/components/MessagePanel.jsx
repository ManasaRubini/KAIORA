import React, { useEffect, useRef, useState } from "react";
import { lookupIslVideo, requestTtsWav, translateText } from "../services/api";
import {
  MAX_MESSAGE_LENGTH,
  normalizeServerUrl,
  validateMessageText,
} from "../utils/validation";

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
  preferredLanguage = "en",
  serverUrl,
  disabled,
  onSendMessage,
}) {
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const [localError, setLocalError] = useState("");
  const [enrichments, setEnrichments] = useState({});
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length]);

  // Clear per-message temporary enrichments whenever message feed is cleared
  useEffect(() => {
    if (messages.length === 0) {
      setEnrichments({});
    }
  }, [messages.length]);

  const updateEnrichment = (msgId, patch) => {
    setEnrichments((prev) => ({
      ...prev,
      [msgId]: { ...(prev[msgId] || {}), ...patch },
    }));
  };

  const handleTranslate = async (msg) => {
    const src = String(msg.source_language || "en").toLowerCase();
    updateEnrichment(msg.id, { txLoading: true, txNote: "" });
    try {
      const res = await translateText(serverUrl, msg.text, src, preferredLanguage);
      updateEnrichment(msg.id, {
        txLoading: false,
        translatedText: res.translated ? res.translated_text : null,
        txNote: res.translated
          ? `${res.mode} (${res.engine})`
          : res.note || "Local translation model unavailable; showing original text.",
      });
    } catch (err) {
      updateEnrichment(msg.id, {
        txLoading: false,
        txNote: err.message || "Translation request failed.",
      });
    }
  };

  const handleLookupVideo = async (msg) => {
    const existing = enrichments[msg.id];
    const textForLookup = existing?.translatedText || msg.text;
    const langForLookup = existing?.translatedText
      ? preferredLanguage
      : String(msg.source_language || "en").toLowerCase();

    updateEnrichment(msg.id, { videoLoading: true, videoNote: "", videoUrl: null });
    try {
      const res = await lookupIslVideo(serverUrl, textForLookup, langForLookup);
      if (res.found && res.video_url) {
        const base = normalizeServerUrl(serverUrl);
        updateEnrichment(msg.id, {
          videoLoading: false,
          videoUrl: `${base}${res.video_url}`,
          videoNote: `Approved ISL clip: ${res.gloss_key}`,
        });
      } else {
        updateEnrichment(msg.id, {
          videoLoading: false,
          videoUrl: null,
          videoNote:
            res.reason ||
            "No validated ISL video available — displaying text caption only.",
        });
      }
    } catch (err) {
      updateEnrichment(msg.id, {
        videoLoading: false,
        videoNote: err.message || "ISL video lookup failed.",
      });
    }
  };

  const handleSpeak = async (msg) => {
    const existing = enrichments[msg.id];
    const textToSpeak = existing?.translatedText || msg.text;
    const langToSpeak = existing?.translatedText
      ? preferredLanguage
      : String(msg.source_language || "en").toLowerCase();

    updateEnrichment(msg.id, { ttsLoading: true, ttsNote: "" });
    try {
      const blob = await requestTtsWav(serverUrl, textToSpeak, langToSpeak);
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audio.onended = () => URL.revokeObjectURL(url);
      audio.onerror = () => URL.revokeObjectURL(url);
      await audio.play();
      updateEnrichment(msg.id, { ttsLoading: false, ttsNote: "Played locally." });
    } catch (err) {
      updateEnrichment(msg.id, {
        ttsLoading: false,
        ttsNote: err.message || "Local TTS unavailable.",
      });
    }
  };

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
    <section className="card message-card" aria-label="Live session messages and captions">
      <div className="message-header">
        <strong>Messages &amp; Captions</strong>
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
            const info = enrichments[msg.id] || {};
            const needsTx =
              !isMine &&
              String(msg.source_language || "en").toLowerCase() !== preferredLanguage;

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

                {info.translatedText && (
                  <div className="caption-box" aria-label="Translated caption">
                    <span className="label-small">
                      Caption ({preferredLanguage.toUpperCase()}):
                    </span>{" "}
                    <span className="bubble-text">{info.translatedText}</span>
                  </div>
                )}

                {info.videoUrl && (
                  <video
                    className="isl-video-player"
                    src={info.videoUrl}
                    controls
                    playsInline
                    muted
                    aria-label="Validated ISL signing clip"
                  />
                )}

                {(info.txNote || info.videoNote || info.ttsNote) && (
                  <div className="msg-notes">
                    {info.txNote && <p className="msg-notice">{info.txNote}</p>}
                    {info.videoNote && <p className="msg-notice">{info.videoNote}</p>}
                    {info.ttsNote && <p className="msg-notice">{info.ttsNote}</p>}
                  </div>
                )}

                {serverUrl && (
                  <div className="msg-actions" role="group" aria-label="Message tools">
                    {needsTx && (
                      <button
                        type="button"
                        className="a11y-btn"
                        disabled={info.txLoading}
                        onClick={() => handleTranslate(msg)}
                      >
                        {info.txLoading ? "..." : `Translate → ${preferredLanguage.toUpperCase()}`}
                      </button>
                    )}
                    <button
                      type="button"
                      className="a11y-btn"
                      disabled={info.videoLoading}
                      onClick={() => handleLookupVideo(msg)}
                    >
                      {info.videoLoading ? "..." : "ISL Clip"}
                    </button>
                    <button
                      type="button"
                      className="a11y-btn"
                      disabled={info.ttsLoading}
                      onClick={() => handleSpeak(msg)}
                    >
                      {info.ttsLoading ? "..." : "Speak"}
                    </button>
                  </div>
                )}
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
          placeholder={disabled ? "Paused / reconnect..." : "Type in English or தமிழ்..."}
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
