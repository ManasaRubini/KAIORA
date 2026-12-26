import React, { useState } from "react";

/**
 * Accessible review bar for provisional ISL predictions (Addendum Sections 6 & 13).
 * Nothing is transmitted to the peer until the user explicitly confirms, selects
 * an alternative, or submits typed fallback text.
 *
 * Privacy: corrections are NOT stored or used for model retraining.
 */
export function PredictionReviewBar({
  prediction,
  onConfirm,
  onReject,
  disabled = false,
}) {
  const [editing, setEditing] = useState(false);
  const [customText, setCustomText] = useState("");

  if (!prediction) return null;

  const { status, label, confidence, alternatives = [] } = prediction;
  const confPct =
    typeof confidence === "number" ? `${Math.round(confidence * 100)}%` : "";

  const handleCustomSubmit = (event) => {
    event.preventDefault();
    const cleaned = customText.trim();
    if (!cleaned) return;
    onConfirm({ text: cleaned, source: "user_corrected" });
    setCustomText("");
    setEditing(false);
  };

  return (
    <section
      className="card review-card"
      aria-label="Review provisional sign prediction"
      aria-live="polite"
    >
      <div className="review-header">
        <span className="status-tag">
          {status === "known"
            ? "Provisional"
            : status === "uncertain"
              ? "Uncertain"
              : "Unsupported Sign"}
        </span>
        {confPct && status !== "unknown" && (
          <span className="label-small">Model score: {confPct}</span>
        )}
      </div>

      {status === "unknown" ? (
        <p className="review-copy">
          This sign is outside the supported vocabulary or confidence is too low. No
          translation was generated — use typed fallback below.
        </p>
      ) : (
        <p className="review-copy">
          Detected: <strong>{label}</strong>. Confirm before sending or choose a
          correction.
        </p>
      )}

      {status === "uncertain" && alternatives.length > 0 && (
        <div className="alt-list" role="group" aria-label="Alternative interpretations">
          {alternatives.map((alt) => (
            <button
              key={alt.label}
              type="button"
              className="a11y-btn"
              disabled={disabled}
              onClick={() =>
                onConfirm({ text: alt.label, source: "alternative_selected" })
              }
            >
              {alt.label} ({Math.round((alt.confidence || 0) * 100)}%)
            </button>
          ))}
        </div>
      )}

      {editing ? (
        <form className="composer" onSubmit={handleCustomSubmit}>
          <input
            type="text"
            value={customText}
            onChange={(e) => setCustomText(e.target.value)}
            placeholder="Enter corrected message..."
            aria-label="Corrected message text"
            disabled={disabled}
          />
          <button
            type="submit"
            className="btn btn-primary btn-small"
            disabled={disabled || !customText.trim()}
          >
            Send
          </button>
        </form>
      ) : (
        <div className="review-actions">
          {status === "known" && label && (
            <button
              type="button"
              className="btn btn-primary btn-small"
              disabled={disabled}
              onClick={() => onConfirm({ text: label, source: "user_confirmed" })}
            >
              Confirm &amp; Send
            </button>
          )}
          <button
            type="button"
            className="btn btn-secondary btn-small"
            disabled={disabled}
            onClick={() => {
              setCustomText(label || "");
              setEditing(true);
            }}
          >
            {status === "unknown" ? "Type Instead" : "Correct Text"}
          </button>
          <button
            type="button"
            className="btn btn-danger-outline btn-small"
            onClick={onReject}
          >
            {status === "unknown" ? "Dismiss" : "Reject"}
          </button>
        </div>
      )}

      <p className="privacy-note">
        Corrections are used only for this message and are not stored for model training.
      </p>
    </section>
  );
}
