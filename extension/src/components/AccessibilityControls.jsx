import React from "react";

const FONT_OPTIONS = [
  { id: "small", label: "A-", title: "Smaller message text size" },
  { id: "medium", label: "A", title: "Standard message text size" },
  { id: "large", label: "A+", title: "Larger message text size" },
];

export function AccessibilityControls({
  fontSize,
  onFontSizeChange,
  highContrast,
  onToggleHighContrast,
}) {
  return (
    <section
      className="a11y-bar"
      aria-label="Accessibility display settings"
    >
      <div className="a11y-group" role="group" aria-label="Text size">
        <span className="a11y-label">Text:</span>
        {FONT_OPTIONS.map((opt) => {
          const active = fontSize === opt.id;
          return (
            <button
              key={opt.id}
              type="button"
              className={`a11y-btn ${active ? "a11y-btn-active" : ""}`}
              onClick={() => onFontSizeChange(opt.id)}
              aria-pressed={active}
              title={opt.title}
            >
              {opt.label}
            </button>
          );
        })}
      </div>

      <button
        type="button"
        className={`a11y-btn ${highContrast ? "a11y-btn-active" : ""}`}
        onClick={() => onToggleHighContrast(!highContrast)}
        aria-pressed={highContrast}
        aria-label="Toggle high contrast display mode"
      >
        Contrast: {highContrast ? "High" : "Standard"}
      </button>
    </section>
  );
}
