export const DEFAULT_SERVER_URL = "http://127.0.0.1:5000";
export const MAX_MESSAGE_LENGTH = 1000;

export const SUPPORTED_LANGUAGES = [
  { code: "en", label: "English" },
  { code: "ta", label: "தமிழ் (Tamil)" },
];

export function normalizeServerUrl(rawUrl) {
  const trimmed = String(rawUrl || "").trim().replace(/\/+$/, "");
  if (!trimmed) {
    throw new Error("Server URL is required.");
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error("Enter a valid server URL (e.g. http://127.0.0.1:5000).");
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("Server URL must start with http:// or https://.");
  }
  return parsed.origin;
}

export function normalizeSessionCode(rawCode) {
  const cleaned = String(rawCode || "").trim().toUpperCase();
  if (!cleaned) {
    throw new Error("Enter the pairing code (for example, KAI-QHBJ).");
  }
  if (cleaned.length > 16) {
    throw new Error("Session code is too long.");
  }
  return cleaned;
}

export function validateMessageText(rawText) {
  const cleaned = String(rawText || "").trim();
  if (!cleaned) {
    return { valid: false, error: "Type a message before sending." };
  }
  if (cleaned.length > MAX_MESSAGE_LENGTH) {
    return {
      valid: false,
      error: `Message must be ${MAX_MESSAGE_LENGTH} characters or fewer.`,
    };
  }
  return { valid: true, text: cleaned };
}

export function getSavedPreference(key, fallback) {
  return new Promise((resolve) => {
    if (typeof chrome !== "undefined" && chrome.storage?.local) {
      chrome.storage.local.get([key], (result) => {
        resolve(result?.[key] ?? fallback);
      });
      return;
    }
    try {
      const value = window.localStorage.getItem(`kaiora_${key}`);
      resolve(value ?? fallback);
    } catch {
      resolve(fallback);
    }
  });
}

export function setSavedPreference(key, value) {
  if (typeof chrome !== "undefined" && chrome.storage?.local) {
    chrome.storage.local.set({ [key]: value });
    return;
  }
  try {
    window.localStorage.setItem(`kaiora_${key}`, String(value));
  } catch {
    // Ignore storage failures in restricted browsing contexts.
  }
}

// Ephemeral active-session storage (in-memory only in Chrome MV3 via chrome.storage.session).
// Stores ONLY pairing metadata/token so closing the popup or minimizing does not disconnect you.
// Cleared on End Session or when Chrome closes. Never stores chat transcripts.
const SESSION_KEY = "kaiora_active_session";

export function getActiveSession() {
  return new Promise((resolve) => {
    if (typeof chrome !== "undefined" && chrome.storage?.session) {
      chrome.storage.session.get([SESSION_KEY], (result) => {
        resolve(result?.[SESSION_KEY] || null);
      });
      return;
    }
    try {
      const raw = window.sessionStorage.getItem(SESSION_KEY);
      resolve(raw ? JSON.parse(raw) : null);
    } catch {
      resolve(null);
    }
  });
}

export function saveActiveSession(sessionPayload) {
  if (typeof chrome !== "undefined" && chrome.storage?.session) {
    chrome.storage.session.set({ [SESSION_KEY]: sessionPayload });
    return;
  }
  try {
    window.sessionStorage.setItem(SESSION_KEY, JSON.stringify(sessionPayload));
  } catch {
    // Ignore storage failures.
  }
}

export function clearActiveSession() {
  if (typeof chrome !== "undefined" && chrome.storage?.session) {
    chrome.storage.session.remove([SESSION_KEY]);
    return;
  }
  try {
    window.sessionStorage.removeItem(SESSION_KEY);
  } catch {
    // Ignore storage failures.
  }
}
