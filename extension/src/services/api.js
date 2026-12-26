import { normalizeServerUrl, normalizeSessionCode } from "../utils/validation";

async function parseJsonResponse(response) {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const message =
      payload?.message || payload?.error || `Request failed (${response.status}).`;
    const err = new Error(message);
    err.status = response.status;
    err.code = payload?.error || "request_failed";
    throw err;
  }
  return payload;
}

export async function checkHealth(rawBaseUrl) {
  const baseUrl = normalizeServerUrl(rawBaseUrl);
  const response = await fetch(`${baseUrl}/api/health`, {
    method: "GET",
    headers: { Accept: "application/json" },
  });
  return parseJsonResponse(response);
}

export async function createSession(rawBaseUrl, preferredLanguage = "en") {
  const baseUrl = normalizeServerUrl(rawBaseUrl);
  const response = await fetch(`${baseUrl}/api/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({ preferred_language: preferredLanguage }),
  });
  return parseJsonResponse(response);
}

export async function joinSession(rawBaseUrl, rawCode, preferredLanguage = "en") {
  const baseUrl = normalizeServerUrl(rawBaseUrl);
  const sessionCode = normalizeSessionCode(rawCode);
  const response = await fetch(`${baseUrl}/api/sessions/join`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({
      session_code: sessionCode,
      preferred_language: preferredLanguage,
    }),
  });
  return parseJsonResponse(response);
}

export async function getMySession(rawBaseUrl, token) {
  const baseUrl = normalizeServerUrl(rawBaseUrl);
  const response = await fetch(`${baseUrl}/api/sessions/me`, {
    method: "GET",
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: "application/json",
    },
  });
  return parseJsonResponse(response);
}

export async function closeSession(rawBaseUrl, token) {
  const baseUrl = normalizeServerUrl(rawBaseUrl);
  const response = await fetch(`${baseUrl}/api/sessions/me/close`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: "application/json",
    },
  });
  return parseJsonResponse(response);
}

export async function translateText(
  rawBaseUrl,
  text,
  sourceLanguage,
  targetLanguage
) {
  const baseUrl = normalizeServerUrl(rawBaseUrl);
  const response = await fetch(`${baseUrl}/api/language/translate`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({
      text,
      source_language: sourceLanguage,
      target_language: targetLanguage,
    }),
  });
  return parseJsonResponse(response);
}

export async function lookupIslVideo(rawBaseUrl, text, language) {
  const baseUrl = normalizeServerUrl(rawBaseUrl);
  const response = await fetch(`${baseUrl}/api/reverse/isl-videos/lookup`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({ text, language }),
  });
  return parseJsonResponse(response);
}

export async function requestTtsWav(rawBaseUrl, text, language) {
  const baseUrl = normalizeServerUrl(rawBaseUrl);
  const response = await fetch(`${baseUrl}/api/language/tts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language }),
  });
  if (!response.ok) {
    let payload = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    throw new Error(
      payload?.message || payload?.error || `TTS unavailable (${response.status}).`
    );
  }
  return response.blob();
}
