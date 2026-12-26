// Kaiora Manifest V3 background service worker (Phase 1).
// Stores no transcripts, raw audio, or video.

chrome.runtime.onInstalled.addListener(() => {
  chrome.storage.local.get(["preferredLanguage", "serverUrl"], (existing) => {
    const defaults = {};
    if (!existing.preferredLanguage) {
      defaults.preferredLanguage = "en";
    }
    if (!existing.serverUrl) {
      defaults.serverUrl = "http://127.0.0.1:5000";
    }
    if (Object.keys(defaults).length > 0) {
      chrome.storage.local.set(defaults);
    }
  });
});
