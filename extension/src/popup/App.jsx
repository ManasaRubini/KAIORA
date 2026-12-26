import React, { useCallback, useEffect, useRef, useState } from "react";
import { PrivacyControlCenter } from "../components/PrivacyControlCenter";
import { AccessibilityControls } from "../components/AccessibilityControls";
import { SessionPanel } from "../components/SessionPanel";
import { MessagePanel } from "../components/MessagePanel";
import {
  checkHealth,
  closeSession,
  createSession,
  getMySession,
  joinSession,
} from "../services/api";
import { createKaioraSocket } from "../services/socket";
import {
  DEFAULT_SERVER_URL,
  clearActiveSession,
  getActiveSession,
  getSavedPreference,
  saveActiveSession,
  setSavedPreference,
} from "../utils/validation";

export function App() {
  const [serverUrl, setServerUrl] = useState(DEFAULT_SERVER_URL);
  const [preferredLanguage, setPreferredLanguage] = useState("en");
  const [fontSize, setFontSize] = useState("medium");
  const [highContrast, setHighContrast] = useState(false);
  const [healthStatus, setHealthStatus] = useState("checking");
  const [session, setSession] = useState(null);
  const [connectionState, setConnectionState] = useState("disconnected");
  const [peerStatus, setPeerStatus] = useState("waiting");
  const [kaioraEnabled, setKaioraEnabled] = useState(true);
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const socketRef = useRef(null);
  const hasRestoredRef = useRef(false);

  const teardownSocket = useCallback(() => {
    if (socketRef.current) {
      socketRef.current.disconnect();
      socketRef.current = null;
    }
    setConnectionState("disconnected");
    setPeerStatus("waiting");
  }, []);

  useEffect(() => teardownSocket, [teardownSocket]);

  const connectToSession = useCallback(
    (sessionPayload, overrideUrl) => {
      const targetUrl = overrideUrl || serverUrl;
      teardownSocket();
      saveActiveSession(sessionPayload);
      setSession(sessionPayload);
      setMessages([]);
      setKaioraEnabled(Boolean(sessionPayload.participant?.kaiora_enabled));
      setPreferredLanguage(sessionPayload.participant?.preferred_language || "en");
      setConnectionState("connecting");
      setError("");

      const client = createKaioraSocket(targetUrl, sessionPayload.token, {
        onConnect: () => {
          setConnectionState("connected");
          setError("");
        },
        onDisconnect: () => {
          setConnectionState("disconnected");
        },
        onConnectError: (err) => {
          setConnectionState("disconnected");
          setError(err?.message || "WebSocket connection failed.");
        },
        onSessionReady: (ctx) => {
          setSession((prev) => {
            if (!prev) return prev;
            const updated = {
              ...prev,
              session_code: ctx.session_code,
              participant: ctx.participant,
            };
            saveActiveSession(updated);
            return updated;
          });
        },
        onParticipantStatus: (evt) => {
          if (evt?.participant?.id !== sessionPayload.participant.id) {
            setPeerStatus(evt.status === "connected" ? "connected" : "waiting");
          }
        },
        onParticipantUpdated: (evt) => {
          if (evt?.participant?.id === sessionPayload.participant.id) {
            setKaioraEnabled(Boolean(evt.participant.kaiora_enabled));
            setPreferredLanguage(evt.participant.preferred_language);
            setSession((prev) => {
              if (!prev) return prev;
              const updated = { ...prev, participant: evt.participant };
              saveActiveSession(updated);
              return updated;
            });
          } else {
            setPeerStatus("connected");
          }
        },
        onReceiveMessage: (msg) => {
          if (msg?.sender_id !== sessionPayload.participant.id) {
            setPeerStatus("connected");
          }
          setMessages((prev) => [...prev, msg]);
        },
      });

      socketRef.current = client;
      client.connect();
    },
    [serverUrl, teardownSocket]
  );

  // Load non-sensitive UI preferences and restore an active in-memory session if popup reopened.
  useEffect(() => {
    if (hasRestoredRef.current) return undefined;
    hasRestoredRef.current = true;
    let mounted = true;

    Promise.all([
      getSavedPreference("serverUrl", DEFAULT_SERVER_URL),
      getSavedPreference("preferredLanguage", "en"),
      getSavedPreference("fontSize", "medium"),
      getSavedPreference("highContrast", "false"),
      getActiveSession(),
    ]).then(async ([savedUrl, savedLang, savedFont, savedContrast, savedSession]) => {
      if (!mounted) return;
      setServerUrl(savedUrl);
      setPreferredLanguage(savedLang);
      if (["small", "medium", "large"].includes(savedFont)) {
        setFontSize(savedFont);
      }
      setHighContrast(savedContrast === true || savedContrast === "true");

      if (savedSession?.token) {
        try {
          const verified = await getMySession(savedUrl, savedSession.token);
          if (!mounted) return;
          connectToSession(
            {
              ...savedSession,
              session_id: verified.session_id,
              session_code: verified.session_code,
              participant: verified.participant,
            },
            savedUrl
          );
        } catch {
          // Session was closed, expired, or backend unreachable; clear stale token cleanly.
          clearActiveSession();
        }
      }
    });

    return () => {
      mounted = false;
    };
  }, [connectToSession]);

  // Poll backend health lightly when idle (before joining a session).
  useEffect(() => {
    if (session) return undefined;
    let active = true;
    const probe = async () => {
      setHealthStatus("checking");
      try {
        await checkHealth(serverUrl);
        if (active) setHealthStatus("ok");
      } catch {
        if (active) setHealthStatus("offline");
      }
    };
    probe();
    const timer = setInterval(probe, 8000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [serverUrl, session]);

  const handleServerUrlChange = (nextUrl) => {
    setServerUrl(nextUrl);
    setSavedPreference("serverUrl", nextUrl);
  };

  const handleLanguageChange = async (nextLang) => {
    setPreferredLanguage(nextLang);
    setSavedPreference("preferredLanguage", nextLang);
    if (session && socketRef.current) {
      const ack = await socketRef.current.updatePreferences({
        preferred_language: nextLang,
      });
      if (!ack?.ok) {
        setError(ack?.message || "Could not update language preference.");
      }
    }
  };

  const handleToggleEnabled = async (nextEnabled) => {
    setKaioraEnabled(nextEnabled);
    if (session && socketRef.current) {
      const ack = await socketRef.current.updatePreferences({
        kaiora_enabled: nextEnabled,
      });
      if (!ack?.ok) {
        setKaioraEnabled(!nextEnabled);
        setError(ack?.message || "Could not update Kaiora status.");
      }
    }
  };

  const handleCreateSession = async () => {
    setBusy(true);
    setError("");
    try {
      const created = await createSession(serverUrl, preferredLanguage);
      connectToSession(created);
    } catch (err) {
      setError(err.message || "Unable to create session.");
    } finally {
      setBusy(false);
    }
  };

  const handleJoinSession = async (code) => {
    setBusy(true);
    setError("");
    try {
      const joined = await joinSession(serverUrl, code, preferredLanguage);
      connectToSession(joined);
    } catch (err) {
      setError(err.message || "Unable to join session.");
    } finally {
      setBusy(false);
    }
  };

  const handleEndSession = async () => {
    if (!session) return;
    setBusy(true);
    setError("");
    try {
      await closeSession(serverUrl, session.token);
    } catch {
      // Session may already be closed/expired; clear local ephemeral state anyway.
    } finally {
      clearActiveSession();
      teardownSocket();
      setSession(null);
      setMessages([]);
      setBusy(false);
    }
  };

  const handleSendMessage = async (text) => {
    if (!socketRef.current) return false;
    setError("");
    const ack = await socketRef.current.sendMessage(text, preferredLanguage);
    if (!ack?.ok) {
      setError(`Message rejected: ${ack?.error || "unknown_error"}`);
      return false;
    }
    return true;
  };

  const handleFontSizeChange = (nextSize) => {
    setFontSize(nextSize);
    setSavedPreference("fontSize", nextSize);
  };

  const handleToggleHighContrast = (nextHigh) => {
    setHighContrast(nextHigh);
    setSavedPreference("highContrast", String(nextHigh));
  };

  const handleClearMessages = () => {
    setMessages([]);
  };

  const handlePopOut = () => {
    if (typeof chrome !== "undefined" && chrome.tabs?.create) {
      chrome.tabs.create({ url: chrome.runtime.getURL("index.html") });
      return;
    }
    window.open(window.location.href, "_blank", "noopener,noreferrer");
  };

  return (
    <main
      className="app-shell"
      data-font-size={fontSize}
      data-contrast={highContrast ? "high" : "standard"}
    >
      <header className="app-header">
        <div className="brand-group">
          <div className="brand-mark" aria-hidden="true">
            K
          </div>
          <div>
            <h1>Kaiora</h1>
            <p className="subtitle">Phase 1 • Paired Text Messaging</p>
          </div>
        </div>
        <button
          type="button"
          className="btn-link popout-btn"
          onClick={handlePopOut}
          title="Keep Kaiora open in a browser tab so it does not close when switching windows"
        >
          ↗ Open tab
        </button>
      </header>

      <AccessibilityControls
        fontSize={fontSize}
        onFontSizeChange={handleFontSizeChange}
        highContrast={highContrast}
        onToggleHighContrast={handleToggleHighContrast}
      />

      <PrivacyControlCenter
        hasSession={Boolean(session)}
        connectionState={connectionState}
        kaioraEnabled={kaioraEnabled}
        onToggleEnabled={handleToggleEnabled}
        onClearMessages={handleClearMessages}
        onEndSession={handleEndSession}
        messageCount={messages.length}
        busy={busy}
      />

      {error && (
        <div className="error-banner" role="alert">
          {error}
        </div>
      )}

      <SessionPanel
        serverUrl={serverUrl}
        onServerUrlChange={handleServerUrlChange}
        healthStatus={healthStatus}
        preferredLanguage={preferredLanguage}
        onLanguageChange={handleLanguageChange}
        session={session}
        peerStatus={peerStatus}
        connectionState={connectionState}
        busy={busy}
        onCreateSession={handleCreateSession}
        onJoinSession={handleJoinSession}
        onEndSession={handleEndSession}
      />

      {session && (
        <MessagePanel
          messages={messages}
          currentParticipantId={session.participant.id}
          preferredLanguage={preferredLanguage}
          serverUrl={serverUrl}
          disabled={connectionState !== "connected" || !kaioraEnabled}
          onSendMessage={handleSendMessage}
        />
      )}
    </main>
  );
}
