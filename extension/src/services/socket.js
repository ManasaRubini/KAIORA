import { io } from "socket.io-client";
import { normalizeServerUrl } from "../utils/validation";

/**
 * Creates a dedicated authenticated Socket.IO client for a single participant.
 * Tokens are sent only via the Socket.IO auth handshake payload.
 */
export function createKaioraSocket(rawBaseUrl, token, handlers = {}) {
  const baseUrl = normalizeServerUrl(rawBaseUrl);
  const socket = io(baseUrl, {
    auth: { token },
    autoConnect: false,
    transports: ["websocket", "polling"],
    reconnectionAttempts: 5,
    timeout: 8000,
  });

  if (handlers.onConnect) socket.on("connect", handlers.onConnect);
  if (handlers.onDisconnect) socket.on("disconnect", handlers.onDisconnect);
  if (handlers.onConnectError) socket.on("connect_error", handlers.onConnectError);
  if (handlers.onSessionReady) socket.on("session_ready", handlers.onSessionReady);
  if (handlers.onParticipantStatus) {
    socket.on("participant_status", handlers.onParticipantStatus);
  }
  if (handlers.onParticipantUpdated) {
    socket.on("participant_updated", handlers.onParticipantUpdated);
  }
  if (handlers.onReceiveMessage) {
    socket.on("receive_message", handlers.onReceiveMessage);
  }

  return {
    connect() {
      socket.connect();
    },
    disconnect() {
      socket.removeAllListeners();
      socket.disconnect();
    },
    sendMessage(text, sourceLanguage) {
      const clientMessageId =
        typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
          ? crypto.randomUUID()
          : `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
      return new Promise((resolve) => {
        socket.emit(
          "send_message",
          {
            text,
            source_language: sourceLanguage,
            client_message_id: clientMessageId,
          },
          (ack) => resolve(ack || { ok: false, error: "no_ack" })
        );
      });
    },
    updatePreferences(patch) {
      return new Promise((resolve) => {
        socket.emit("update_preferences", patch, (ack) =>
          resolve(ack || { ok: false, error: "no_ack" })
        );
      });
    },
  };
}
