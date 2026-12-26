# Kaiora Development Log

This file tracks completed components, pending tasks, architectural decisions, and known limitations across all phases.

## Status Summary

- **Current Phase:** Phase 3 — Sequential Sign Recognition
- **Current Task:** Task 3.2 — PyTorch LSTM baseline + GRU alternative + model version tracking (unit-tested)
- **Next Task:** Task 3.3 — Training & honest evaluation pipeline (precision, recall, F1, confusion matrix, latency, signer-independent metrics)

---

## Completed Components

- **Phase 1 — Task 1.1:**
  - Created modular repository layout under `C:\Projects\Kaiora` (`extension/`, `backend/`, `ml_pipeline/`, `isl_assets/`, `docs/`).
  - Added `README.md`, `.gitignore`, `.env.example`, and `docs/PROJECT_LOG.md`.
  - Verified local runtime versions: Node.js `v24.15.0`, npm `11.12.1`, Python `3.13.3`, MySQL Community Server `8.0.43`, Git `2.54.0`.
- **Phase 1 — Task 1.2 (Verified):**
  - Created Flask backend core (`backend/app/__init__.py`, `backend/run.py`), environment config loader (`backend/app/utils/config.py`), JSON error handlers, baseline security headers, explicit CORS configuration, and `GET /api/health` blueprint (`backend/app/api/health.py`).
  - Added minimal `backend/requirements.txt`, `backend/pytest.ini`, and automated tests in `backend/tests/test_health.py`.
  - User verified: `python -m pytest -v` passed **7/7 tests** and `http://127.0.0.1:5000/api/health` returned `{"status": "ok"}`.
- **Phase 1 — Task 1.3 (Verified Live):**
  - Added minimal privacy-preserving MySQL migration `backend/database/migrations/001_initial_schema.sql` (`communication_sessions`, `session_participants`, `isl_video_assets` — zero transcript/media tables).
  - Added `backend/database/apply_migrations.py`, `backend/app/models/db.py` (PyMySQL), `backend/app/models/session_repository.py` (CSPRNG tokens with SHA-256 hashing, parameterized SQL, strict 2-participant limit), and DB config validation in `backend/app/utils/config.py`.
  - User verified live MySQL 8.0: migration applied cleanly (`3 statements`) and `check_db_connection()` returned `DB OK: True`.
- **Phase 1 — Task 1.4 (Verified Live):**
  - Added `Flask-SocketIO` (`async_mode="threading"`) to `backend/requirements.txt` and `backend/app/__init__.py`.
  - Added bearer token helper (`backend/app/utils/auth.py`), REST session API (`backend/app/api/sessions.py`), authenticated Socket.IO handlers (`backend/app/sockets/messaging.py`), updated `backend/run.py`, and integration tests (`backend/tests/test_messaging.py`).
  - Verified: `python -m pytest -v` passed **20/20 tests**, and live `POST /api/sessions` returned `KAI-QHBJ` backed by MySQL 8.0.
- **Phase 1 — Task 1.5 (Verified Live):**
  - Created React + Vite Chrome Extension Manifest V3 scaffold under `extension/` (`package.json`, `vite.config.js`, `index.html`, `public/manifest.json`, `public/background.js`, minimal PNG icons).
  - Implemented `services/api.js`, `services/socket.js`, `utils/validation.js`, `components/PrivacyBanner.jsx`, `components/SessionPanel.jsx`, `components/MessagePanel.jsx`, and `popup/` UI supporting Tamil/English Unicode, privacy/sensor indicators, pairing codes, live preference toggles, and ephemeral typed messaging.
  - Added `chrome.storage.session` (in-memory only) session restore and `↗ Open tab` action (`ADR-010`).
- **Phase 1 — Task 1.6 (Verified Live):**
  - Tested real-time paired two-participant communication across Chrome Extension and browser tab on pairing code `KAI-CVFP`.
  - Both showed `Peer: Connected`; English (`helloo`, `EN`) and Tamil (`வணக்கம்`, `TA`) delivered bidirectionally in real time with `Cam: Off`, `Mic: Off`, and `No Transcript Storage`.
  - **Phase 1 Deliverable Achieved:** Working Manifest V3 browser extension with authenticated two-way text messaging backed by Flask-SocketIO and minimal MySQL metadata.

- **Phase 1 — Task 1.7 (Verified Live):**
  - Added thread-safe in-memory sliding-window rate limiter (`backend/app/utils/rate_limiter.py`), strict `KAI-XXXX` regex validation, bounded `client_message_id` deduplication, structured message metadata (`target_language`, `confirmation_status`, `delivery_status`), and 11 new tests (`31/31 passed`).
  - User confirmed Task 1.7 live check; Phase 1 pushed cleanly to GitHub (`ManasaRubini/KAIORA`, commit `bae4c76`, `.env` verified excluded).
- **Phase 1 — Task 1.8 & Task 1.9 (Signed Off):**
  - Created `PrivacyControlCenter.jsx` (accurate live camera/mic/AI/session/storage/permissions panel, `Kaiora: ON/PAUSED`, `Clear Temporary Data`, `End Session`) and `AccessibilityControls.jsx` (`A-`/`A`/`A+` text scaling, High Contrast toggle).
  - Updated `MessagePanel.jsx` (`Confirmed`/`Provisional` text badge, font scaling), `App.jsx` (saved UI preferences + semantic controls), and `styles.css` (strong `:focus-visible` outlines, high-contrast theme).
  - Final automated verification: `python -m pytest -q` passed **31/31 tests** (`1.29s`); `npm run build` passed (`568ms`, `64 modules`).
  - Honest deferred checks tracked for Phase 6: formal WCAG / screen-reader audit, real TLS (`HTTPS`/`WSS`) deployment testing, and shared-store rate limiting for multi-worker deployments.
  - **Phase 1 Deliverable Complete:** Privacy-preserving, accessible MV3 browser extension + persistent tab + Flask-SocketIO authenticated two-way communication + minimal MySQL 8.0 metadata store.

- **Phase 2 — Task 2.1 (Complete — Awaiting Confirmation):**
  - Researched and verified publicly available ISL datasets (`INCLUDE`/`INCLUDE-50`, `ISL-CSLTR`, `CISLR`, `ISLTranslate`, `iSign`) with published provenance, scale, and licensing (`CC BY 4.0` vs `CC BY-NC-SA 4.0`).
  - Created `docs/DATASET_AUDIT.md` and `ml_pipeline/data/dataset_manifest.example.json` (consent-aware provenance, signer-ID split tracking, landmarks-only storage policy).
  - Recommended starting with **INCLUDE-50** (10–20 sign subset, reserving extra classes for unknown-sign OOD testing) + **ISL-CSLTR** for continuous/boundary testing.

- **Phase 2 — Task 2.2 (Verified Live):**
  - Isolated `ml_pipeline/.venv` verified cleanly: `OpenCV 5.1.0`, `NumPy 2.5.5`, `MediaPipe 0.10.35` (`Tasks Vision Landmarkers` available, `mp.solutions` absent, zero protobuf conflict).
  - Camera 0 verified: 60 frames in `2.51s` (`~23.9 FPS`) at `640×480` BGR.
- **Phase 2 — Task 2.3 (Implemented — Awaiting Model Download & Live Check):**
  - Defined fixed `kaiora-lm-v1` feature schema (`217` float32 values/frame: 21 LH + 21 RH + 9 upper-body Pose + 20 expressive Face + 4 presence flags) in `ml_pipeline/src/landmarks/schema.py`.
  - Implemented pure-NumPy shoulder-midpoint/shoulder-width normalizer (`normalization.py`), official `.task` downloader (`download_models.py`), `LandmarkExtractor` wrapper (`extractor.py`), and normalization unit tests (`tests/test_normalization.py`).
  - Added `ml_pipeline/models/mediapipe/*.task` to `.gitignore`.

- **Phase 2 — Task 2.4 (Implemented — Unit-Tested):**
  - Created consent-aware webcam landmark recorder (`ml_pipeline/src/capture/record_landmarks.py`): requires `--consent`, saves normalized `(T, 217)` `float32` `.npy` arrays **only** (zero raw video retained), updates `dataset_manifest.json` with anonymous `signer_id` & provenance.
  - Created leak-free signer-independent split utility (`ml_pipeline/src/landmarks/splits.py`) + unit tests (`ml_pipeline/tests/test_splits.py`).

- **Phase 2 — Task 2.5 (Implemented — Unit-Tested):**
  - Created `ml_pipeline/src/landmarks/inspect_landmarks.py` (quality metrics, hand motion energy curve for future boundary detection, 2-panel skeleton/motion visualizer, and `--manifest` privacy/leakage auditor) + unit tests (`ml_pipeline/tests/test_inspect_landmarks.py`).

- **Phase 2 — Live Sign-Off Verified:**
  - `download_models.py` downloaded all 3 Apache 2.0 `.task` models; XNNPACK CPU delegate loaded cleanly.
  - Real webcam capture (`HELLO_signer_01_8a8a6443.npy`): `shape=(80, 217)` in `4.0s` (`~20.0 FPS` CPU), `all_finite: true`, `left_hand_pct: 100.0%`, `pose_pct: 100.0%`, `face_pct: 100.0%`, `mean_hand_motion: 0.6084`, `max_hand_motion: 2.8549`, `peak_motion_frame: 9`, `warnings: []`.
  - Manifest privacy audit: `raw_video_retained_count: 0`, `unconsented_count: 0`, `no_signer_leakage: true`. Generated `ml_pipeline/preview.png`.
- **Phase 3 — Task 3.1 (Implemented — Unit-Tested):**
  - Added `ml_pipeline/requirements-phase3.txt` (`torch`, `scikit-learn`).
  - Created `ml_pipeline/src/inference/sequence_buffer.py` (`RollingSequenceBuffer` + `extract_sliding_windows` with padding & `valid_mask`).
  - Created `ml_pipeline/src/training/dataset.py` (schema-validated, signer-leakage-checked window loader + lazy PyTorch `Dataset` wrapper).
  - Added unit tests in `ml_pipeline/tests/test_sequence_pipeline.py`.

- **Phase 3 — Task 3.2 (Implemented — Unit-Tested):**
  - Implemented `LandmarkLSTMClassifier` (baseline) and `LandmarkGRUClassifier` (alternative) in `ml_pipeline/src/training/models.py` with masked temporal mean + last-step pooling over `(B, T, 217)` sequences (no CNN assumed).
  - Implemented lightweight local version registry (`ml_pipeline/src/training/model_registry.py`) saving `weights.pt` + `model_metadata.json` and rejecting incompatible schema/input dimensions on load.
  - Added unit tests (`ml_pipeline/tests/test_models_and_registry.py`).

---

## Pending Tasks

### Phase 1 — Project Foundation
- [x] **Task 1.1:** Project directory structure, `.gitignore`, `.env.example`, `README.md`, and development log.
- [x] **Task 1.2:** Python Flask backend core, environment-based config loader, error handlers, and REST health API (`GET /api/health`).
- [x] **Task 1.3:** MySQL database schema migration and minimal session/participant repository (no transcripts or raw media stored).
- [x] **Task 1.4:** Authenticated WebSocket paired messaging via Flask-SocketIO (create/join session, language preference, enable/disable toggle, typed message delivery).
- [x] **Task 1.5:** React + Chrome Extension Manifest V3 scaffolding, explicit permission UI, popup/panel interface, and REST + WebSocket client services.
- [x] **Task 1.6:** End-to-end two-session testing across two browser profiles/tabs and Phase 1 validation sign-off.

- [x] **Task 1.7 (Addendum):** Session security hardening — in-memory rate limiting on `/api/sessions` & `/api/sessions/join`, pairing code regex validation, duplicate-message protection (`client_message_id`), structured communication event metadata (`target_language`, `delivery_status`, confirmation status), and minimal security logging.
- [x] **Task 1.8 (Addendum):** Privacy Control Center & Accessibility-First UI — adjustable font size, high-contrast mode, `:focus-visible` outlines, screen-reader labels, accurate sensor/AI state panel, `Clear Temporary Data` control, provisional vs confirmed badges, and keyboard navigation check.
- [x] **Task 1.9 (Addendum):** Final Phase 1 sign-off test (extension `chrome://extensions` error check, `End Session`, `Kaiora: OFF`, rate limit test, accessibility keyboard test, cross-session isolation test).

### Later Phases (Updated per Addendum — Not Started)
- [x] **Phase 2 — Task 2.1:** ISL dataset research/licensing audit & dataset provenance manifest template (`docs/DATASET_AUDIT.md`).
- [x] **Phase 2 — Task 2.2:** Verify local `mediapipe 0.10.35` API (Tasks API vs legacy `mp.solutions`) and OpenCV webcam capture.
- [x] **Phase 2 — Task 2.3:** Hand, face & upper-body landmark extraction and coordinate normalization module.
- [x] **Phase 2 — Task 2.4:** Consent-aware landmark sequence recorder (landmarks + signer metadata only; no raw video retained by default).
- [x] **Phase 2 — Task 2.5:** Landmark sequence visualizer & dataset quality inspector.
- [x] **Phase 3 — Task 3.1:** Sliding-window sequence buffer & leak-free PyTorch Dataset loader.
- [x] **Phase 3 — Task 3.2:** PyTorch LSTM baseline + GRU alternative + model version tracking (`model_metadata.json`).
- [ ] **Phase 3 — Task 3.3:** Training & honest evaluation pipeline (accuracy, precision, recall, F1, confusion matrix, inference latency, signer-independent tests).
- [ ] **Phase 3 — Task 3.4:** Continuous inference engine (motion-assisted sign boundary detection, unknown-sign/OOD rejection, adaptive temporal smoothing, cooldown & duplicate suppression).
- [ ] **Phase 3 — Task 3.5:** User confirmation/correction flow & latency verification.
- [ ] **Phase 4:** IndicTrans2 Tamil–English translation, **context-aware sign-to-sentence interpretation** (preserving original labels & uncertainty), confirmed-message processing, and local TTS (Piper TTS).
- [ ] **Phase 5:** Local ASR (faster-whisper), reverse translation, real-time **caption synchronization**, **signing-video coverage tracking**, unsupported-expression handling, validated ISL video playback, and accessible response UI.
- [ ] **Phase 6:** Full bidirectional integration, single video-calling platform testing, **model performance dashboard** (measured results only), end-to-end latency, security/privacy, accessibility (WCAG), signer-independent, and usability evaluation.

---

## Architectural Decisions

| ID | Date | Decision | Rationale |
| --- | --- | --- | --- |
| ADR-001 | 2026-12-25 | Separate `ml_pipeline/` from `backend/` and `extension/`. | Allows independent dataset inspection, training, and signer-independent evaluation without coupling to the browser extension. |
| ADR-002 | 2026-12-25 | Bind local development server to `127.0.0.1` and drive all secrets via `.env`. | Prevents accidental exposure on LAN and avoids hardcoded credentials. |
| ADR-003 | 2026-12-25 | Default `STORE_TRANSCRIPTS=false` and `STORE_RAW_MEDIA=false`. | Enforces privacy-by-design; database holds only minimal session, participant preference, and validated ISL asset metadata. |
| ADR-004 | 2026-12-25 | Keep `ml_pipeline/data/` and `isl_assets/videos/` excluded from Git (except `.gitkeep`). | Prevents accidental commits of large media or raw biometric/camera footage. |
| ADR-005 | 2026-12-25 | Use Chrome Extension Manifest V3 + React + Vite build pipeline (in Task 1.5). | Lightweight, open-source, aligns with Chrome's current extension standard, minimal extra dependencies. |
| ADR-006 | 2026-12-25 | Use Flask application factory (`create_app`) with explicit CORS allowlist and JSON error handlers. | Keeps testing isolated, prevents wildcard CORS exposure, and guarantees structured API errors without leaking tracebacks. |
| ADR-007 | 2026-12-25 | Store only SHA-256 token hashes in MySQL and enforce max 2 participants via `UNIQUE (session_id, role)`. | Prevents credential exposure if DB is inspected and enforces paired communication at the schema level. |
| ADR-008 | 2026-12-25 | Use Flask-SocketIO with `async_mode="threading"` and in-memory ephemeral message relay. | Avoids heavy eventlet/gevent compatibility issues on Python 3.13 and guarantees no chat transcripts are persisted by default. |
| ADR-009 | 2026-12-25 | Use minimal MV3 permissions (`storage` + loopback `host_permissions` only) in Phase 1. | Follows least-privilege privacy design; camera/microphone permissions will be explicitly requested only when needed in later phases. |
| ADR-010 | 2026-12-26 | Store active session pairing token in `chrome.storage.session` (in-memory only) and add `↗ Open tab` action. | Prevents MV3 toolbar popup blur/minimize from dropping an active session while still avoiding disk persistence and never storing transcripts. |
| ADR-011 | 2026-12-26 | Adopt **Dedicated Extension Tab (`↗ Open tab`) + Popup Entry** over Chrome Side Panel for Phase 1. | Needs zero extra MV3 permissions (`sidePanel` not required), works consistently across browsers and wide monitors beside a call, and avoids popup-blur disconnects. Re-evaluate Side Panel in Phase 6 if tighter single-window ergonomics beside a video call are needed. |
| ADR-012 | 2026-12-26 | Use stdlib in-memory sliding-window rate limiter and bounded `OrderedDict` dedup cache (`256` IDs/session). | Zero extra dependencies and zero DB transcript storage for single-process prototype; multi-worker production must swap to a shared store (noted as limitation). |
| ADR-013 | 2026-12-26 | Implement accessible Privacy Control Center (`PrivacyControlCenter.jsx`) and display controls (`AccessibilityControls.jsx`) with CSS custom properties & `data-contrast="high"`. | Zero dependencies; ensures UI accurately reflects real sensor/AI state (`AI Processing: Inactive` in Phase 1) and supports keyboard navigation + high-contrast readability. |
| ADR-014 | 2026-12-26 | Adopt **INCLUDE-50** (`CC BY 4.0`) as isolated baseline + OOD pool and **ISL-CSLTR** (`CC BY 4.0`) as continuous/boundary evaluation set. | Open licenses with proper attribution, Tamil Nadu / South India regional relevance, manageable local size, and realistic continuous evaluation without overclaiming unrestricted ISL coverage. |
| ADR-015 | 2026-12-26 | Use **isolated `ml_pipeline/.venv`** and **MediaPipe Tasks Vision API** (`HandLandmarker`, `PoseLandmarker`, `FaceLandmarker`). | Avoids global Python 3.13 TensorFlow/protobuf (`5.29.6` vs `6.31.1`) crash and aligns with `mediapipe 0.10.35`, which removed legacy `mp.solutions`. |
| ADR-016 | 2026-12-26 | Standardize `kaiora-lm-v1` landmark schema (`217` float32/frame: LH 63 + RH 63 + Pose 27 + compact Face 60 + 4 presence flags) with shoulder-midpoint/width normalization. | Captures manual + non-manual ISL cues compactly (~26 KB per 30-frame window), ensures translation/scale invariance, and prevents model input-dimension drift. |
| ADR-017 | 2026-12-26 | Use PyTorch LSTM (baseline) and GRU (alternative) with masked mean+last pooling and local `model_metadata.json` registry. | Pure temporal modeling over landmarks without assuming CNNs; lightweight, validates input compatibility before inference, and tracks unvalidated vs evaluated models honestly. |

---

## Known Limitations & Risks

1. **Python 3.13 Package Status (Verified):** Python `3.13.3` already has `Flask 3.1.2`, `flask-cors 6.0.2`, `python-dotenv 1.2.2`, `PyMySQL 1.2.0`, `mediapipe 0.10.35`, `opencv-python 4.13.0.92`, `torch 2.9.0`, `tensorflow 2.21.0`, and `faster-whisper 1.2.1` installed globally. We should still isolate dependencies inside a virtual environment for reproducibility, and in Phase 2 verify `mediapipe 0.10.35` API compatibility (Tasks API vs legacy `solutions`).
2. **Local HTTPS/WSS:** Local development uses `http://127.0.0.1` and `ws://127.0.0.1`. Any deployment beyond loopback must use TLS (`HTTPS` / `WSS`).
3. **Browser Extension Testing:** Two-participant pairing requires two distinct session tokens (e.g., two Chrome profiles or two independent popup/tab sessions) to simulate separate users.
