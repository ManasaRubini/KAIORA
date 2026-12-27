# Kaiora Development Log

This file tracks completed components, pending tasks, architectural decisions, and known limitations across all phases.

## Status Summary

- **Current Phase:** ALL 6 PHASES COMPLETE (Academic Research Prototype — Ready for Review & Future Iteration)
- **Key Deliverables:** `extension/dist/`, `backend/` (80 tests), `ml_pipeline/` (25 tests, 6 real trained checkpoints led by `lstm/v0.5.0`), `isl_assets/`, `docs/DATASET_AUDIT.md`, `docs/EVALUATION_REPORT.md`.
- **Model Improvement Backlog (before Phase 6 final eval):** Add `INCLUDE` categories (`Pronouns`, `People`, etc.), negative/OOD unknown-sign pool, `ISL-CSLTR` continuous/boundary evaluation, verified signer-independent splits, and ISL-fluent human validation.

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
  - Updated `ml_pipeline/requirements.txt` with `torch` and `scikit-learn` (merged & removed separate `requirements-phase3.txt` to avoid unnecessary files).
  - Created `ml_pipeline/src/inference/sequence_buffer.py` (`RollingSequenceBuffer` + `extract_sliding_windows` with padding & `valid_mask`).
  - Created `ml_pipeline/src/training/dataset.py` (schema-validated, signer-leakage-checked window loader + lazy PyTorch `Dataset` wrapper).
  - Added unit tests in `ml_pipeline/tests/test_sequence_pipeline.py`.

- **Phase 3 — Task 3.2 (Implemented — Unit-Tested):**
  - Implemented `LandmarkLSTMClassifier` (baseline) and `LandmarkGRUClassifier` (alternative) in `ml_pipeline/src/training/models.py` with masked temporal mean + last-step pooling over `(B, T, 217)` sequences (no CNN assumed).
  - Implemented lightweight local version registry (`ml_pipeline/src/training/model_registry.py`) saving `weights.pt` + `model_metadata.json` and rejecting incompatible schema/input dimensions on load.
  - Added unit tests (`ml_pipeline/tests/test_models_and_registry.py`).

- **Phase 3 — Task 3.3 (Implemented — Pipeline Smoke-Tested):**
  - Created `ml_pipeline/src/evaluation/metrics.py` (accuracy, macro/weighted precision/recall/F1, per-class scores, confusion matrix, correct vs incorrect confidence stats, real single-window latency `mean_ms`/`p95_ms`).
  - Created `ml_pipeline/src/training/train.py` supporting `--arch lstm` and `--arch gru` on signer-independent splits (`train`/`val`/`test_signer_independent`), saving versioned checkpoints with `validated: false`.
  - Added pipeline smoke tests (`ml_pipeline/tests/test_train_and_eval.py` — synthetic data marked strictly as code verification, NOT ISL accuracy).

- **Phase 3 — Task 3.4 (Implemented — Unit-Tested):**
  - Created `ml_pipeline/src/inference/continuous_decoder.py` containing: `MotionBoundaryDetector` (hysteresis baseline), `classify_prediction()` (`known` / `uncertain` / `unknown` with margin + entropy, never forcing OOD inputs), `TemporalPredictionSmoother` (rolling probability average, consensus hits, cooldown & duplicate suppression), and `ContinuousPredictionPipeline`.
  - Added unit tests (`ml_pipeline/tests/test_continuous_decoder.py`).

- **Phase 3 — Task 3.5 (Implemented — Code Complete):**
  - Created `extension/src/components/PredictionReviewBar.jsx` (accessible Confirm/Reject/Alternative/Edit review UI with high-contrast styling & explicit no-retraining privacy note — not wired to fake predictions).
  - Created `ml_pipeline/src/inference/live_preview.py` (local continuous webcam inference + schema validation + explicit confirmation prompt + `validated=False` warning banner).
  - **Honest Status:** All Phase 3 modules pass unit/smoke tests (**20/20**), while real ISL accuracy metrics remain pending multi-signer dataset collection/download (`INCLUDE-50` / `ISL-CSLTR`).

- **Phase 3 — First Real Model Training Run (`INCLUDE Greetings`, 9 classes, 190 native-signer videos, `CC BY 4.0`):**
  - Extracted 190/190 `.MOV` sequences (`0` errors, `--frame-step 2`, `86.6%` avg hand coverage, median `33` frames) into `data/include_greetings_manifest.json`.
  - Stratified **clip-level** 70/15/15 split (`train: 136`, `val: 27`, `test: 27` clips -> `312/70/53` windows at `W=30, stride=5`). **Explicitly labeled `clip_level_unverified_signers`** (raw `MVI_*.MOV` filenames lack signer IDs — NOT verified signer-independent).
  - **Bi-LSTM `v0.1.0` (`models/lstm/v0.1.0`):** Test Accuracy **`94.34%`**, Macro P **`0.9460`**, R **`0.9370`**, F1 **`0.9398`**, CPU latency **`1.63 ms`** (`p95: 2.60 ms`), `mean_conf_correct: 0.9910`, `mean_conf_incorrect: 0.9867`.
  - **Bi-GRU `v0.1.0` (`models/gru/v0.1.0`):** Test Accuracy **`92.45%`**, Macro P **`0.9212`**, R **`0.9185`**, F1 **`0.9184`**, CPU latency **`4.02 ms`** (`p95: 5.33 ms`), `mean_conf_correct: 0.9914`, `mean_conf_incorrect: 0.8702`.
  - **Key Finding 1 (Calibration):** Raw softmax is overconfident on mistakes (`0.9867` on Bi-LSTM errors), empirically confirming the need for **calibration / OOD rejection + human confirmation**. Most errors occurred among shared-prefix `GOOD_*` signs (`GOOD_MORNING`, `GOOD_AFTERNOON`, `GOOD_NIGHT`). Both models remain `validated: false`.
  - **Key Finding 2 (Train/Live Domain Gap — Verified):** All 190 `INCLUDE Greetings` clips had **`Face = 0.0%`** detected (distant standing shots), whereas close-up laptop webcam captured **`Face = 100.0%`** — injecting 61 untrained non-zero features at inference time! Added `--mask-face` parity flag in `train.py` & automatic `mask_face` honoring in `live_preview.py` (`v0.2.0`).
  - **Key Finding 3 (Real Gesture Check):** Casual non-ISL wave (`HELLO_signer_01_8a8a6443.npy`, single-hand `LH=100% RH=0%`) predicted `ALRIGHT` (`0.674` even with face zeroed), whereas **8/9 held-out `INCLUDE` test clips** predicted correctly (`0.96–1.00`) — proving closed-set 9-class models force unfamiliar/different gestures into one of the 9 greetings until an explicit negative/OOD class + actual ISL gestures are used.

  - **Anti-Overfitting Iterations (Isotropic + `mask_face=True`, clip-level `N=53` test windows):**
    - `lstm/v0.3.0` (unregularized): train `100.00%`, test **`86.79%`** (gap `13.2%`), macro F1 `0.8610`, conf `0.9888` vs `0.9001`, latency `2.01 ms`.
    - `lstm/v0.4.0` (`h=64, drop=0.45, wd=0.01, ls=0.1, aug, patience=12`, stopped ep 40 / best ep 28): train `85.26%`, test `77.36%` (gap `7.9%`), conf `0.8266` vs `0.5459` (mild underfit on `GOOD_MORNING`).
    - **`lstm/v0.5.0` (balanced — `h=96, drop=0.30, wd=0.005, ls=0.08, aug, patience=18`, stopped ep 90 / best ep 72):** train `99.36%`, val `97.14%`, test **`94.34%`** (gap **`5.0%`**), macro F1 **`0.9251`**, **weighted F1 `0.9395`**, **`mean_conf_correct: 0.9296` vs `mean_conf_incorrect: 0.6038`** (`0.3258` separation — **75× better than `v0.1.0`**), CPU latency **`1.32 ms`** (`p95: 1.53 ms`). `6/9` classes at `1.00` F1 (`ALRIGHT`, `GOOD_AFTERNOON`, `HELLO`, `HOW_ARE_YOU`, `PLEASED`, `THANK_YOU`). All models remain `validated: false`.

- **Phase 4 — Task 4.1 (Implemented — Unit-Tested):**
  - Created `backend/app/services/interpretation.py` (constrained rule-based gloss-to-sentence baseline for all 9 trained `INCLUDE Greetings` glosses + multi-gloss rules + explicit unsupported-gloss flagging + 4-mode routing `en->en`, `en->ta`, `ta->en`, `ta->ta`).
  - Preserves `original_glosses`, sets `requires_confirmation: true`, and `validated_by_isl_reviewer: false`.
  - Added unit tests in `backend/tests/test_interpretation.py`.

- **Phase 4 — Task 4.2 (Implemented — Unit-Tested):**
  - Created `backend/app/services/translation.py`: lazy-loaded local-only IndicTrans2 wrapper (`en->ta` / `ta->en` via `eng_Latn` / `tam_Taml`), passthrough for `en->en` & `ta->ta`, exact phrase fast path for our 9 supported greetings, and honest degradation (`translated: false`, original text returned, never fabricated) when local IndicTrans2 is absent.
  - Added unit tests (`backend/tests/test_translation.py`).

- **Phase 4 — Task 4.3 (Implemented — Unit-Tested):**
  - Created `backend/app/services/tts.py`: local `PiperTTSService` (`shell=False`, stdin input, ephemeral temp `.wav` deleted immediately, honest unavailable fallback when binary/ONNX voice missing).
  - Added unit tests (`backend/tests/test_tts.py`).

- **Phase 4 — Task 4.4 (Implemented — Phase 4 Complete):**
  - Created `/api/language` REST blueprint (`backend/app/api/language.py`): `GET /status`, `POST /interpret`, `POST /translate`, `POST /tts` (streams `audio/wav` with `Cache-Control: no-store` or returns honest `503 tts_unavailable`).
  - Added integration tests (`backend/tests/test_language_api.py`).

- **Phase 5 — Task 5.1 (Implemented — Unit-Tested):**
  - Created `backend/app/services/asr.py`: lazy-loaded local-only `faster-whisper` wrapper (`local_files_only=True`, 10 MB cap, ephemeral temp file deleted immediately in `finally`, honest unavailable fallback).
  - Added unit tests (`backend/tests/test_asr.py`).

- **Phase 5 — Task 5.2 (Implemented — Unit-Tested):**
  - Created starter `isl_assets/metadata/manifest.json` (all entries honestly marked `validation_status: "pending"` pending ISL reviewer approval).
  - Created `backend/app/services/isl_videos.py` (`ISLVideoCatalog`: approved-only lookup, missing-file & path-traversal protection, honest coverage tracker — never fabricates clips) + unit tests (`backend/tests/test_isl_videos.py`).

- **Phase 5 — Task 5.3 (Implemented — Unit-Tested):**
  - Created `/api/reverse` REST blueprint (`backend/app/api/reverse.py`): `GET /status`, `POST /asr` (synchronized `message_id` bundle linking ASR → translation → approved ISL video), `POST /isl-videos/lookup`, `GET /isl-videos/coverage`, and `GET /isl-videos/file/<filename>`.
  - Wired injectable `asr_service` and `isl_video_catalog` in `backend/app/__init__.py` + integration tests (`backend/tests/test_reverse_api.py`).

- **Phase 5 — Task 5.4 (Implemented — Phase 5 Complete):**
  - Updated `extension/src/services/api.js` (`translateText`, `lookupIslVideo`, `requestTtsWav`).
  - Upgraded `MessagePanel.jsx` with accessible, user-triggered **Translate**, **ISL Clip** (plays approved clips only; honest notice otherwise), and **Speak** (optional local WAV, never auto-plays, revokes ObjectURL immediately) controls + caption box & high-contrast styles.

- **Phase 6 — Task 6.1 (Implemented — Tested):**
  - Created offline `/api/evaluation` blueprint (`backend/app/api/evaluation.py`): `GET /models` reads real `model_metadata.json` files (never fabricates scores) and `GET /dashboard` serves a self-contained HTML comparison & confusion-matrix dashboard.
  - Added tests (`backend/tests/test_evaluation_api.py`).

- **Phase 6 — Task 6.2 (Verified Live):**
  - In-process 2-client Socket.IO relay (50 msgs): **`mean=0.539 ms`**, **`median=0.492 ms`**, **`p95=0.785 ms`**, **`max=1.162 ms`**, **`dropped=0`** *(network/browser RTT not included in loopback in-process test)*.
  - Live MySQL 8.0 audit (`kaiora_dev`): tables = `['communication_sessions', 'isl_video_assets', 'session_participants']` (zero transcript/media tables), `non_sha256_tokens=0`.
  - Git tracked-secret/media check: `0` tracked `.env`, `.MOV`, `.mp4`, `.npy`, `.task`, or `weights.pt` files.

- **Phase 6 — Task 6.3 (Complete — All 6 Phases Delivered):**
  - Created `docs/EVALUATION_REPORT.md` documenting verified architecture, `105` automated tests (`80` backend + `25` ML), real measured results across all 6 trained `INCLUDE Greetings` checkpoints (`lstm/v0.5.0` best: `94.34%` test acc, `5.02%` gap, `0.3258` conf gap, `1.32 ms` CPU latency), `0.539 ms` in-process Socket.IO latency, live MySQL/Git privacy audits, and honest post-prototype limitations.

- **Post-Prototype Option 1 — Model Expansion, Real OOD Benchmark & 3-Way Architecture Showdown (Verified):**
  - Downloaded & extracted `INCLUDE Pronouns` (`8` classes, `168` videos, `0` errors, isotropic coordinates) into `data/include_pronouns_manifest.json`.
  - **Real OOD Unknown-Sign Rejection (`lstm/v0.5.0`, 9 Greetings vs `373` unseen Pronouns windows):** `ID mean=0.9112`, `OOD mean=0.7331`, **`AUROC=0.8594`**. At `thr=0.90`: keeps `86.8%` ID, rejects **`67.3%`** unseen signs (vs `14.7%` at `thr=0.45`).
  - **17-Class Combined (`358` videos: `9` Greetings + `8` Pronouns, stratified clip-level `256/51/51` clips):**
    - **Bi-GRU `v0.6.0-17c` (winner):** Test Acc **`91.59%`**, Macro F1 **`0.9052`**, Val `93.65%`, Gap **`8.41%`**, Conf `0.9247 / 0.7899`, Latency `5.06 ms`.
    - **Bi-LSTM `v0.6.0-17c`:** Test Acc **`89.72%`**, Macro F1 **`0.8751`**, Val `92.86%`, Gap `10.11%`, Conf `0.9090 / 0.8545`, Latency `4.24 ms`.
    - **Transformer `v0.6.0-17c`:** Test Acc **`80.37%`**, Macro F1 **`0.7764`**, Val `84.92%`, Gap `11.80%`, Conf `0.8672 / 0.6565`, Latency **`0.91 ms`** (fastest CPU inference; needs more data than ~21 clips/class).
  - All 9 trained models remain honestly marked `validated: false` and `clip_level_unverified_signers`.

- **Continuous Sentence-Level Training (`ISL-CSLTR`, `687` real sequences, `isl-csltr-holistic-258` isolated schema, `clip_level_unverified_signers`):**
  - Downloaded `687/687` `.npy` files (`142.57 MB`, `0` NaN/Inf, `100%` shape `(T, 258)`, median `95` frames). Created `ml_pipeline/src/training/train_sentence.py` strictly isolated from `217`-dim webcam models.
  - **Discovery:** Raw `ISL-CSLTR` features were **not shoulder-normalized** (shoulder width varied `0.20`–`0.40`, `2×`). Adding per-frame shoulder normalization + cosine LR produced a **`7.5×` Top-1 jump** on 98 sentences!
  - **All 98 Sentences (`485` train / `98` val / `98` test; random Top-1=`1.02%`, Top-5=`5.10%`):**
    - Raw `gru/v0.1.0-csltr`: Top-1 `2.04%`, Top-5 `6.12%`, F1 `0.0020`, `7.31 ms`.
    - Raw `lstm/v0.1.0-csltr`: Top-1 `2.04%`, Top-5 `8.16%`, F1 `0.0061`, `1.82 ms`.
    - Raw `transformer/v0.1.0-csltr`: Top-1 `2.04%`, Top-5 `16.33%`, F1 `0.0153`, `0.77 ms`.
    - **Normalized `transformer/v0.2.0-csltr98`:** Top-1 **`15.31%`** (`15×` chance), **Top-5 `39.80%`**, F1 **`0.1122`**, val_loss `3.7839`, **`0.77 ms`**.
  - **Normalized Top-15 Sentences (`83` train / `15` val / `15` test; random Top-1=`6.67%`, Top-5=`33.3%`):**
    - **Transformer `v0.2.0-csltr15` (winner):** Top-1 **`33.33%`**, **Top-5 `80.00%`**, F1 **`0.2333`**, **`0.75 ms`**.
    - Bi-LSTM `v0.2.0-csltr15`: Top-1 `20.00%`, Top-5 `73.33%`, F1 `0.1444`, `1.66 ms`.
    - Bi-GRU `v0.2.0-csltr15`: Top-1 `6.67%`, Top-5 `26.67%` (early-stopped ep 1), `7.79 ms`.
  - **Key Research Finding:** RNNs dominated short isolated words (`INCLUDE`, 30 frames: Bi-GRU `91.59%`), while self-attention **Transformer dominated longer continuous sentences** (`ISL-CSLTR`, 64 frames: `33.33%` Top-1 / `80.00%` Top-5, `0.75 ms`). Higher continuous Top-1 requires gloss-level CTC/seq2seq training on larger corpora (`iSign`/`ISLTranslate`). All sentence checkpoints remain `validated: false`.

  - **Word-Level CTC Experiment (`ml_pipeline/src/training/train_ctc.py`, `98` sentences -> `177` proxy English word tokens, `485/98/98` clips):**
    - `lstm/v0.1.0-ctc`: `val_loss=3.9910`, `WER=85.41%` (collapsed to `"I YOU"` prior).
    - `transformer/v0.1.0-ctc`: `val_loss=3.7901`, `WER=100.0%` (collapsed to `<empty>` blank prior).
    - `lstm/v0.2.0-ctc` (`h=192, drop=0.15, wd=1e-4, patience=35`): `val_loss=4.0038`, `WER=86.59%` (still collapsed to `"I YOU"`).
    - **Honest Conclusion:** From-scratch CTC with `485` clips, `177` words (~2.7 clips/word), and **non-ISL English word order proxy targets** lacks sufficient monotonic alignment signal. True continuous CSLR requires either larger corpora with genuine gloss alignments (`iSign` / `ISLTranslate`) or timestamp-segmented isolated recognition feeding our context-aware interpreter.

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
- [x] **Phase 3 — Task 3.3:** Training & honest evaluation pipeline (accuracy, precision, recall, F1, confusion matrix, inference latency, signer-independent tests).
- [x] **Phase 3 — Task 3.4:** Continuous inference engine (motion-assisted sign boundary detection, unknown-sign/OOD rejection, adaptive temporal smoothing, cooldown & duplicate suppression).
- [x] **Phase 3 — Task 3.5:** User confirmation/correction flow & latency verification (`PredictionReviewBar.jsx` + `live_preview.py`).
- [x] **Phase 4 — Task 4.1:** Context-aware sign-to-sentence baseline & 4-mode routing (`en->en`, `en->ta`, `ta->en`, `ta->ta`).
- [x] **Phase 4 — Task 4.2:** Local IndicTrans2 Tamil ↔ English translation wrapper (lazy-loaded, graceful fallback when model absent).
- [x] **Phase 4 — Task 4.3:** Local Piper TTS wrapper (optional user-controlled speech output).
- [x] **Phase 4 — Task 4.4:** Translation/interpretation REST API endpoints & tests.
- [x] **Phase 5 — Task 5.1:** Local `faster-whisper` ASR wrapper (ephemeral temp audio, language detection, honest fallback).
- [x] **Phase 5 — Task 5.2:** Validated ISL signing video lookup & coverage tracker (approved clips only — never fabricated).
- [x] **Phase 5 — Task 5.3:** Reverse communication REST API endpoints & caption-sync tests.
- [x] **Phase 5 — Task 5.4:** Accessible Extension Reverse Response UI (captions + validated ISL video player + unsupported-expression notice + typed fallback).
- [x] **Phase 6 — Task 6.1:** Offline Model Performance Dashboard (`/api/evaluation/models` + `/api/evaluation/dashboard`).
- [x] **Phase 6 — Task 6.2:** End-to-end WebSocket latency benchmark & security/privacy audit script.
- [x] **Phase 6 — Task 6.3:** Final evaluation report (`docs/EVALUATION_REPORT.md`).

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
| ADR-018 | 2026-12-26 | Implement three-way prediction gating (`known` / `uncertain` / `unknown` via probability + margin + normalized entropy) plus hysteresis motion boundary baseline and duplicate suppression. | Prevents forcing unfamiliar signs into wrong translations and avoids spamming repeated continuous predictions. Thresholds remain explicitly flagged for validation/OOD calibration. |
| ADR-019 | 2026-12-26 | Apply **isotropic aspect-ratio correction** (`x, z *= W/H`) before shoulder-width normalization in `normalization.py` & `extractor.py`. | Live debugging revealed `INCLUDE` videos (`1920×1080`, 16:9) vs laptop webcam (`640×480`, 4:3) squashed normalized Y coordinates by ~25% (`nose y`: `-0.926` vs `-0.701` → `-0.521` vs `-0.526` after fix). |

---

## Known Limitations & Risks

1. **Python 3.13 Package Status (Verified):** Python `3.13.3` already has `Flask 3.1.2`, `flask-cors 6.0.2`, `python-dotenv 1.2.2`, `PyMySQL 1.2.0`, `mediapipe 0.10.35`, `opencv-python 4.13.0.92`, `torch 2.9.0`, `tensorflow 2.21.0`, and `faster-whisper 1.2.1` installed globally. We should still isolate dependencies inside a virtual environment for reproducibility, and in Phase 2 verify `mediapipe 0.10.35` API compatibility (Tasks API vs legacy `solutions`).
2. **Local HTTPS/WSS:** Local development uses `http://127.0.0.1` and `ws://127.0.0.1`. Any deployment beyond loopback must use TLS (`HTTPS` / `WSS`).
3. **Browser Extension Testing:** Two-participant pairing requires two distinct session tokens (e.g., two Chrome profiles or two independent popup/tab sessions) to simulate separate users.
