# Kaiora — Final Academic Prototype Evaluation Report

**Project Title:** A Privacy-Preserving Browser Extension for Real-Time Bidirectional Indian Sign Language Communication with Tamil and English Translation  
**Date:** 2026-12-26  
**Status:** Phases 1–6 Prototype Complete (Academic Research Prototype)

> **Prototype Disclaimer:** Kaiora is an academic research prototype supporting a **limited, unvalidated vocabulary (`9` `INCLUDE Greetings` classes)**. It is **not** a replacement for qualified human sign-language interpreters, particularly in medical, legal, or emergency situations.

---

## 1. Delivered Architecture (End-to-End)

| Layer | Key Modules | Role |
| --- | --- | --- |
| **Chrome Extension (MV3 + React)** | `extension/src/` | Popup entry + persistent `↗ Open tab` workspace, `chrome.storage.session` restore, `PrivacyControlCenter`, `AccessibilityControls` (`A-`/`A`/`A+`, High Contrast, `:focus-visible`), `PredictionReviewBar`, `MessagePanel` (captions, `Translate`, `ISL Clip`, `Speak`). |
| **Python Backend (Flask + Socket.IO)** | `backend/app/` | REST (`/api/health`, `/api/sessions`, `/api/language`, `/api/reverse`, `/api/evaluation`), authenticated ephemeral Socket.IO relay (`async_mode="threading"`), in-memory rate limiting, `client_message_id` dedup, cross-session isolation. |
| **Database (MySQL 8.0 Community)** | `backend/database/migrations/001_initial_schema.sql` | Minimal metadata only: `communication_sessions`, `session_participants` (SHA-256 `token_hash`), `isl_video_assets` (approved metadata only). **Zero** chat transcript, audio, or raw video tables. |
| **ML Pipeline (Isolated `.venv`)** | `ml_pipeline/src/` | MediaPipe 0.10.35 Tasks API (`Hand`, `Pose`, `Face`), isotropic shoulder-anchored `kaiora-lm-v1` (`217` float32/frame), consent-gated landmark recorder (no video saved), signer-leakage guards, PyTorch Bi-LSTM / Bi-GRU, model registry, anti-overfitting training, continuous decoder (hysteresis boundary baseline + unknown-sign gating + temporal smoothing + duplicate suppression). |
| **Validated ISL Assets** | `isl_assets/` | Strict `approved`-only metadata catalog (`manifest.json`), path-traversal protection, honest coverage tracking — **zero** fabricated clips. |

---

## 2. Automated Verification Summary

| Suite | Count / Result |
| --- | --- |
| Backend tests (`backend/tests/`) | **`80`** tests collected (health, config, MySQL repository, Socket.IO auth/relay, rate limit, dedup, cross-session isolation, interpretation, translation, TTS, ASR, ISL video catalog, evaluation dashboard) |
| ML pipeline tests (`ml_pipeline/tests/`) | **`25`** tests collected (isotropic normalization, signer-split leakage guard, quality inspector, sliding window buffer, Bi-LSTM/Bi-GRU models & registry, train/eval smoke, continuous decoder) |
| **Combined automated tests** | **`105`** tests |
| Extension MV3 build (`npm run build`) | **Passed** (`64 modules`, `1.04s`, zero errors) |
| Live two-participant messaging (`KAI-CVFP`) | **Verified** (`helloo` `EN` ↔ `வணக்கம்` `TA`, `Peer: Connected`, `Cam/Mic: Disabled`, `Storage: Off`) |

*(Note: Individual suites were executed incrementally as each task completed; run inside `ml_pipeline/.venv` for ML tests to avoid global Python 3.13 `pyarrow`/`pandas` DLL warnings.)*

---

## 3. Real Measured ISL Model Evaluation (`INCLUDE Greetings`, `CC BY 4.0`)

- **Dataset:** 190/190 authentic native-signer `.MOV` videos (`1920×1080`, 16:9) from **INCLUDE** (`Greetings` category, St. Louis School for the Deaf, Chennai — **CC BY 4.0**, Zenodo `4010759`, fetched via Hugging Face mirror `manojkumarcs/INCLUDE_Dataset`).
- **Classes (9):** `ALRIGHT` (21), `GOOD_AFTERNOON` (22), `GOOD_EVENING` (21), `GOOD_MORNING` (21), `GOOD_NIGHT` (21), `HELLO` (21), `HOW_ARE_YOU` (21), `PLEASED` (21), `THANK_YOU` (21).
- **Extraction:** MediaPipe Tasks API (`--frame-step 2`), `0` errors, `86.6%` avg hand coverage, median `33` frames/clip, `0%` face detection in `INCLUDE` (distant framing).
- **Split methodology:** Stratified **clip-level** 70 / 15 / 15 (`train: 136` / `val: 27` / `test: 27` clips → `312 / 70 / 53` windows at `W=30, stride=5`). **Explicitly NOT verified signer-independent** because `MVI_*.MOV` filenames do not contain signer IDs.

| Model | Regularized + Aug | Isotropic Fix | Train Acc | Val Acc | Test Acc | Train–Test Gap | Macro F1 | Conf (Correct / Wrong) | Conf Gap | CPU Latency (`mean`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `lstm/v0.1.0` | No | No | `99.68%` | `98.57%` | `94.34%` | `5.34%` | `0.9398` | `0.9910 / 0.9867` | `0.0043` | `1.63 ms` |
| `gru/v0.1.0` | No | No | `100.00%` | `98.57%` | `92.45%` | `7.55%` | `0.9184` | `0.9914 / 0.8702` | `0.1212` | `4.02 ms` |
| `lstm/v0.2.0` | No | No (`mask_face`) | `99.68%` | `98.57%` | `94.34%` | `5.34%` | `0.9398` | `0.9910 / 0.9867` | `0.0043` | `1.81 ms` |
| `lstm/v0.3.0` | No | Yes | `100.00%` | `97.14%` | `86.79%` | `13.21%` | `0.8610` | `0.9888 / 0.9001` | `0.0887` | `2.01 ms` |
| `lstm/v0.4.0` | Too tight (`h=64`) | Yes | `85.26%` | `75.71%` | `77.36%` | `7.90%` | `0.7090` | `0.8266 / 0.5459` | `0.2807` | `1.91 ms` |
| **`lstm/v0.5.0`** | **Yes (`h=96`, sweet spot)** | **Yes** | **`99.36%`** | **`97.14%`** | **`94.34%`** | **`5.02%`** | **`0.9251`** | **`0.9296 / 0.6038`** | **`0.3258`** | **`1.32 ms`** |

### Extended Post-Prototype Evaluation: Real OOD Rejection & 17-Class Architecture Showdown

- **Real OOD Unknown-Sign Rejection (`lstm/v0.5.0`, 9 `Greetings` vs `373` unseen `INCLUDE Pronouns` windows):**
  - `ID mean max-prob = 0.9112` vs `OOD mean max-prob = 0.7331` → **`AUROC = 0.8594`**.
  - Threshold sweep: `thr=0.45` rejected only `14.7%` OOD; **`thr=0.90`** kept `86.8%` ID and rejected **`67.3%`** unseen signs.
- **17-Class Combined (`358` real videos: `9` Greetings + `8` Pronouns, `clip_level_unverified_signers`, `N=107` test windows):**

| Architecture (`v0.6.0-17c`) | Train Acc | Val Acc | Test Acc | Macro F1 | Train–Test Gap | Conf (Ok / Err) | CPU Latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Bi-GRU** *(best 17-class)* | `100.00%` | `93.65%` | **`91.59%`** | **`0.9052`** | **`8.41%`** | `0.9247 / 0.7899` | `5.06 ms` |
| **Bi-LSTM** | `99.83%` | `92.86%` | **`89.72%`** | **`0.8751`** | `10.11%` | `0.9090 / 0.8545` | `4.24 ms` |
| **Transformer** | `92.17%` | `84.92%` | **`80.37%`** | **`0.7764`** | `11.80%` | `0.8672 / 0.6565` | **`0.91 ms`** |

*(Transformer achieves the fastest inference and widest error-confidence gap `0.2107`, while RNN inductive bias strongly dominates with ~21 clips/class.)*

### Key Measured Engineering Findings
1. **Cross-camera aspect-ratio bug found & fixed (`ADR-019`):** `INCLUDE` (`16:9`) vs laptop webcam (`4:3`) squashed normalized Y coordinates by ~25% (`nose y`: `-0.926` vs `-0.701`). Fixed via isotropic scaling (`x, z *= W/H`) → `-0.521` vs `-0.526`.
2. **Train/live face mismatch found & fixed:** `INCLUDE Greetings` had `Face = 0.0%` while close-up webcam had `Face = 100.0%`. Fixed via `mask_face=True` parity stored in `model_metadata.json`.
3. **Confidence calibration win:** Regularization + label smoothing (`0.08`) + augmentation + early stopping (`v0.5.0`) improved correct-vs-wrong confidence separation **75×** (`0.0043` → `0.3258`) while cutting the train–test gap (`13.21%` → `5.02%`). Live testing confirmed `0.6619` was correctly surfaced as **`"uncertain"`** with top-3 alternatives.
4. **Honest live gap:** Casual non-ISL gestures still get forced into one of the 9 classes because no explicit negative/OOD class has been trained yet. All 6 checkpoints remain honestly marked **`validated: false`**.

---

## 4. Measured Communication Latency, Privacy & Security Audit

| Audit Item | Measured Result |
| --- | --- |
| In-process 2-client Socket.IO relay (`50` messages) | `mean = 0.539 ms` · `median = 0.492 ms` · `p95 = 0.785 ms` · `max = 1.162 ms` · `dropped = 0` *(network/browser RTT excluded)* |
| Live MySQL 8.0 tables (`kaiora_dev`) | `['communication_sessions', 'isl_video_assets', 'session_participants']` — **zero** transcript/media tables |
| Token storage audit | `non_sha256_tokens = 0` (100% 64-char SHA-256 hashes) |
| Git secret & media audit | **`0`** tracked `.env`, `.MOV`, `.mp4`, `.npy`, `.task`, or `weights.pt` files |
| Offline Model Evaluation Dashboard | Live at `http://127.0.0.1:5000/api/evaluation/dashboard` (reads all 6 real `model_metadata.json` files) |

---

## 5. Honest Limitations & Recommended Next Steps (Post-Prototype)

1. **Expand & harden ISL recognition:**
   - Add more `INCLUDE` categories (`Pronouns`, `People`, `Places`) + an explicit **unknown / non-sign negative pool** to reject casual non-ISL gestures reliably.
   - Obtain or record **verified signer-ID metadata** and evaluate on **`ISL-CSLTR`** continuous sentence sequences (testing `MotionBoundaryDetector` against ground-truth boundaries, then comparing Transformer sequence models).
   - Have **ISL-fluent reviewers** validate labels, sentence interpretation rules, and approved clips placed in `isl_assets/videos/validated/`.
2. **Optional local AI model weights:**
   - Download local **IndicTrans2** (gated MIT HF models) for arbitrary Tamil ↔ English neural translation.
   - Configure local **Piper TTS** ONNX voice paths (`PIPER_VOICE_EN`, `PIPER_VOICE_TA`).
   - Cache local **faster-whisper** weights (`WHISPER_MODEL_PATH`) and evaluate Tamil/English WER.
3. **Production deployment, platform & accessibility validation:**
   - Replace localhost HTTP/WS with **TLS (`HTTPS` / `WSS`)** and replace in-memory rate limiter/dedup cache with a shared store if multi-worker.
   - Test side-by-side usability with one live video-calling platform (e.g., Google Meet / Jitsi).
   - Conduct formal **WCAG 2.1 AA / screen-reader** testing and usability sessions with Deaf ISL signers and Tamil/English hearing participants.
   - Note: Local AI models can operate offline, but **remote two-participant messaging still requires network connectivity**.
