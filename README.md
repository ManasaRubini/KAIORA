# Kaiora

**A Privacy-Preserving Browser Extension for Real-Time Bidirectional Indian Sign Language Communication with Tamil and English Translation.**

> **Academic Research Prototype Notice:** Kaiora is an academic research prototype supporting a limited, validated ISL vocabulary. It is **not** a replacement for qualified human sign-language interpreters, particularly in medical, legal, or emergency situations.

## Current Status

- **Active Phase:** Phase 1 — Project Foundation
- **Current Task:** Task 1.1 — Project directory structure, configuration templates, and development tracking (awaiting validation before Task 1.2).

See [docs/PROJECT_LOG.md](docs/PROJECT_LOG.md) for completed components, pending tasks, and architectural decisions.

## High-Level Architecture

- **`extension/`**: Chrome Extension (Manifest V3) built with React, JavaScript, HTML, and CSS. Provides popup UI, session pairing controls, explicit permission management, overlays/captions alongside video-calling platforms, and typed-message fallback.
- **`backend/`**: Python Flask + Flask-SocketIO server exposing REST APIs and authenticated WebSocket rooms for paired two-way message delivery between two consenting participants. Local AI services (translation, ASR, TTS, sequence inference) integrate here modularly in later phases.
- **`ml_pipeline/`**: Independent workspace for ISL dataset inspection, OpenCV + MediaPipe landmark extraction, sequence preprocessing, LSTM/GRU baseline training, Transformer comparison, and signer-independent evaluation.
- **`isl_assets/`**: Expert-reviewed, validated ISL signing video clips and their metadata manifest (no fabricated or unvalidated clips).
- **`docs/`**: Architecture notes, evaluation logs, licensing verification, and development tracker.

## Privacy Principles

- Explicit camera and microphone permissions with visible active-processing indicators.
- Start, pause, stop, and permission-revocation controls.
- Local video/landmark processing wherever practical.
- No call recording and no transcript retention by default.
- Minimal database storage (session metadata, participant preferences, and validated asset metadata only).
- Authenticated sessions and encrypted transport (`HTTPS` / `WSS`) outside local development.

## Local Environment Baseline (Verified)

| Tool | Detected Version | Notes |
| --- | --- | --- |
| Node.js | `v24.15.0` | Used for React + Vite extension bundling |
| npm | `11.12.1` | Package manager for `extension/` |
| Python | `3.13.3` | Suitable for Phase 1 backend; ML wheel compatibility (MediaPipe/PyTorch/TensorFlow) will be checked in Phase 2/3 — a Python 3.11 or 3.12 virtualenv may be needed |
| MySQL | `8.0.43` Community Server (GPL) | Local database for minimal metadata storage |
| Git | `2.54.0` | Version control |

## Planned Setup Order

Setup and run commands are added incrementally as each task is implemented and validated.
