"""Consent-aware webcam landmark sequence recorder for Kaiora Phase 2.

Privacy guarantee:
- Requires explicit `--consent` flag before opening the camera.
- Saves ONLY normalized (T, 217) float32 landmark sequences (`.npy`).
- Never writes raw webcam video frames or images to disk.
- Records anonymous signer ID and provenance metadata in dataset_manifest.json.

Usage:
    python src/capture/record_landmarks.py --signer signer_01 --label HELLO --consent
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.landmarks.extractor import LandmarkExtractor
from src.landmarks.schema import FEATURE_DIM, SCHEMA_VERSION, get_schema_metadata

DATA_DIR = ML_ROOT / "data"
LANDMARKS_DIR = DATA_DIR / "landmarks"
MANIFEST_PATH = DATA_DIR / "dataset_manifest.json"


def _load_or_init_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {
        "schema_version": SCHEMA_VERSION,
        "feature_schema": get_schema_metadata(),
        "storage_policy": "landmarks_only_no_raw_video",
        "datasets": [
            {
                "dataset_id": "local_webcam_consented",
                "name": "Local Consented Webcam Landmarks",
                "license": "internal_academic_research_consented",
                "type": "continuous_or_isolated_landmark_sequence",
            }
        ],
        "samples": [],
    }


def _save_manifest(manifest: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _sanitize_token(raw: str, name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in raw.strip())
    cleaned = cleaned.strip("_-")
    if not cleaned:
        raise ValueError(f"{name} must contain at least one alphanumeric character.")
    return cleaned


def _draw_status(
    frame: np.ndarray,
    recording: bool,
    frame_count: int,
    label: str,
    presence: tuple[bool, bool, bool, bool],
) -> None:
    lh, rh, ps, fc = presence
    state_text = f"REC ({frame_count} frames)" if recording else "READY (SPACE=Record, Q=Quit)"
    color = (0, 0, 220) if recording else (15, 118, 110)
    cv2.putText(frame, f"Kaiora | Label: {label} | {state_text}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    flags = f"LH:{int(lh)} RH:{int(rh)} Pose:{int(ps)} Face:{int(fc)} | NO VIDEO SAVED"
    cv2.putText(frame, flags, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def record_sequence(
    signer_id: str,
    gloss_label: str,
    camera_index: int,
    max_duration: float,
    min_frames: int,
) -> Path | None:
    """Capture one continuous sequence of normalized landmarks without saving video."""
    LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}.")

    recorded: list[np.ndarray] = []
    recording = False
    rec_start_mono = 0.0
    start_ts = time.monotonic()

    print(
        f"[READY] Signer={signer_id} Label={gloss_label} | "
        "Press SPACE to start/stop recording, Q to quit without saving."
    )
    print("[PRIVACY] Only normalized (217,) landmark arrays are saved — ZERO video stored.")

    try:
        with LandmarkExtractor(running_mode="VIDEO") as extractor:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    print("[WARN] Failed to read frame; stopping.")
                    break

                elapsed_ms = int((time.monotonic() - start_ts) * 1000)
                result = extractor.process_bgr_frame(frame, timestamp_ms=elapsed_ms)

                if recording:
                    recorded.append(result.features)
                    if (time.monotonic() - rec_start_mono) >= max_duration:
                        print(f"[AUTO-STOP] Reached {max_duration:.1f}s limit.")
                        break

                _draw_status(frame, recording, len(recorded), gloss_label, result.presence)
                cv2.imshow("Kaiora - Landmark Recorder (No Video Saved)", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("[CANCELLED] Quit requested; nothing saved.")
                    return None
                if key == ord(" "):
                    if not recording:
                        recording = True
                        recorded.clear()
                        rec_start_mono = time.monotonic()
                        print("[REC] Recording started...")
                    else:
                        print("[STOP] Recording stopped by user.")
                        break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if len(recorded) < min_frames:
        print(
            f"[SKIP] Captured only {len(recorded)} frame(s) (minimum {min_frames}). "
            "Nothing saved."
        )
        return None

    sequence = np.stack(recorded, axis=0).astype(np.float32)
    assert sequence.shape == (len(recorded), FEATURE_DIM)

    duration_s = max(time.monotonic() - rec_start_mono, 1e-6)
    sample_id = f"{gloss_label}_{signer_id}_{uuid.uuid4().hex[:8]}"
    output_path = LANDMARKS_DIR / f"{sample_id}.npy"
    np.save(output_path, sequence)

    manifest = _load_or_init_manifest()
    manifest["samples"].append(
        {
            "sample_id": sample_id,
            "dataset_id": "local_webcam_consented",
            "signer_id": signer_id,
            "signer_consent_verified": True,
            "split": "unassigned",
            "gloss_label": gloss_label,
            "reviewer_validated": False,
            "schema_version": SCHEMA_VERSION,
            "feature_dim": FEATURE_DIM,
            "num_frames": int(sequence.shape[0]),
            "duration_seconds": round(duration_s, 3),
            "effective_fps": round(sequence.shape[0] / duration_s, 2),
            "landmark_file": str(output_path.relative_to(ML_ROOT)).replace("\\", "/"),
            "raw_video_retained": False,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    _save_manifest(manifest)

    print(f"[SAVED] {output_path} | shape={sequence.shape} | manifest updated.")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record consented normalized ISL landmark sequences (no video saved)."
    )
    parser.add_argument(
        "--signer",
        required=True,
        help="Anonymous signer identifier (e.g., signer_01). Do NOT enter real names.",
    )
    parser.add_argument(
        "--label",
        required=True,
        help="Gloss label for the recorded sign/sequence (e.g., HELLO).",
    )
    parser.add_argument(
        "--consent",
        action="store_true",
        help="Required explicit confirmation that the signer consented to landmark capture.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument(
        "--duration",
        type=float,
        default=4.0,
        help="Maximum recording duration in seconds (default: 4.0).",
    )
    parser.add_argument(
        "--min-frames",
        type=int,
        default=10,
        help="Minimum frames required to save a sequence (default: 10).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.consent:
        print(
            "[BLOCKED] Explicit signer consent is required before recording. "
            "Re-run with --consent after confirming the signer consents to landmark-only capture."
        )
        return 1

    try:
        signer_id = _sanitize_token(args.signer, "signer").lower()
        gloss_label = _sanitize_token(args.label, "label").upper()
        record_sequence(
            signer_id=signer_id,
            gloss_label=gloss_label,
            camera_index=args.camera,
            max_duration=args.duration,
            min_frames=args.min_frames,
        )
        return 0
    except Exception as exc:
        print(f"[FAIL] {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
