"""Local continuous ISL recognition prototype with explicit user confirmation.

Privacy & safety guarantees:
- Runs 100% locally on webcam landmarks (zero raw video saved).
- Warns explicitly when loading an unvalidated model (`validated: false`).
- Requires human confirmation/correction for every prediction before output.
- Never stores user corrections for retraining without separate explicit consent.

Notes:
- `INCLUDE Greetings` was extracted with `--frame-step 2` (~15 effective FPS).
  By default this script also samples every 2nd frame (`--frame-step 2`) so the
  live temporal speed matches the trained model's input cadence!

Usage (inside ml_pipeline/.venv):
    # Comfortable continuous mode (matched temporal speed, calmer stride)
    python src/inference/live_preview.py --model-dir models/lstm/v0.1.0

    # Manual action mode (press SPACE, take 4.0s to perform a sign, then review)
    python src/inference/live_preview.py --model-dir models/lstm/v0.1.0 --mode manual --seconds 4.0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Suppress harmless MediaPipe C++ offline telemetry ("portable_clearcut_uploader") noise
os.environ.setdefault("GLOG_minloglevel", "3")

import cv2
import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.inference.continuous_decoder import (
    ContinuousPredictionPipeline,
    PredictionDecision,
    TemporalPredictionSmoother,
    classify_prediction,
)
from src.landmarks.extractor import LandmarkExtractor
from src.landmarks.schema import FACE_SLICE, PRESENCE_SLICE
from src.training.model_registry import load_versioned_model


def prompt_user_confirmation(decision: PredictionDecision) -> dict[str, object]:
    """Ask the user to confirm, pick an alternative, edit, or reject a prediction."""
    print("\n--- Provisional Prediction ---")
    print(
        json.dumps(
            {
                "status": decision.status,
                "label": decision.label,
                "confidence": decision.confidence,
                "margin": decision.margin,
                "entropy": decision.entropy,
                "alternatives": decision.alternatives,
                "boundary_detected": decision.boundary_detected,
            },
            indent=2,
        )
    )
    if decision.status == "unknown":
        choice = input("Unsupported sign. [e] Type message / [Enter] Dismiss: ").strip().lower()
        if choice == "e":
            text = input("Typed fallback text: ").strip()
            return (
                {"action": "confirmed", "text": text, "source": "typed_fallback"}
                if text
                else {"action": "dismissed"}
            )
        return {"action": "dismissed"}

    choice = input(
        "[y] Confirm | [1-3] Pick alternative | [e] Correct text | [n] Reject: "
    ).strip().lower()
    if choice == "y" and decision.label:
        return {"action": "confirmed", "text": decision.label, "source": "user_confirmed"}
    if choice in {"1", "2", "3"}:
        idx = int(choice) - 1
        if 0 <= idx < len(decision.alternatives):
            return {
                "action": "confirmed",
                "text": decision.alternatives[idx]["label"],
                "source": "alternative_selected",
            }
    if choice == "e":
        text = input("Corrected text: ").strip()
        if text:
            return {"action": "confirmed", "text": text, "source": "user_corrected"}
    return {"action": "rejected"}


def _resample_or_pad(sequence: np.ndarray, target_len: int) -> np.ndarray:
    """Uniformly resample a longer sequence (or zero-pad a shorter one) to `target_len`."""
    num_frames, feat_dim = sequence.shape
    if num_frames == target_len:
        return sequence.astype(np.float32)
    if num_frames > target_len:
        indices = np.linspace(0, num_frames - 1, num=target_len).round().astype(int)
        return sequence[indices].astype(np.float32)
    padded = np.zeros((target_len, feat_dim), dtype=np.float32)
    padded[:num_frames] = sequence
    return padded


def _apply_feature_mask(features: np.ndarray, mask_face: bool) -> np.ndarray:
    if not mask_face:
        return features
    out = features.copy()
    out[FACE_SLICE] = 0.0
    out[PRESENCE_SLICE.start + 3] = 0.0
    return out


def _make_predict_fn(model: torch.nn.Module):
    def predict_proba(window: np.ndarray) -> np.ndarray:
        x_t = torch.from_numpy(window[np.newaxis, ...]).float()
        with torch.no_grad():
            logits = model(x_t)
            return torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    return predict_proba


def run_live(
    model_dir: Path,
    camera_index: int = 0,
    mode: str = "continuous",
    frame_step: int = 2,
    stride: int = 12,
    seconds: float = 4.0,
) -> int:
    model, metadata = load_versioned_model(model_dir, device="cpu")
    vocab = metadata["vocabulary"]["label_map"]
    ordered_labels = [lbl for lbl, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    window_size = int(metadata["input_spec"]["window_size"])
    mask_face = bool(metadata.get("training_config", {}).get("mask_face", False))

    if mask_face:
        print("[INFO] Model trained with mask_face=True — zeroing face slice for train/live parity.")

    if not metadata.get("validated", False):
        print(
            "[WARN] Loaded model has validated=False. Treat all predictions strictly as "
            "unvalidated research prototypes."
        )

    predict_proba = _make_predict_fn(model)
    smoother = TemporalPredictionSmoother(
        ordered_labels=ordered_labels,
        smooth_window=3,
        min_consistent_hits=2,
        cooldown_predictions=4,
    )
    pipeline = ContinuousPredictionPipeline(
        ordered_labels=ordered_labels,
        window_size=window_size,
        stride=stride,
        smoother=smoother,
    )

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[FAIL] Could not open camera index {camera_index}.")
        return 2

    start_ts = time.monotonic()
    raw_frame_idx = 0
    recording = False
    rec_start = 0.0
    captured: list[np.ndarray] = []

    if mode == "manual":
        print(
            f"[READY] Manual mode ({seconds:.1f}s per action). "
            "Press SPACE to start signing, SPACE again to stop early, Q to quit."
        )
    else:
        print(
            f"[READY] Continuous mode (frame_step={frame_step}, stride={stride} — "
            "matched to training speed). Press SPACE to clear buffer, Q to quit."
        )

    try:
        with LandmarkExtractor(running_mode="VIDEO") as extractor:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

                if mode == "manual":
                    if key == ord(" "):
                        if not recording:
                            recording = True
                            captured.clear()
                            rec_start = time.monotonic()
                            print(f"[REC] Performing action — recording up to {seconds:.1f}s...")
                        else:
                            recording = False
                            print("[STOP] Processing captured action...")
                            if len(captured) >= 6:
                                cv2.putText(frame, "WAITING: Answer in PowerShell terminal (y / 1-3 / e / n)", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2)
                                cv2.imshow("Kaiora - Live Recognition (Not Recording)", frame)
                                cv2.waitKey(1)
                                seq = np.stack(captured, axis=0)
                                window = _resample_or_pad(seq, window_size)
                                decision = classify_prediction(predict_proba(window), ordered_labels)
                                outcome = prompt_user_confirmation(decision)
                                print(f"[OUTCOME] {outcome}")
                            else:
                                print("[SKIP] Too few frames captured; try again.")
                            captured.clear()

                    if recording:
                        elapsed = time.monotonic() - rec_start
                        if raw_frame_idx % frame_step == 0:
                            ts_ms = int((time.monotonic() - start_ts) * 1000)
                            res = extractor.process_bgr_frame(frame, timestamp_ms=ts_ms)
                            captured.append(_apply_feature_mask(res.features, mask_face))

                        remaining = max(0.0, seconds - elapsed)
                        overlay = f"RECORDING | {remaining:.1f}s left | Frames: {len(captured)} | SPACE=Stop"
                        cv2.putText(frame, overlay, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 220), 2)

                        if elapsed >= seconds:
                            recording = False
                            print("[DONE] Time reached — processing action...")
                            if len(captured) >= 6:
                                cv2.putText(frame, "WAITING: Answer in PowerShell terminal (y / 1-3 / e / n)", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2)
                                cv2.imshow("Kaiora - Live Recognition (Not Recording)", frame)
                                cv2.waitKey(1)
                                seq = np.stack(captured, axis=0)
                                window = _resample_or_pad(seq, window_size)
                                decision = classify_prediction(predict_proba(window), ordered_labels)
                                outcome = prompt_user_confirmation(decision)
                                print(f"[OUTCOME] {outcome}")
                            captured.clear()
                    else:
                        overlay = f"READY ({seconds:.1f}s window) | Press SPACE to sign | Q=Quit"
                        cv2.putText(frame, overlay, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 118, 110), 2)

                    cv2.imshow("Kaiora - Live Recognition (Not Recording)", frame)
                    raw_frame_idx += 1
                    continue

                # Continuous mode (downsampled by frame_step to match training cadence)
                if key == ord(" "):
                    pipeline.buffer.reset()
                    pipeline.smoother.reset_after_boundary()
                    print("[RESET] Buffer cleared.")

                decision = None
                if raw_frame_idx % frame_step == 0:
                    ts_ms = int((time.monotonic() - start_ts) * 1000)
                    result = extractor.process_bgr_frame(frame, timestamp_ms=ts_ms)
                    decision = pipeline.step(_apply_feature_mask(result.features, mask_face), predict_proba)

                raw_frame_idx += 1
                status = (
                    f"Kaiora Live | Buffer {pipeline.buffer.fill_count}/{window_size} "
                    f"(step={frame_step}) | SPACE=Reset | Q=Quit"
                )
                cv2.putText(frame, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 118, 110), 2)
                cv2.imshow("Kaiora - Live Recognition (Not Recording)", frame)

                if decision is not None:
                    outcome = prompt_user_confirmation(decision)
                    print(f"[OUTCOME] {outcome}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local continuous ISL recognition prototype.")
    parser.add_argument("--model-dir", required=True, help="Path to versioned model directory.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mode", choices=["continuous", "manual"], default="continuous")
    parser.add_argument(
        "--frame-step",
        type=int,
        default=2,
        help="Sample every Nth camera frame to match training cadence (default: 2).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=12,
        help="Sampled frames between continuous predictions (default: 12).",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=4.0,
        help="Action recording window in manual mode (default: 4.0s).",
    )
    args = parser.parse_args()
    return run_live(
        Path(args.model_dir),
        camera_index=args.camera,
        mode=args.mode,
        frame_step=max(1, args.frame_step),
        stride=max(1, args.stride),
        seconds=max(1.0, args.seconds),
    )


if __name__ == "__main__":
    raise SystemExit(main())
