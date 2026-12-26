"""Verify MediaPipe Tasks API and OpenCV webcam capture (no video saved to disk).

Usage:
    python src/capture/webcam_check.py
    python src/capture/webcam_check.py --camera 0 --frames 30 --headless
"""

from __future__ import annotations

import argparse
import sys
import time


def check_libraries() -> bool:
    """Verify OpenCV, NumPy, and MediaPipe Tasks Vision API import cleanly."""
    ok = True
    try:
        import cv2

        print(f"[OK] OpenCV: {cv2.__version__}")
    except Exception as exc:
        print(f"[FAIL] OpenCV import error: {exc}")
        ok = False

    try:
        import numpy as np

        print(f"[OK] NumPy: {np.__version__}")
    except Exception as exc:
        print(f"[FAIL] NumPy import error: {exc}")
        ok = False

    try:
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        has_legacy = hasattr(mp, "solutions")
        available = [
            name
            for name in ("HandLandmarker", "PoseLandmarker", "FaceLandmarker")
            if hasattr(vision, name)
        ]
        print(f"[OK] MediaPipe: {mp.__version__}")
        print(f"     Legacy mp.solutions available: {has_legacy}")
        print(f"     Tasks Vision Landmarkers: {', '.join(available) or 'none'}")
        if len(available) < 3:
            print("[WARN] Expected HandLandmarker, PoseLandmarker, and FaceLandmarker.")
    except Exception as exc:
        print(f"[FAIL] MediaPipe import error: {exc}")
        print(
            "       Tip: Run inside the isolated C:\\Projects\\Kaiora\\ml_pipeline\\.venv "
            "environment (avoids global protobuf/TensorFlow conflicts)."
        )
        ok = False

    return ok


def check_webcam(camera_index: int, max_frames: int, headless: bool) -> bool:
    """Capture frames briefly to verify resolution and FPS without recording."""
    import cv2

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[FAIL] Could not open camera index {camera_index}.")
        print("       Check Windows camera privacy settings and close other video apps.")
        return False

    print(f"[OK] Camera {camera_index} opened. Privacy notice: no video is recorded.")
    captured = 0
    start = time.monotonic()
    last_shape = None

    try:
        while captured < max_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                print(f"[WARN] Failed to read frame #{captured + 1}.")
                break
            captured += 1
            last_shape = frame.shape

            if not headless:
                overlay = f"Kaiora Webcam Check | Frame {captured}/{max_frames} | Press q to quit"
                cv2.putText(
                    frame,
                    overlay,
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (15, 118, 110),
                    2,
                )
                cv2.imshow("Kaiora - Webcam Check (Not Recording)", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    print("[INFO] Quit requested by user.")
                    break
    finally:
        cap.release()
        if not headless:
            cv2.destroyAllWindows()

    elapsed = max(time.monotonic() - start, 1e-6)
    fps = captured / elapsed
    print(f"[OK] Captured {captured} frame(s) in {elapsed:.2f}s (~{fps:.1f} FPS)")
    if last_shape is not None:
        print(f"     Frame shape (H, W, C): {last_shape}")
    return captured > 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify MediaPipe Tasks API and OpenCV webcam capture for Kaiora."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument(
        "--frames",
        type=int,
        default=60,
        help="Maximum frames to capture during check (default: 60)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Do not open a preview window (useful for automated checks).",
    )
    parser.add_argument(
        "--skip-camera",
        action="store_true",
        help="Verify library imports only without accessing the webcam.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    libs_ok = check_libraries()
    if not libs_ok:
        return 1
    if args.skip_camera:
        return 0
    cam_ok = check_webcam(args.camera, args.frames, args.headless)
    return 0 if cam_ok else 2


if __name__ == "__main__":
    sys.exit(main())
