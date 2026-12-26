"""Explicit downloader for official MediaPipe Tasks Vision `.task` models.

All models are Apache 2.0 licensed, hosted by Google MediaPipe Storage, and saved
locally under ml_pipeline/models/mediapipe/ (git-ignored).
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ML_ROOT / "models" / "mediapipe"

TASK_MODELS: dict[str, str] = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    ),
}


def download_all(force: bool = False) -> dict[str, Path]:
    """Download missing MediaPipe `.task` files and return their local paths."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    for filename, url in TASK_MODELS.items():
        dest = MODEL_DIR / filename
        if dest.exists() and dest.stat().st_size > 0 and not force:
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[SKIP] {filename} already present ({size_mb:.2f} MB)")
            paths[filename] = dest
            continue

        print(f"[DOWNLOAD] {filename} ...")
        tmp = dest.with_suffix(".task.part")
        try:
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size == 0:
                raise RuntimeError(f"Downloaded file {filename} is empty.")
            tmp.replace(dest)
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[OK] Saved {dest} ({size_mb:.2f} MB)")
            paths[filename] = dest
        except Exception:
            if tmp.exists():
                tmp.unlink()
            raise

    return paths


def main() -> int:
    force = "--force" in sys.argv[1:]
    try:
        download_all(force=force)
        return 0
    except Exception as exc:
        print(f"[FAIL] Could not download MediaPipe task models: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
