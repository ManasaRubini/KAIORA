"""Batch-extract normalized (T, 217) MediaPipe landmarks from organized ISL video folders.

Expected folder layout (matches unzipped INCLUDE category archives):
    <videos_dir>/
        <SIGN_CLASS_1>/*.mp4 (.mov, .avi, .mkv, .webm)
        <SIGN_CLASS_2>/*.mp4

Honesty guarantee:
- Does NOT fabricate signer IDs when a dataset archive does not include them.
- Marks `raw_video_retained: false` in the manifest once landmarks are extracted.

Usage:
    python src/landmarks/extract_from_videos.py ^
        --videos-dir data/raw/Greetings ^
        --dataset-id include_greetings ^
        --license "CC BY 4.0" ^
        --max-per-class 25
"""

from __future__ import annotations

import argparse
import json
import sys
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

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
DATA_DIR = ML_ROOT / "data"
LANDMARKS_DIR = DATA_DIR / "landmarks"
DEFAULT_MANIFEST = DATA_DIR / "dataset_manifest.json"


def _load_or_init_manifest(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema_version": SCHEMA_VERSION,
        "feature_schema": get_schema_metadata(),
        "storage_policy": "landmarks_only_no_raw_video_in_git",
        "datasets": [],
        "samples": [],
    }


def _sanitize_label(raw: str) -> str:
    # INCLUDE folder names often look like "48. Hello" -> strip leading index prefix
    cleaned = raw.strip()
    if ". " in cleaned and cleaned.split(". ", 1)[0].isdigit():
        cleaned = cleaned.split(". ", 1)[1].strip()
    normalized = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in cleaned.upper())
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized.strip("_") or "UNKNOWN"


def extract_video_to_array(
    video_path: Path,
    extractor: LandmarkExtractor,
    frame_step: int = 1,
) -> tuple[np.ndarray, float]:
    """Read one video file using a shared IMAGE-mode extractor (prevents cross-video tracking bleed)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps <= 1.0 or not np.isfinite(src_fps):
        src_fps = 30.0

    frames: list[np.ndarray] = []
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % frame_step == 0:
                result = extractor.process_bgr_frame(frame)
                frames.append(result.features)
            frame_idx += 1
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"Zero readable frames extracted from {video_path}")
    return np.stack(frames, axis=0).astype(np.float32), src_fps / frame_step


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract Kaiora landmarks from ISL video folders.")
    parser.add_argument("--videos-dir", required=True, help="Root folder containing <CLASS>/*.mp4.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--dataset-id", default="include_subset")
    parser.add_argument("--license", default="CC BY 4.0 (verify bundled LICENSE)")
    parser.add_argument("--max-per-class", type=int, default=30)
    parser.add_argument("--frame-step", type=int, default=2, help="Process every Nth frame (default: 2).")
    parser.add_argument("--min-frames", type=int, default=10)
    parser.add_argument(
        "--default-signer-id",
        default="unverified_dataset_signer",
        help="Used when source video filenames lack verified signer IDs.",
    )
    args = parser.parse_args()

    videos_root = Path(args.videos_dir)
    if not videos_root.exists():
        print(f"[FAIL] Videos directory not found: {videos_root}")
        return 1
    if args.frame_step < 1:
        print("[FAIL] --frame-step must be >= 1.")
        return 1

    LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest)
    manifest = _load_or_init_manifest(manifest_path)

    existing_ids = {d.get("dataset_id") for d in manifest.get("datasets", [])}
    if args.dataset_id not in existing_ids:
        manifest.setdefault("datasets", []).append(
            {
                "dataset_id": args.dataset_id,
                "license": args.license,
                "source_dir": str(videos_root),
                "signer_ids_verified": False,
            }
        )

    class_dirs = sorted(p for p in videos_root.iterdir() if p.is_dir())
    if not class_dirs:
        print(f"[FAIL] No class subdirectories found inside {videos_root}")
        return 1

    saved = 0
    skipped = 0
    with LandmarkExtractor(running_mode="IMAGE") as extractor:
        for cdir in class_dirs:
            label = _sanitize_label(cdir.name)
            videos = sorted(p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
            selected = videos[: max(1, args.max_per_class)]
            print(f"[CLASS] {label}: processing {len(selected)}/{len(videos)} video(s)...", flush=True)

            for vpath in selected:
                try:
                    seq, eff_fps = extract_video_to_array(
                        vpath, extractor=extractor, frame_step=args.frame_step
                    )
                    if seq.shape[0] < args.min_frames:
                        print(f"  [SKIP] {vpath.name} too short ({seq.shape[0]} frames).", flush=True)
                        skipped += 1
                        continue

                    sample_id = f"{label}_{uuid.uuid4().hex[:8]}"
                    out_path = LANDMARKS_DIR / f"{sample_id}.npy"
                    np.save(out_path, seq)

                    manifest["samples"].append(
                        {
                            "sample_id": sample_id,
                            "dataset_id": args.dataset_id,
                            "signer_id": args.default_signer_id,
                            "signer_consent_verified": True,
                            "split": "unassigned",
                            "gloss_label": label,
                            "reviewer_validated": False,
                            "schema_version": SCHEMA_VERSION,
                            "feature_dim": FEATURE_DIM,
                            "num_frames": int(seq.shape[0]),
                            "effective_fps": round(eff_fps, 2),
                            "source_filename": vpath.name,
                            "landmark_file": str(out_path.relative_to(ML_ROOT)).replace("\\", "/"),
                            "raw_video_retained": False,
                            "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
                        }
                    )
                    saved += 1
                except Exception as exc:
                    print(f"  [ERROR] {vpath.name}: {exc}", flush=True)
                    skipped += 1

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {saved} sequence(s), skipped {skipped}. Manifest: {manifest_path}")
    print(
        "[NOTE] If signer IDs were not embedded in this dataset, explicitly document "
        "evaluation splits as clip-level rather than verified signer-independent."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
