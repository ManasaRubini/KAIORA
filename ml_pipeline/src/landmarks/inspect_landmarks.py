"""Landmark sequence visualizer and dataset quality inspector for Kaiora Phase 2.

Usage:
    # Inspect one recorded .npy sequence (terminal report + optional plot)
    python src/landmarks/inspect_landmarks.py data/landmarks/SAMPLE.npy --save-plot preview.png

    # Audit the entire dataset_manifest.json (class balance, signers, leakage, privacy)
    python src/landmarks/inspect_landmarks.py --manifest data/dataset_manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.landmarks.schema import (
    FACE_SLICE,
    FEATURE_DIM,
    LEFT_HAND_SLICE,
    NUM_FACE_LANDMARKS,
    NUM_HAND_LANDMARKS,
    NUM_POSE_LANDMARKS,
    POSE_SLICE,
    PRESENCE_SLICE,
    RIGHT_HAND_SLICE,
)
from src.landmarks.splits import verify_no_signer_leakage

# Standard MediaPipe hand bone connections (indices 0..20)
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)

# Connections within our 9-slot upper-body subset:
# 0:nose, 1:L_sh, 2:R_sh, 3:L_el, 4:R_el, 5:L_wr, 6:R_wr, 7:L_hip, 8:R_hip
POSE_SUBSET_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (1, 7), (2, 8), (7, 8),
)


def compute_hand_motion(sequence: np.ndarray) -> np.ndarray:
    """Compute frame-to-frame L2 motion speed of visible hand landmarks."""
    num_frames = sequence.shape[0]
    motion = np.zeros((num_frames,), dtype=np.float32)
    if num_frames < 2:
        return motion

    lh = sequence[:, LEFT_HAND_SLICE]
    rh = sequence[:, RIGHT_HAND_SLICE]
    has_lh = sequence[:, PRESENCE_SLICE.start + 0] > 0.5
    has_rh = sequence[:, PRESENCE_SLICE.start + 1] > 0.5

    for t in range(1, num_frames):
        total = 0.0
        parts = 0
        if has_lh[t] and has_lh[t - 1]:
            total += float(np.linalg.norm(lh[t] - lh[t - 1]))
            parts += 1
        if has_rh[t] and has_rh[t - 1]:
            total += float(np.linalg.norm(rh[t] - rh[t - 1]))
            parts += 1
        if parts > 0:
            motion[t] = total / parts
    return motion


def analyze_sequence(sequence: np.ndarray) -> dict[str, Any]:
    """Validate a (T, 217) landmark sequence and compute quality statistics."""
    if sequence.ndim != 2:
        raise ValueError(f"Expected 2D array (T, {FEATURE_DIM}), got shape {sequence.shape}")
    if sequence.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected feature_dim={FEATURE_DIM}, got {sequence.shape[1]}")

    num_frames = int(sequence.shape[0])
    finite_ok = bool(np.all(np.isfinite(sequence)))
    presence = sequence[:, PRESENCE_SLICE] > 0.5 if num_frames > 0 else np.zeros((0, 4), bool)

    def _pct(col: int) -> float:
        return round(float(np.mean(presence[:, col]) * 100.0), 1) if num_frames > 0 else 0.0

    motion = compute_hand_motion(sequence) if finite_ok and num_frames > 0 else np.zeros((num_frames,))
    any_hand_pct = (
        round(float(np.mean(presence[:, 0] | presence[:, 1]) * 100.0), 1)
        if num_frames > 0
        else 0.0
    )

    warnings: list[str] = []
    if not finite_ok:
        warnings.append("Sequence contains NaN or Inf values.")
    if num_frames < 10:
        warnings.append(f"Very short sequence ({num_frames} frames; recommended >= 10).")
    if any_hand_pct < 30.0:
        warnings.append(f"Low hand visibility ({any_hand_pct:.1f}% of frames).")

    return {
        "num_frames": num_frames,
        "feature_dim": int(sequence.shape[1]),
        "all_finite": finite_ok,
        "left_hand_pct": _pct(0),
        "right_hand_pct": _pct(1),
        "any_hand_pct": any_hand_pct,
        "pose_pct": _pct(2),
        "face_pct": _pct(3),
        "mean_hand_motion": round(float(np.mean(motion)), 4) if num_frames > 0 else 0.0,
        "max_hand_motion": round(float(np.max(motion)), 4) if num_frames > 0 else 0.0,
        "peak_motion_frame": int(np.argmax(motion)) if num_frames > 0 else 0,
        "warnings": warnings,
    }


def audit_manifest(manifest_path: Path) -> dict[str, Any]:
    """Audit dataset_manifest.json for class balance, signer counts, privacy & leakage."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = data.get("samples", [])
    class_counts = Counter(str(s.get("gloss_label", "UNKNOWN")) for s in samples)
    signer_counts = Counter(str(s.get("signer_id", "UNKNOWN")) for s in samples)
    split_counts = Counter(str(s.get("split", "unassigned")) for s in samples)
    raw_video_count = sum(1 for s in samples if s.get("raw_video_retained") is True)
    unconsented_count = sum(1 for s in samples if s.get("signer_consent_verified") is not True)
    validated_count = sum(1 for s in samples if s.get("reviewer_validated") is True)

    return {
        "total_samples": len(samples),
        "unique_classes": len(class_counts),
        "class_counts": dict(sorted(class_counts.items())),
        "unique_signers": len(signer_counts),
        "signer_counts": dict(sorted(signer_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "no_signer_leakage": verify_no_signer_leakage(samples),
        "raw_video_retained_count": raw_video_count,
        "unconsented_count": unconsented_count,
        "reviewer_validated_count": validated_count,
    }


def plot_sequence(
    sequence: np.ndarray,
    frame_idx: int,
    title: str,
    save_path: Path | None = None,
    show: bool = True,
) -> None:
    """Plot a 2-panel skeleton snapshot + hand motion energy timeline."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame_idx = max(0, min(frame_idx, sequence.shape[0] - 1))
    frame = sequence[frame_idx]
    presence = frame[PRESENCE_SLICE] > 0.5
    motion = compute_hand_motion(sequence)

    fig, (ax_skel, ax_time) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.suptitle(title, fontsize=12, fontweight="bold")

    ax_skel.set_title(f"Normalized Skeleton (Frame {frame_idx}/{sequence.shape[0] - 1})")
    if presence[2]:
        pose = frame[POSE_SLICE].reshape(NUM_POSE_LANDMARKS, 3)
        for a, b in POSE_SUBSET_CONNECTIONS:
            ax_skel.plot([pose[a, 0], pose[b, 0]], [pose[a, 1], pose[b, 1]], color="#475569", lw=2)
        ax_skel.scatter(pose[:, 0], pose[:, 1], color="#334155", s=24, label="Pose")
    if presence[0]:
        lh = frame[LEFT_HAND_SLICE].reshape(NUM_HAND_LANDMARKS, 3)
        for a, b in HAND_CONNECTIONS:
            ax_skel.plot([lh[a, 0], lh[b, 0]], [lh[a, 1], lh[b, 1]], color="#0f766e", lw=1.6)
        ax_skel.scatter(lh[:, 0], lh[:, 1], color="#0f766e", s=16, label="Left Hand")
    if presence[1]:
        rh = frame[RIGHT_HAND_SLICE].reshape(NUM_HAND_LANDMARKS, 3)
        for a, b in HAND_CONNECTIONS:
            ax_skel.plot([rh[a, 0], rh[b, 0]], [rh[a, 1], rh[b, 1]], color="#2563eb", lw=1.6)
        ax_skel.scatter(rh[:, 0], rh[:, 1], color="#2563eb", s=16, label="Right Hand")
    if presence[3]:
        fc = frame[FACE_SLICE].reshape(NUM_FACE_LANDMARKS, 3)
        ax_skel.scatter(fc[:, 0], fc[:, 1], color="#d97706", s=10, label="Face (20)")

    ax_skel.invert_yaxis()
    ax_skel.set_aspect("equal", adjustable="box")
    ax_skel.set_xlabel("Normalized X (shoulder widths)")
    ax_skel.set_ylabel("Normalized Y (shoulder widths)")
    ax_skel.grid(alpha=0.25)
    ax_skel.legend(loc="best", fontsize=8)

    t = np.arange(sequence.shape[0])
    ax_time.set_title("Hand Motion Energy & Detection Timeline")
    ax_time.plot(t, motion, color="#0f766e", lw=1.8, label="Hand Motion (L2)")
    ax_time.axvline(frame_idx, color="#b42318", ls="--", lw=1.2, label=f"Shown frame ({frame_idx})")
    ax_time.set_xlabel("Frame Index")
    ax_time.set_ylabel("Normalized Displacement")
    ax_time.grid(alpha=0.25)
    ax_time.legend(loc="best", fontsize=8)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=140)
        print(f"[SAVED] Plot written to {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect and visualize Kaiora landmark data.")
    parser.add_argument("landmark_file", nargs="?", help="Path to a recorded .npy sequence.")
    parser.add_argument("--manifest", help="Path to dataset_manifest.json for full dataset audit.")
    parser.add_argument("--frame", type=int, default=None, help="Frame index to plot.")
    parser.add_argument("--save-plot", help="Save 2-panel visualization PNG to this path.")
    parser.add_argument("--no-show", action="store_true", help="Do not open a matplotlib window.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.landmark_file and not args.manifest:
        print("Provide either a landmark .npy file path or --manifest <path>.")
        return 1

    if args.manifest:
        report = audit_manifest(Path(args.manifest))
        print(json.dumps(report, indent=2))
        return 0

    path = Path(args.landmark_file)
    if not path.exists():
        print(f"[FAIL] File not found: {path}")
        return 2

    sequence = np.load(path)
    stats = analyze_sequence(sequence)
    print(json.dumps(stats, indent=2))

    if args.save_plot or not args.no_show:
        frame_idx = stats["peak_motion_frame"] if args.frame is None else args.frame
        plot_sequence(
            sequence,
            frame_idx=frame_idx,
            title=f"Kaiora Landmark Inspection — {path.name}",
            save_path=Path(args.save_plot) if args.save_plot else None,
            show=not args.no_show,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
