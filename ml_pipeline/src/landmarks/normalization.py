"""Pure NumPy coordinate normalization for MediaPipe landmark arrays.

Transforms extracted (x, y, z) coordinates into a translation- and scale-invariant
frame anchored at the signer's shoulder midpoint and scaled by shoulder width.
"""

from __future__ import annotations

import numpy as np

from .schema import (
    FACE_SLICE,
    FEATURE_DIM,
    LEFT_HAND_SLICE,
    NUM_FACE_LANDMARKS,
    NUM_HAND_LANDMARKS,
    NUM_POSE_LANDMARKS,
    POSE_LEFT_SHOULDER_SLOT,
    POSE_RIGHT_SHOULDER_SLOT,
    POSE_SLICE,
    PRESENCE_SLICE,
    RIGHT_HAND_SLICE,
)

DEFAULT_ORIGIN = np.array([0.5, 0.5, 0.0], dtype=np.float32)
DEFAULT_SCALE = 0.25
MIN_SHOULDER_WIDTH = 1e-3


def _compute_anchor(pose_points: np.ndarray | None) -> tuple[np.ndarray, float]:
    """Compute shoulder midpoint origin and shoulder-width scale factor."""
    if pose_points is None or pose_points.shape != (NUM_POSE_LANDMARKS, 3):
        return DEFAULT_ORIGIN, DEFAULT_SCALE

    left_shoulder = pose_points[POSE_LEFT_SHOULDER_SLOT]
    right_shoulder = pose_points[POSE_RIGHT_SHOULDER_SLOT]
    origin = ((left_shoulder + right_shoulder) * 0.5).astype(np.float32)
    width = float(np.linalg.norm(left_shoulder[:2] - right_shoulder[:2]))
    if not np.isfinite(width) or width < MIN_SHOULDER_WIDTH:
        return origin, DEFAULT_SCALE
    return origin, width


def _validate_points(
    points: np.ndarray | None,
    expected_count: int,
    name: str,
) -> np.ndarray | None:
    if points is None:
        return None
    arr = np.asarray(points, dtype=np.float32)
    if arr.shape != (expected_count, 3):
        raise ValueError(f"{name} must have shape ({expected_count}, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    return arr


def _normalize_group(points: np.ndarray | None, origin: np.ndarray, scale: float) -> np.ndarray:
    return ((points - origin) / scale).astype(np.float32).reshape(-1)


def _apply_aspect_ratio(points: np.ndarray | None, aspect_ratio: float) -> np.ndarray | None:
    """Convert normalized [0..1] image coords to isotropic units (scale x, z by W/H)."""
    if points is None or aspect_ratio == 1.0:
        return points
    out = points.copy()
    out[:, 0] *= aspect_ratio
    out[:, 2] *= aspect_ratio
    return out


def normalize_frame_landmarks(
    left_hand: np.ndarray | None = None,
    right_hand: np.ndarray | None = None,
    pose: np.ndarray | None = None,
    face: np.ndarray | None = None,
    aspect_ratio: float = 1.0,
) -> np.ndarray:
    """Normalize one frame's landmarks into a fixed (217,) float32 vector.

    Passing `aspect_ratio = frame_width / frame_height` prevents vertical squashing
    across different cameras (e.g., 16:9 studio datasets vs 4:3 laptop webcams).
    Missing components are zero-filled and explicitly marked 0.0 in the
    trailing 4-element presence mask [has_lh, has_rh, has_pose, has_face].
    """
    if not np.isfinite(aspect_ratio) or aspect_ratio <= 0.0:
        raise ValueError(f"aspect_ratio must be positive and finite, got {aspect_ratio!r}")

    lh = _apply_aspect_ratio(_validate_points(left_hand, NUM_HAND_LANDMARKS, "left_hand"), aspect_ratio)
    rh = _apply_aspect_ratio(_validate_points(right_hand, NUM_HAND_LANDMARKS, "right_hand"), aspect_ratio)
    ps = _apply_aspect_ratio(_validate_points(pose, NUM_POSE_LANDMARKS, "pose"), aspect_ratio)
    fc = _apply_aspect_ratio(_validate_points(face, NUM_FACE_LANDMARKS, "face"), aspect_ratio)

    origin, scale = _compute_anchor(ps)
    vector = np.zeros((FEATURE_DIM,), dtype=np.float32)

    if lh is not None:
        vector[LEFT_HAND_SLICE] = _normalize_group(lh, origin, scale)
        vector[PRESENCE_SLICE.start + 0] = 1.0

    if rh is not None:
        vector[RIGHT_HAND_SLICE] = _normalize_group(rh, origin, scale)
        vector[PRESENCE_SLICE.start + 1] = 1.0

    if ps is not None:
        vector[POSE_SLICE] = _normalize_group(ps, origin, scale)
        vector[PRESENCE_SLICE.start + 2] = 1.0

    if fc is not None:
        vector[FACE_SLICE] = _normalize_group(fc, origin, scale)
        vector[PRESENCE_SLICE.start + 3] = 1.0

    return vector
