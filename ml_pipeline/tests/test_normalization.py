"""Unit tests for landmark schema and pure NumPy coordinate normalization."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.landmarks.normalization import normalize_frame_landmarks
from src.landmarks.schema import (
    FEATURE_DIM,
    LEFT_HAND_SLICE,
    NUM_FACE_LANDMARKS,
    NUM_HAND_LANDMARKS,
    NUM_POSE_LANDMARKS,
    POSE_LEFT_SHOULDER_SLOT,
    POSE_RIGHT_SHOULDER_SLOT,
    PRESENCE_SLICE,
    RIGHT_HAND_SLICE,
    get_schema_metadata,
)


def _sample_pose(center_xy=(0.5, 0.5), shoulder_width=0.2) -> np.ndarray:
    pose = np.zeros((NUM_POSE_LANDMARKS, 3), dtype=np.float32)
    cx, cy = center_xy
    pose[POSE_LEFT_SHOULDER_SLOT] = [cx - shoulder_width / 2, cy, 0.0]
    pose[POSE_RIGHT_SHOULDER_SLOT] = [cx + shoulder_width / 2, cy, 0.0]
    return pose


def test_feature_dim_and_missing_presence_flags():
    vec = normalize_frame_landmarks()
    assert vec.shape == (FEATURE_DIM,)
    assert FEATURE_DIM == 217
    assert vec.dtype == np.float32
    assert np.all(vec == 0.0)
    assert get_schema_metadata()["feature_dim"] == 217


def test_translation_and_scale_invariance():
    # Base signer centered at (0.5, 0.5) with shoulder width 0.2
    pose_a = _sample_pose(center_xy=(0.5, 0.5), shoulder_width=0.2)
    lh_a = np.tile(np.array([0.4, 0.3, -0.05], dtype=np.float32), (NUM_HAND_LANDMARKS, 1))

    # Same signer shifted and standing closer (shoulder width 0.4 = 2x scale)
    pose_b = _sample_pose(center_xy=(0.2, 0.7), shoulder_width=0.4)
    lh_b = np.tile(np.array([0.0, 0.3, -0.10], dtype=np.float32), (NUM_HAND_LANDMARKS, 1))

    vec_a = normalize_frame_landmarks(left_hand=lh_a, pose=pose_a)
    vec_b = normalize_frame_landmarks(left_hand=lh_b, pose=pose_b)

    assert np.allclose(vec_a[LEFT_HAND_SLICE], vec_b[LEFT_HAND_SLICE], atol=1e-5)
    assert tuple(vec_a[PRESENCE_SLICE]) == (1.0, 0.0, 1.0, 0.0)
    assert np.all(vec_a[RIGHT_HAND_SLICE] == 0.0)


def test_degenerate_shoulder_width_does_not_produce_nan():
    pose = _sample_pose(center_xy=(0.5, 0.5), shoulder_width=0.0)
    face = np.full((NUM_FACE_LANDMARKS, 3), 0.5, dtype=np.float32)
    vec = normalize_frame_landmarks(pose=pose, face=face)
    assert np.all(np.isfinite(vec))
    assert tuple(vec[PRESENCE_SLICE]) == (0.0, 0.0, 1.0, 1.0)


def test_aspect_ratio_invariance_16_9_vs_4_3():
    # Physical geometry: shoulder width = 2 units, nose 1 unit above midpoint.
    # Unused pose slots sit at the physical shoulder midpoint (0.5, 0.5, 0.0).
    ar_16_9 = 16.0 / 9.0
    pose_16_9 = np.full((NUM_POSE_LANDMARKS, 3), [0.5, 0.5, 0.0], dtype=np.float32)
    pose_16_9[POSE_LEFT_SHOULDER_SLOT] = [0.4, 0.5, 0.0]
    pose_16_9[POSE_RIGHT_SHOULDER_SLOT] = [0.6, 0.5, 0.0]
    pose_16_9[0] = [0.5, 0.5 - 0.1 * ar_16_9, 0.0]

    ar_4_3 = 4.0 / 3.0
    pose_4_3 = np.full((NUM_POSE_LANDMARKS, 3), [0.5, 0.5, 0.0], dtype=np.float32)
    pose_4_3[POSE_LEFT_SHOULDER_SLOT] = [0.4, 0.5, 0.0]
    pose_4_3[POSE_RIGHT_SHOULDER_SLOT] = [0.6, 0.5, 0.0]
    pose_4_3[0] = [0.5, 0.5 - 0.1 * ar_4_3, 0.0]

    vec_16_9 = normalize_frame_landmarks(pose=pose_16_9, aspect_ratio=ar_16_9)
    vec_4_3 = normalize_frame_landmarks(pose=pose_4_3, aspect_ratio=ar_4_3)
    assert np.allclose(vec_16_9, vec_4_3, atol=1e-5)
