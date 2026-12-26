"""Single source of truth for Kaiora's normalized landmark vector schema.

Used consistently across Phase 2 (extraction/recording), Phase 3 (training/inference),
and model version tracking so incompatible feature dimensions are caught early.
"""

from __future__ import annotations

SCHEMA_VERSION = "kaiora-lm-v1"

# MediaPipe HandLandmarker: 21 landmarks per hand
NUM_HAND_LANDMARKS = 21

# MediaPipe PoseLandmarker (33 total) -> 9 upper-body & torso-scale landmarks:
# 0: nose, 11: left_shoulder, 12: right_shoulder,
# 13: left_elbow, 14: right_elbow, 15: left_wrist, 16: right_wrist,
# 23: left_hip, 24: right_hip
POSE_INDICES: tuple[int, ...] = (0, 11, 12, 13, 14, 15, 16, 23, 24)
POSE_LEFT_SHOULDER_SLOT = 1   # index inside POSE_INDICES for pose[11]
POSE_RIGHT_SHOULDER_SLOT = 2  # index inside POSE_INDICES for pose[12]

# MediaPipe FaceLandmarker (478 total) -> 20 compact expressive landmarks for ISL non-manual markers:
# Eyebrows (6), eye corners/lids (6), nose tip (1), mouth corners & lips (6), chin (1)
FACE_INDICES: tuple[int, ...] = (
    # Left eyebrow outer, peak, inner
    70, 105, 107,
    # Right eyebrow inner, peak, outer
    336, 334, 300,
    # Left eye outer, upper lid, inner
    33, 159, 133,
    # Right eye inner, upper lid, outer
    362, 386, 263,
    # Nose tip
    1,
    # Mouth left corner, right corner, upper outer, lower outer, upper inner, lower inner
    61, 291, 0, 17, 13, 14,
    # Chin
    152,
)

NUM_POSE_LANDMARKS = len(POSE_INDICES)   # 9
NUM_FACE_LANDMARKS = len(FACE_INDICES)   # 20
COORDS_PER_LANDMARK = 3                  # (x, y, z)
NUM_PRESENCE_FLAGS = 4                   # [left_hand, right_hand, pose, face]

LEFT_HAND_DIM = NUM_HAND_LANDMARKS * COORDS_PER_LANDMARK    # 63
RIGHT_HAND_DIM = NUM_HAND_LANDMARKS * COORDS_PER_LANDMARK   # 63
POSE_DIM = NUM_POSE_LANDMARKS * COORDS_PER_LANDMARK         # 27
FACE_DIM = NUM_FACE_LANDMARKS * COORDS_PER_LANDMARK         # 60

LEFT_HAND_SLICE = slice(0, LEFT_HAND_DIM)                                   # 0:63
RIGHT_HAND_SLICE = slice(LEFT_HAND_SLICE.stop, LEFT_HAND_SLICE.stop + RIGHT_HAND_DIM)  # 63:126
POSE_SLICE = slice(RIGHT_HAND_SLICE.stop, RIGHT_HAND_SLICE.stop + POSE_DIM)            # 126:153
FACE_SLICE = slice(POSE_SLICE.stop, POSE_SLICE.stop + FACE_DIM)                        # 153:213
PRESENCE_SLICE = slice(FACE_SLICE.stop, FACE_SLICE.stop + NUM_PRESENCE_FLAGS)          # 213:217

FEATURE_DIM = PRESENCE_SLICE.stop  # 217 float32 values per frame


def get_schema_metadata() -> dict[str, object]:
    """Return serializable schema metadata for dataset manifests and model tracking."""
    return {
        "schema_version": SCHEMA_VERSION,
        "feature_dim": FEATURE_DIM,
        "left_hand_landmarks": NUM_HAND_LANDMARKS,
        "right_hand_landmarks": NUM_HAND_LANDMARKS,
        "pose_indices": list(POSE_INDICES),
        "face_indices": list(FACE_INDICES),
        "presence_flags": ["left_hand", "right_hand", "pose", "face"],
        "normalization": "shoulder_midpoint_origin_and_shoulder_width_scale",
    }
