"""MediaPipe Tasks Vision landmark extractor for Kaiora.

Extracts hand (left & right), compact upper-body pose, and compact expressive face
landmarks locally on CPU and normalizes them into a fixed (217,) float32 vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .download_models import MODEL_DIR
from .normalization import normalize_frame_landmarks
from .schema import FACE_INDICES, POSE_INDICES


@dataclass
class FrameExtractionResult:
    """Normalized feature vector plus optional raw landmarks for visualization."""

    features: np.ndarray
    left_hand_raw: np.ndarray | None
    right_hand_raw: np.ndarray | None
    pose_raw: np.ndarray | None
    face_raw: np.ndarray | None

    @property
    def presence(self) -> tuple[bool, bool, bool, bool]:
        flags = self.features[-4:]
        return tuple(bool(v > 0.5) for v in flags)  # type: ignore[return-value]


def _landmarks_to_array(landmarks: list[Any], indices: tuple[int, ...] | None = None) -> np.ndarray:
    selected = [landmarks[i] for i in indices] if indices is not None else landmarks
    return np.array([[lm.x, lm.y, lm.z] for lm in selected], dtype=np.float32)


class LandmarkExtractor:
    """Wrapper around MediaPipe 0.10.x Hand, Pose, and Face Tasks Landmarkers."""

    def __init__(
        self,
        model_dir: Path | str = MODEL_DIR,
        running_mode: str = "VIDEO",
        min_confidence: float = 0.5,
    ) -> None:
        self.model_dir = Path(model_dir)
        mode_name = running_mode.strip().upper()
        if mode_name not in {"IMAGE", "VIDEO"}:
            raise ValueError(f"running_mode must be 'IMAGE' or 'VIDEO', got {running_mode!r}")
        self.running_mode = mode_name
        task_mode = (
            vision.RunningMode.VIDEO if mode_name == "VIDEO" else vision.RunningMode.IMAGE
        )

        hand_model = self._require_model("hand_landmarker.task")
        pose_model = self._require_model("pose_landmarker_lite.task")
        face_model = self._require_model("face_landmarker.task")

        self._hand_landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(hand_model)),
                running_mode=task_mode,
                num_hands=2,
                min_hand_detection_confidence=min_confidence,
                min_hand_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
        )
        self._pose_landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(pose_model)),
                running_mode=task_mode,
                num_poses=1,
                min_pose_detection_confidence=min_confidence,
                min_pose_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
        )
        self._face_landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(face_model)),
                running_mode=task_mode,
                num_faces=1,
                min_face_detection_confidence=min_confidence,
                min_face_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
        )
        self._last_timestamp_ms = -1

    def _require_model(self, filename: str) -> Path:
        path = self.model_dir / filename
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing MediaPipe task model: {path}. "
                "Run: python src/landmarks/download_models.py"
            )
        return path

    def process_bgr_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> FrameExtractionResult:
        """Extract and normalize landmarks from one OpenCV BGR frame."""
        if frame_bgr is None or frame_bgr.ndim != 3:
            raise ValueError("Expected a valid BGR image array with shape (H, W, 3).")

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self.running_mode == "VIDEO":
            if timestamp_ms is None:
                ts = self._last_timestamp_ms + 33
            else:
                ts = int(timestamp_ms)
                if ts <= self._last_timestamp_ms:
                    ts = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts

            hand_res = self._hand_landmarker.detect_for_video(mp_image, ts)
            pose_res = self._pose_landmarker.detect_for_video(mp_image, ts)
            face_res = self._face_landmarker.detect_for_video(mp_image, ts)
        else:
            hand_res = self._hand_landmarker.detect(mp_image)
            pose_res = self._pose_landmarker.detect(mp_image)
            face_res = self._face_landmarker.detect(mp_image)

        left_hand_raw: np.ndarray | None = None
        right_hand_raw: np.ndarray | None = None
        for idx, hand_landmarks in enumerate(hand_res.hand_landmarks or []):
            label = "Right"
            if hand_res.handedness and idx < len(hand_res.handedness):
                categories = hand_res.handedness[idx]
                if categories:
                    label = categories[0].category_name
            arr = _landmarks_to_array(hand_landmarks)
            if label == "Left":
                left_hand_raw = arr
            else:
                right_hand_raw = arr

        pose_raw: np.ndarray | None = None
        if pose_res.pose_landmarks:
            pose_lms = pose_res.pose_landmarks[0]
            if len(pose_lms) > max(POSE_INDICES):
                pose_raw = _landmarks_to_array(pose_lms, POSE_INDICES)

        face_raw: np.ndarray | None = None
        if face_res.face_landmarks:
            face_lms = face_res.face_landmarks[0]
            if len(face_lms) > max(FACE_INDICES):
                face_raw = _landmarks_to_array(face_lms, FACE_INDICES)

        h, w = frame_bgr.shape[:2]
        aspect_ratio = float(w) / float(max(h, 1))
        features = normalize_frame_landmarks(
            left_hand=left_hand_raw,
            right_hand=right_hand_raw,
            pose=pose_raw,
            face=face_raw,
            aspect_ratio=aspect_ratio,
        )
        return FrameExtractionResult(
            features=features,
            left_hand_raw=left_hand_raw,
            right_hand_raw=right_hand_raw,
            pose_raw=pose_raw,
            face_raw=face_raw,
        )

    def close(self) -> None:
        self._hand_landmarker.close()
        self._pose_landmarker.close()
        self._face_landmarker.close()

    def __enter__(self) -> "LandmarkExtractor":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()
