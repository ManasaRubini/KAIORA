"""Unit tests for continuous sign boundary baseline, unknown-sign rejection & smoothing."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.inference.continuous_decoder import (
    ContinuousPredictionPipeline,
    MotionBoundaryDetector,
    TemporalPredictionSmoother,
    classify_prediction,
)
from src.landmarks.schema import FEATURE_DIM

LABELS = ["HELLO", "HELP", "THANK_YOU", "YES"]


def test_classify_known_uncertain_and_unknown():
    known = classify_prediction(np.array([0.92, 0.04, 0.02, 0.02]), LABELS)
    assert known.status == "known"
    assert known.label == "HELLO"
    assert known.requires_confirmation is True

    uncertain = classify_prediction(np.array([0.52, 0.42, 0.03, 0.03]), LABELS)
    assert uncertain.status == "uncertain"
    assert len(uncertain.alternatives) == 3

    unknown = classify_prediction(np.array([0.28, 0.26, 0.24, 0.22]), LABELS)
    assert unknown.status == "unknown"
    assert unknown.label is None  # Never force unknown sign into known class


def test_motion_boundary_detector_hysteresis():
    detector = MotionBoundaryDetector(
        active_threshold=0.4, idle_threshold=0.15, idle_frames_to_close=3
    )
    assert detector.update_motion_value(0.05) is False
    assert detector.in_active_sign is False

    # Active signing motion
    assert detector.update_motion_value(0.6) is False
    assert detector.in_active_sign is True

    # Short pause (< 3 frames) does not close boundary
    assert detector.update_motion_value(0.05) is False
    assert detector.update_motion_value(0.05) is False
    assert detector.update_motion_value(0.5) is False  # motion resumes

    # Full pause (3 consecutive quiet frames) closes candidate boundary
    assert detector.update_motion_value(0.05) is False
    assert detector.update_motion_value(0.05) is False
    assert detector.update_motion_value(0.05) is True
    assert detector.in_active_sign is False


def test_temporal_smoother_suppresses_duplicates_and_resets_on_boundary():
    smoother = TemporalPredictionSmoother(
        LABELS, smooth_window=2, min_consistent_hits=2, cooldown_predictions=2
    )
    hello_probs = np.array([0.95, 0.02, 0.02, 0.01])

    # First window builds consensus (needs 2 consistent hits)
    assert smoother.update(hello_probs) is None
    first = smoother.update(hello_probs)
    assert first is not None and first.label == "HELLO"

    # Consecutive windows with the exact same sign are suppressed (no duplicate spam!)
    assert smoother.update(hello_probs) is None
    assert smoother.update(hello_probs) is None

    # After boundary reset, the same sign can be emitted again cleanly
    smoother.reset_after_boundary()
    assert smoother.update(hello_probs) is None
    second = smoother.update(hello_probs)
    assert second is not None and second.label == "HELLO"


def test_continuous_pipeline_end_to_end_step():
    pipeline = ContinuousPredictionPipeline(
        ordered_labels=LABELS,
        window_size=4,
        stride=2,
        smoother=TemporalPredictionSmoother(LABELS, smooth_window=1, min_consistent_hits=2),
    )

    emitted = []
    for _ in range(10):
        frame = np.zeros((FEATURE_DIM,), dtype=np.float32)
        res = pipeline.step(frame, lambda _w: np.array([0.05, 0.90, 0.03, 0.02]))
        if res is not None:
            emitted.append(res)

    # Emitted exactly ONCE despite 10 continuous frames!
    assert len(emitted) == 1
    assert emitted[0].status == "known"
    assert emitted[0].label == "HELP"
