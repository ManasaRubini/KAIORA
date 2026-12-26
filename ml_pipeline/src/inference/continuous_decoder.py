"""Continuous ISL prediction stabilization, boundary baseline, and unknown-sign handling.

Combines:
1. Motion-based baseline sign boundary detection (hysteresis state machine).
   NOTE: Motion pauses alone are a baseline heuristic — NOT guaranteed linguistic
   sign boundaries. Evaluate against annotated continuous data (e.g., ISL-CSLTR).
2. Uncertainty & unknown-sign evaluation (`known` | `uncertain` | `unknown`).
   NOTE: Softmax probability alone does NOT prove correctness; thresholds must be
   calibrated against validation and out-of-distribution (OOD) sequences.
3. Adaptive temporal smoothing, consensus check, cooldown & duplicate suppression.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from src.inference.sequence_buffer import RollingSequenceBuffer
from src.landmarks.schema import (
    FEATURE_DIM,
    LEFT_HAND_SLICE,
    PRESENCE_SLICE,
    RIGHT_HAND_SLICE,
)


@dataclass
class PredictionDecision:
    """Structured output returned by the continuous inference pipeline."""

    status: str  # "known" | "uncertain" | "unknown"
    label: str | None
    confidence: float
    margin: float
    entropy: float
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    requires_confirmation: bool = True
    boundary_detected: bool = False


def compute_step_hand_motion(prev_frame: np.ndarray | None, curr_frame: np.ndarray) -> float:
    """Compute normalized L2 hand displacement between two consecutive (217,) frames."""
    if prev_frame is None:
        return 0.0
    total = 0.0
    parts = 0
    for presence_offset, hand_slice in (
        (0, LEFT_HAND_SLICE),
        (1, RIGHT_HAND_SLICE),
    ):
        has_prev = prev_frame[PRESENCE_SLICE.start + presence_offset] > 0.5
        has_curr = curr_frame[PRESENCE_SLICE.start + presence_offset] > 0.5
        if has_prev and has_curr:
            total += float(np.linalg.norm(curr_frame[hand_slice] - prev_frame[hand_slice]))
            parts += 1
    return total / parts if parts > 0 else 0.0


class MotionBoundaryDetector:
    """Simple hysteresis baseline detecting candidate pauses after active signing motion."""

    def __init__(
        self,
        active_threshold: float = 0.35,
        idle_threshold: float = 0.15,
        idle_frames_to_close: int = 8,
    ) -> None:
        if idle_threshold >= active_threshold:
            raise ValueError("idle_threshold must be strictly less than active_threshold.")
        if idle_frames_to_close < 1:
            raise ValueError("idle_frames_to_close must be >= 1.")
        self.active_threshold = active_threshold
        self.idle_threshold = idle_threshold
        self.idle_frames_to_close = idle_frames_to_close

        self.in_active_sign = False
        self._idle_streak = 0
        self._prev_frame: np.ndarray | None = None

    def update(self, frame_features: np.ndarray) -> bool:
        """Feed one normalized frame; return True when a candidate sign boundary closes."""
        motion = compute_step_hand_motion(self._prev_frame, frame_features)
        self._prev_frame = frame_features
        return self.update_motion_value(motion)

    def update_motion_value(self, motion: float) -> bool:
        """Update state machine directly from a precomputed motion score."""
        if not self.in_active_sign:
            if motion >= self.active_threshold:
                self.in_active_sign = True
                self._idle_streak = 0
            return False

        if motion < self.idle_threshold:
            self._idle_streak += 1
            if self._idle_streak >= self.idle_frames_to_close:
                self.in_active_sign = False
                self._idle_streak = 0
                return True
        else:
            self._idle_streak = 0
        return False

    def reset(self) -> None:
        self.in_active_sign = False
        self._idle_streak = 0
        self._prev_frame = None


def _normalized_entropy(probs: np.ndarray) -> float:
    eps = 1e-12
    p = np.clip(probs, eps, 1.0)
    p = p / np.sum(p)
    num_classes = len(p)
    if num_classes <= 1:
        return 0.0
    raw = -float(np.sum(p * np.log(p)))
    return float(raw / np.log(num_classes))


def classify_prediction(
    probs: np.ndarray,
    ordered_labels: list[str],
    high_conf_threshold: float = 0.75,
    unknown_threshold: float = 0.45,
    min_margin: float = 0.20,
    max_entropy: float = 0.65,
    top_k: int = 3,
) -> PredictionDecision:
    """Classify a probability vector into `known`, `uncertain`, or `unknown`.

    Never forces low-confidence/OOD inputs into a known sign label.
    """
    p = np.asarray(probs, dtype=np.float32)
    if p.ndim != 1 or len(p) != len(ordered_labels) or len(p) == 0:
        raise ValueError("probs length must match non-empty ordered_labels.")
    if not np.all(np.isfinite(p)):
        raise ValueError("probs contains NaN or Inf values.")

    total = float(np.sum(p))
    if total <= 0.0:
        return PredictionDecision(
            status="unknown",
            label=None,
            confidence=0.0,
            margin=0.0,
            entropy=1.0,
        )
    p = p / total

    order = np.argsort(p)[::-1]
    top1_idx = int(order[0])
    top1_prob = float(p[top1_idx])
    top2_prob = float(p[int(order[1])]) if len(order) > 1 else 0.0
    margin = top1_prob - top2_prob
    entropy = _normalized_entropy(p)

    alternatives = [
        {"label": ordered_labels[int(idx)], "confidence": round(float(p[int(idx)]), 4)}
        for idx in order[: min(top_k, len(order))]
    ]

    if top1_prob < unknown_threshold:
        return PredictionDecision(
            status="unknown",
            label=None,
            confidence=round(top1_prob, 4),
            margin=round(margin, 4),
            entropy=round(entropy, 4),
            alternatives=alternatives,
            requires_confirmation=True,
        )

    if top1_prob >= high_conf_threshold and margin >= min_margin and entropy <= max_entropy:
        return PredictionDecision(
            status="known",
            label=ordered_labels[top1_idx],
            confidence=round(top1_prob, 4),
            margin=round(margin, 4),
            entropy=round(entropy, 4),
            alternatives=alternatives,
            requires_confirmation=True,
        )

    return PredictionDecision(
        status="uncertain",
        label=ordered_labels[top1_idx],
        confidence=round(top1_prob, 4),
        margin=round(margin, 4),
        entropy=round(entropy, 4),
        alternatives=alternatives,
        requires_confirmation=True,
    )


class TemporalPredictionSmoother:
    """Smooths overlapping window probabilities and suppresses duplicate sign emissions."""

    def __init__(
        self,
        ordered_labels: list[str],
        smooth_window: int = 3,
        min_consistent_hits: int = 2,
        cooldown_predictions: int = 2,
        high_conf_threshold: float = 0.75,
        unknown_threshold: float = 0.45,
        min_margin: float = 0.20,
        max_entropy: float = 0.65,
    ) -> None:
        if smooth_window < 1:
            raise ValueError("smooth_window must be >= 1.")
        if min_consistent_hits < 1:
            raise ValueError("min_consistent_hits must be >= 1.")

        self.ordered_labels = ordered_labels
        self.smooth_window = smooth_window
        self.min_consistent_hits = min_consistent_hits
        self.cooldown_predictions = cooldown_predictions
        self.thresholds = {
            "high_conf_threshold": high_conf_threshold,
            "unknown_threshold": unknown_threshold,
            "min_margin": min_margin,
            "max_entropy": max_entropy,
        }

        self._prob_history: deque[np.ndarray] = deque(maxlen=smooth_window)
        self._label_history: deque[str | None] = deque(maxlen=min_consistent_hits)
        self._last_emitted_label: str | None = None
        self._cooldown_remaining = 0

    def update(self, probs: np.ndarray, boundary_detected: bool = False) -> PredictionDecision | None:
        """Ingest one window's softmax vector; return a decision only when stable & non-duplicate."""
        arr = np.asarray(probs, dtype=np.float32)
        self._prob_history.append(arr)
        avg_probs = np.mean(np.stack(list(self._prob_history), axis=0), axis=0)

        decision = classify_prediction(avg_probs, self.ordered_labels, **self.thresholds)
        decision.boundary_detected = boundary_detected

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        if decision.status == "unknown":
            self._label_history.append(None)
            self._last_emitted_label = None
            return decision if boundary_detected else None

        self._label_history.append(decision.label)
        if len(self._label_history) < self.min_consistent_hits:
            return None

        all_match = all(lbl == decision.label for lbl in self._label_history)
        if not all_match:
            return None

        # Duplicate suppression: ignore repeating the exact same active sign unless cooldown cleared
        # or a sign boundary reset occurred.
        if decision.label == self._last_emitted_label and not boundary_detected:
            if self._cooldown_remaining > 0:
                return None
            return None

        self._last_emitted_label = decision.label
        self._cooldown_remaining = self.cooldown_predictions
        if boundary_detected:
            self.reset_after_boundary()
        return decision

    def reset_after_boundary(self) -> None:
        """Clear rolling history after a confirmed candidate sign boundary."""
        self._prob_history.clear()
        self._label_history.clear()
        self._last_emitted_label = None


class ContinuousPredictionPipeline:
    """Connects rolling buffer + motion boundary baseline + smoother for continuous input."""

    def __init__(
        self,
        ordered_labels: list[str],
        window_size: int = 30,
        stride: int = 5,
        feature_dim: int = FEATURE_DIM,
        boundary_detector: MotionBoundaryDetector | None = None,
        smoother: TemporalPredictionSmoother | None = None,
    ) -> None:
        self.buffer = RollingSequenceBuffer(
            window_size=window_size, stride=stride, feature_dim=feature_dim
        )
        self.boundary = boundary_detector or MotionBoundaryDetector()
        self.smoother = smoother or TemporalPredictionSmoother(ordered_labels=ordered_labels)

    def step(
        self,
        frame_features: np.ndarray,
        predict_proba_fn: Callable[[np.ndarray], np.ndarray],
    ) -> PredictionDecision | None:
        """Process one normalized frame and optionally emit a stabilized prediction."""
        boundary_closed = self.boundary.update(frame_features)
        self.buffer.push(frame_features)

        if not self.buffer.is_ready_to_predict():
            if boundary_closed:
                self.smoother.reset_after_boundary()
            return None

        window = self.buffer.pop_window()
        probs = predict_proba_fn(window)
        return self.smoother.update(probs, boundary_detected=boundary_closed)
