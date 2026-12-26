"""Rolling sequence buffer and sliding-window utilities for continuous ISL recognition.

Prevents frame-by-frame isolated classification by grouping continuous landmark
streams into overlapping fixed-length temporal windows (W, 217).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from src.landmarks.schema import FEATURE_DIM


class RollingSequenceBuffer:
    """Fixed-size FIFO buffer yielding temporal windows every `stride` new frames."""

    def __init__(
        self,
        window_size: int = 30,
        stride: int = 5,
        feature_dim: int = FEATURE_DIM,
    ) -> None:
        if window_size < 2:
            raise ValueError(f"window_size must be >= 2, got {window_size}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if feature_dim < 1:
            raise ValueError(f"feature_dim must be >= 1, got {feature_dim}")

        self.window_size = int(window_size)
        self.stride = int(stride)
        self.feature_dim = int(feature_dim)

        self._buffer: deque[np.ndarray] = deque(maxlen=self.window_size)
        self._frames_since_emit = 0
        self._has_emitted_once = False

    @property
    def fill_count(self) -> int:
        return len(self._buffer)

    @property
    def is_full(self) -> bool:
        return len(self._buffer) == self.window_size

    def push(self, frame_features: np.ndarray) -> None:
        """Append one normalized frame vector `(feature_dim,)` to the rolling buffer."""
        arr = np.asarray(frame_features, dtype=np.float32)
        if arr.shape != (self.feature_dim,):
            raise ValueError(
                f"Expected frame feature shape ({self.feature_dim},), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Frame feature vector contains NaN or Inf values.")

        self._buffer.append(arr)
        self._frames_since_emit += 1

    def is_ready_to_predict(self) -> bool:
        """Return True when the buffer is full and `stride` frames arrived since last emit."""
        if not self.is_full:
            return False
        if not self._has_emitted_once:
            return True
        return self._frames_since_emit >= self.stride

    def pop_window(self) -> np.ndarray:
        """Return the current `(window_size, feature_dim)` window and reset stride counter."""
        if not self.is_full:
            raise RuntimeError(
                f"Buffer is not full yet ({self.fill_count}/{self.window_size} frames)."
            )
        self._has_emitted_once = True
        self._frames_since_emit = 0
        return np.stack(list(self._buffer), axis=0).astype(np.float32)

    def reset(self) -> None:
        self._buffer.clear()
        self._frames_since_emit = 0
        self._has_emitted_once = False


def extract_sliding_windows(
    sequence: np.ndarray,
    window_size: int = 30,
    stride: int = 10,
    pad_short: bool = True,
    include_tail: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice a `(T, D)` landmark sequence into `(N, window_size, D)` windows.

    Also returns a boolean `valid_masks` array of shape `(N, window_size)` where
    `True` marks real captured frames and `False` marks zero-padded positions.
    """
    if sequence.ndim != 2:
        raise ValueError(f"Expected 2D sequence (T, D), got shape {sequence.shape}")
    if window_size < 2:
        raise ValueError(f"window_size must be >= 2, got {window_size}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    seq = np.asarray(sequence, dtype=np.float32)
    num_frames, feat_dim = seq.shape
    if num_frames == 0:
        return (
            np.zeros((0, window_size, feat_dim), dtype=np.float32),
            np.zeros((0, window_size), dtype=bool),
        )

    if num_frames < window_size:
        if not pad_short:
            return (
                np.zeros((0, window_size, feat_dim), dtype=np.float32),
                np.zeros((0, window_size), dtype=bool),
            )
        padded = np.zeros((window_size, feat_dim), dtype=np.float32)
        mask = np.zeros((window_size,), dtype=bool)
        padded[:num_frames] = seq
        mask[:num_frames] = True
        return padded[np.newaxis, ...], mask[np.newaxis, ...]

    starts = list(range(0, num_frames - window_size + 1, stride))
    last_possible = num_frames - window_size
    if include_tail and starts[-1] != last_possible:
        starts.append(last_possible)

    windows = np.stack([seq[s : s + window_size] for s in starts], axis=0).astype(np.float32)
    masks = np.ones((len(starts), window_size), dtype=bool)
    return windows, masks
