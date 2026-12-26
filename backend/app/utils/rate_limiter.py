"""Thread-safe in-memory sliding-window rate limiter (zero external dependencies)."""

from __future__ import annotations

import math
import threading
import time
from collections import deque


class InMemoryRateLimiter:
    """Tracks recent request timestamps per (scope, key) within a sliding window.

    Suitable for single-process local development and academic prototypes.
    A multi-process production deployment should replace this with a shared store.
    """

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, str], deque[float]] = {}

    def allow(
        self,
        scope: str,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        """Check and record an attempt.

        Returns (allowed, retry_after_seconds).
        """
        if limit <= 0 or window_seconds <= 0:
            raise ValueError("limit and window_seconds must be positive integers.")

        now = self._clock()
        cutoff = now - window_seconds
        bucket_key = (scope, key)

        with self._lock:
            bucket = self._buckets.setdefault(bucket_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                retry_after = max(1, math.ceil(window_seconds - (now - bucket[0])))
                return False, retry_after

            bucket.append(now)
            return True, 0
