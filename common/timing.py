"""Timing utilities for frame rate, elapsed time, and latency tracking."""

import time
from collections import deque
from statistics import mean as _mean


class FPSMeter:
    """Track smoothed frames per second over a moving window."""

    def __init__(self, window: int = 30) -> None:
        """Initialize with a window size."""
        self.window = max(1, window)
        self._times: deque[float] = deque(maxlen=self.window)
        self._fps: float = 0.0

    def tick(self) -> float:
        """Record a frame timestamp and return the current smoothed FPS."""
        now = time.perf_counter()
        self._times.append(now)
        if len(self._times) >= 2:
            span = self._times[-1] - self._times[0]
            if span > 0.0:
                self._fps = (len(self._times) - 1) / span
        return self._fps

    @property
    def fps(self) -> float:
        """Return the latest smoothed FPS value."""
        return self._fps

    def reset(self) -> None:
        """Clear recorded timestamps and FPS."""
        self._times.clear()
        self._fps = 0.0


class Stopwatch:
    """Measure wall clock time, optionally as a context manager."""

    def __init__(self, name: str = "timer") -> None:
        """Initialize the stopwatch with a label."""
        self.name = name
        self._start: float | None = None
        self._end: float | None = None

    def __enter__(self) -> "Stopwatch":
        """Start timing."""
        self._start = time.perf_counter()
        self._end = None
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Stop timing."""
        self._end = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        """Return elapsed time in milliseconds."""
        if self._start is None:
            return 0.0
        end = self._end if self._end is not None else time.perf_counter()
        return (end - self._start) * 1000.0


class LatencyTracker:
    """Collect latency samples and compute summary statistics."""

    def __init__(self, window: int = 50) -> None:
        """Initialize with a window size."""
        self.window = max(1, window)
        self._samples: deque[float] = deque(maxlen=self.window)

    def add(self, ms: float) -> None:
        """Record a latency sample in milliseconds."""
        self._samples.append(float(ms))

    def percentile(self, p: float) -> float:
        """Return the p-th percentile (0 to 100) of the window."""
        if not self._samples:
            return 0.0
        ordered = sorted(self._samples)
        if len(ordered) == 1:
            return ordered[0]
        rank = (max(0.0, min(100.0, p)) / 100.0) * (len(ordered) - 1)
        lower = int(rank)
        upper = min(lower + 1, len(ordered) - 1)
        weight = rank - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    @property
    def mean(self) -> float:
        """Return the mean latency of the window."""
        return _mean(self._samples) if self._samples else 0.0
