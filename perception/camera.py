"""Threaded camera source that always keeps only the latest frame."""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2

from common.config import CameraConfig
from common.interfaces import CameraSource


class ThreadedCamera(CameraSource):
    """A camera source backed by a background reader thread.

    The thread never queues frames. It always overwrites a single latest frame,
    so a slow consumer drops old frames instead of accumulating lag.
    """

    def __init__(self, cfg: CameraConfig) -> None:
        self.cfg = cfg
        self._cap: cv2.VideoCapture | None = None
        self._frame: Any = None
        self._ts: float = 0.0
        self._ok: bool = False
        self._blurry: bool = False
        self._sharpness: float = 0.0
        self._connected: bool = False
        self._reconnects: int = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._times: deque[float] = deque(maxlen=120)
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def _capture(self, target: Any, backend: str | None = None) -> cv2.VideoCapture | None:
        """Open a capture target with the best available backend."""
        backend = (backend or self.cfg.backend or "auto").lower()
        if not isinstance(target, int):
            preference = getattr(cv2, "CAP_GSTREAMER", cv2.CAP_ANY) if backend == "gstreamer" else cv2.CAP_ANY
            try:
                cap = cv2.VideoCapture(target, preference)
            except Exception:
                return None
            if not cap.isOpened():
                cap.release()
                return None
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            return cap
        if backend == "gstreamer":
            preferences = [getattr(cv2, "CAP_GSTREAMER", cv2.CAP_ANY)]
        elif backend == "dshow":
            preferences = [getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)]
        elif backend == "v4l2":
            preferences = [getattr(cv2, "CAP_V4L2", cv2.CAP_ANY)]
        else:
            preferences = [cv2.CAP_ANY]
            if sys.platform.startswith("win"):
                preferences.insert(0, getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY))
            elif sys.platform.startswith("linux"):
                preferences.insert(0, getattr(cv2, "CAP_V4L2", cv2.CAP_ANY))
        seen: set[int] = set()
        for preference in preferences:
            if preference in seen:
                continue
            seen.add(preference)
            try:
                cap = cv2.VideoCapture(target, preference)
            except Exception:
                cap = None
            if cap is not None and cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                return cap
            if cap is not None:
                cap.release()
        return None

    def _open_webcam(self, index: int) -> cv2.VideoCapture | None:
        """Open one webcam index and confirm a frame can be read."""
        cap = self._capture(index)
        if cap is None:
            return None
        try:
            ok, frame = cap.read()
            if ok and frame is not None and getattr(frame, "size", 0) > 0:
                return cap
        except Exception:
            pass
        cap.release()
        return None

    def _probe_webcam(self) -> cv2.VideoCapture | None:
        """Probe configured and common webcam indices."""
        start = self.cfg.index if self.cfg.index >= 0 else 0
        for index in range(start, start + max(1, self.cfg.probe_max)):
            cap = self._open_webcam(index)
            if cap is not None:
                return cap
        return None

    def _open_url(self, url: str, backend: str | None = None) -> cv2.VideoCapture | None:
        """Open an RTSP or MJPEG URL, optionally through a GStreamer pipeline."""
        if self.cfg.pipeline:
            return self._capture(self.cfg.pipeline, backend or "gstreamer")
        return self._capture(url, backend)

    def _open(self) -> cv2.VideoCapture | None:
        """Open the configured source, falling back automatically when needed."""
        if self.cfg.type == "auto":
            cap = self._probe_webcam()
            if cap is not None:
                return cap
            if self.cfg.file and Path(self.cfg.file).is_file():
                return self._capture(self.cfg.file)
            if self.cfg.url:
                return self._open_url(self.cfg.url)
            return None
        if self.cfg.type in ("rtsp", "mjpeg"):
            if not self.cfg.url:
                return None
            return self._open_url(self.cfg.url)
        if self.cfg.type == "file":
            if not self.cfg.file:
                return None
            return self._capture(self.cfg.file)
        if self.cfg.index < 0:
            return self._probe_webcam()
        return self._open_webcam(self.cfg.index)

    def _backoff(self, attempt: int) -> None:
        """Sleep with capped exponential backoff based on the config."""
        delay = min(self.cfg.reconnect_s * (2 ** max(attempt - 1, 0)), 30.0)
        self._stop.wait(delay)

    def _run(self) -> None:
        """Continuously read frames until stop is set."""
        attempt = 0
        while not self._stop.is_set():
            if self._cap is None:
                self._cap = self._open()
                if self._cap is None:
                    attempt += 1
                    self._reconnects += 1
                    self._backoff(attempt)
                    continue
                attempt = 0
            started = time.perf_counter()
            ok, frame = self._cap.read()
            if not ok or frame is None:
                if self.cfg.type == "file":
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self._cap.release()
                self._cap = None
                self._connected = False
                attempt += 1
                self._reconnects += 1
                self._backoff(attempt)
                continue
            if self.cfg.type == "file":
                total = self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
                pos = self._cap.get(cv2.CAP_PROP_POS_FRAMES)
                if total and pos >= total - 1:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            sharpness = self.sharpness(frame)
            blurry = sharpness < self.cfg.blur_threshold
            ts = time.time()
            with self._lock:
                self._frame = frame
                self._ts = ts
                self._ok = True
                self._blurry = blurry
                self._sharpness = sharpness
                self._connected = True
                self._times.append(ts)
            if self.cfg.type == "file" and self.cfg.target_fps > 0:
                interval = 1.0 / self.cfg.target_fps
                elapsed = time.perf_counter() - started
                if elapsed < interval:
                    self._stop.wait(interval - elapsed)

    def sharpness(self, frame: Any) -> float:
        """Return the variance of the Laplacian, a blur indicator."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape[:2]
        longest = max(height, width, 1)
        if longest > self.cfg.blur_downscale:
            scale = self.cfg.blur_downscale / longest
            gray = cv2.resize(gray, None, fx=scale, fy=scale)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def read(self) -> tuple[bool, Any, float]:
        """Return the latest frame without blocking. Do not mutate the frame."""
        with self._lock:
            return self._ok, self._frame, self._ts

    @property
    def fps(self) -> float:
        """Measured frames per second over the recent window."""
        with self._lock:
            times = list(self._times)
        if len(times) < 2:
            return 0.0
        span = times[-1] - times[0]
        if span <= 0:
            return 0.0
        return (len(times) - 1) / span

    @property
    def frame_age_s(self) -> float:
        """Age of the latest frame in seconds, or infinity if none yet."""
        with self._lock:
            ts = self._ts
            ok = self._ok
        if not ok:
            return float("inf")
        return max(0.0, time.time() - ts)

    @property
    def is_blurry(self) -> bool:
        """Whether the latest frame was tagged blurry."""
        with self._lock:
            return self._blurry

    @property
    def last_sharpness(self) -> float:
        """Sharpness score of the latest frame."""
        with self._lock:
            return self._sharpness

    def health(self) -> dict[str, Any]:
        """Return a compact status dict for the API health endpoint."""
        return {
            "connected": self._connected,
            "fps": round(self.fps, 2),
            "frame_age_s": round(self.frame_age_s, 3),
            "blurry": self.is_blurry,
            "sharpness": round(self.last_sharpness, 2),
            "reconnects": self._reconnects,
        }

    def close(self) -> None:
        """Stop the reader thread and release the capture."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._connected = False

    def __enter__(self) -> "ThreadedCamera":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def create_camera(cfg: CameraConfig) -> ThreadedCamera:
    """Create the concrete camera source for a config."""
    return ThreadedCamera(cfg)
