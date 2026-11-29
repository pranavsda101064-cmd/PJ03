"""Tests for the threaded camera source."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import pytest

from common.config import CameraConfig
from perception.camera import ThreadedCamera


def _fourcc(code: str) -> int:
    if hasattr(cv2, "VideoWriter_fourcc"):
        return cv2.VideoWriter_fourcc(*code)
    return cv2.VideoWriter.fourcc(*code)


def make_video(path: Path, frames: int = 60, fps: int = 30, size: tuple[int, int] = (320, 240)) -> Path:
    writer = cv2.VideoWriter(str(path), _fourcc("MJPG"), float(fps), size)
    if not writer.isOpened():
        pytest.skip("video writer codec unavailable")
    rng = np.random.default_rng(0)
    for i in range(frames):
        frame = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + i * 2, 10), (60 + i * 2, 80), (0, 255, 0), 2)
        writer.write(frame)
    writer.release()
    return path


def wait_for(predicate, timeout: float = 5.0, interval: float = 0.02) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def test_file_camera_streams_latest_frame(tmp_path):
    video = make_video(tmp_path / "sample.avi")
    cfg = CameraConfig(type="file", file=str(video), target_fps=30, reconnect_s=0.1, blur_threshold=10.0)
    cam = ThreadedCamera(cfg)
    try:
        assert wait_for(lambda: cam.read()[0])
        ok, frame, ts = cam.read()
        assert ok
        assert frame is not None and frame.shape[2] == 3
        assert ts > 0
        assert wait_for(lambda: cam.fps > 0)
        assert cam.frame_age_s < 1.0
        assert not cam.is_blurry
        health = cam.health()
        assert health["connected"] is True
        assert health["reconnects"] == 0
    finally:
        cam.close()


def test_sharpness_separates_flat_and_textured(tmp_path):
    video = make_video(tmp_path / "sharp.avi")
    cfg = CameraConfig(type="file", file=str(video), reconnect_s=0.1)
    cam = ThreadedCamera(cfg)
    try:
        flat = np.full((240, 320, 3), 128, dtype=np.uint8)
        noisy = np.random.default_rng(1).integers(0, 255, (240, 320, 3), dtype=np.uint8)
        assert cam.sharpness(flat) < cam.sharpness(noisy)
        assert cam.sharpness(flat) < 10.0
    finally:
        cam.close()


def test_reconnect_after_failed_open(monkeypatch, tmp_path):
    video = make_video(tmp_path / "reconnect.avi")
    real_capture = cv2.VideoCapture
    calls = {"n": 0}

    def fake_open(self):
        calls["n"] += 1
        if calls["n"] < 3:
            return None
        return real_capture(str(video))

    monkeypatch.setattr(ThreadedCamera, "_open", fake_open)
    cfg = CameraConfig(type="file", file=str(video), target_fps=30, reconnect_s=0.02)
    cam = ThreadedCamera(cfg)
    try:
        assert wait_for(lambda: cam.read()[0])
        assert cam.health()["reconnects"] >= 2
    finally:
        cam.close()


def test_memory_stable_while_streaming(tmp_path):
    video = make_video(tmp_path / "memory.avi", frames=90)
    cfg = CameraConfig(type="file", file=str(video), target_fps=60, reconnect_s=0.1)
    cam = ThreadedCamera(cfg)
    proc = psutil.Process()
    try:
        assert wait_for(lambda: cam.read()[0])
        baseline = proc.memory_info().rss
        deadline = time.time() + 2.0
        reads = 0
        while time.time() < deadline:
            cam.read()
            reads += 1
            time.sleep(0.01)
        growth = proc.memory_info().rss - baseline
        assert reads > 10
        assert growth < 80 * 1024 * 1024
    finally:
        cam.close()


def test_close_stops_thread(tmp_path):
    video = make_video(tmp_path / "close.avi")
    cam = ThreadedCamera(CameraConfig(type="file", file=str(video), reconnect_s=0.1))
    try:
        assert wait_for(lambda: cam.read()[0])
    finally:
        cam.close()
    assert not cam._thread.is_alive()
    assert cam.health()["connected"] is False


def test_webcam_optional():
    probe = cv2.VideoCapture(0)
    available = probe.isOpened()
    probe.release()
    if not available:
        pytest.skip("no webcam available")
    cam = ThreadedCamera(CameraConfig(type="webcam", index=0, reconnect_s=0.1))
    try:
        assert wait_for(lambda: cam.read()[0], timeout=5.0)
    finally:
        cam.close()

def test_auto_camera_falls_back_to_file(tmp_path, monkeypatch):
    video = make_video(tmp_path / "auto.avi")
    monkeypatch.setattr(ThreadedCamera, "_probe_webcam", lambda self: None)
    cfg = CameraConfig(type="auto", file=str(video), target_fps=30, reconnect_s=0.1)
    cam = ThreadedCamera(cfg)
    try:
        assert wait_for(lambda: cam.read()[0])
        assert cam.read()[1] is not None
        assert wait_for(lambda: cam.health()["connected"])
    finally:
        cam.close()