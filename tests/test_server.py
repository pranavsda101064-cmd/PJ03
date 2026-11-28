"""Tests for the FastAPI HTML dashboard server."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from dashboard import server

client = TestClient(server.app)


def fourcc(code: str) -> int:
    if hasattr(cv2, "VideoWriter_fourcc"):
        return cv2.VideoWriter_fourcc(*code)
    return cv2.VideoWriter.fourcc(*code)


def test_index_and_health():
    index = client.get("/")
    assert index.status_code == 200
    assert "PJ03" in index.text
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"


def test_benchmarks_endpoint():
    response = client.get("/api/benchmarks")
    assert response.status_code == 200
    assert "perception" in response.json()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not available")
def test_transcode_video(tmp_path):
    source = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(source), fourcc("MJPG"), 10.0, (64, 48))
    assert writer.isOpened()
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    for index in range(10):
        frame[:] = (index * 10, 40, 80)
        writer.write(frame)
    writer.release()
    output, error = server._transcode_video(source)
    assert error is None
    assert output.is_file()
    assert output.suffix == ".mp4"
    assert output.stat().st_size > 0


def test_upload_image_switches_source(monkeypatch, tmp_path):
    captured = {}

    def fake_save(name, data):
        path = tmp_path / "picture.jpg"
        path.write_bytes(data)
        return path

    def fake_switch(payload):
        captured.update(payload)
        return {"type": "file", "file": payload.get("path")}, None

    monkeypatch.setattr(server, "save_upload", fake_save)
    monkeypatch.setattr(server, "_switch_source", fake_switch)
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    response = client.post(
        "/api/upload",
        files={"file": ("elephant.jpg", buffer.tobytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    assert captured["type"] == "file"
    assert str(captured["path"]).endswith(".mp4")
    assert Path(captured["path"]).is_file()


def test_source_presets(monkeypatch):
    captured = {}

    def fake_switch(payload):
        captured.update(payload)
        return {"type": payload.get("type")}, None

    monkeypatch.setattr(server, "_switch_source", fake_switch)
    response = client.post("/api/source", json={"preset": "webcam"})
    assert response.status_code == 200
    assert captured["type"] == "webcam"
