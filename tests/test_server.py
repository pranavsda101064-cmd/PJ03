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
    monkeypatch.setattr(server, "_is_remote_perception", lambda: False)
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


def test_upload_forwards_to_remote_perception(monkeypatch, tmp_path):
    captured = {}

    def fake_save(name, data):
        path = tmp_path / "picture.jpg"
        path.write_bytes(data)
        return path

    def fake_forward(path, note):
        captured["path"] = path
        captured["note"] = note
        return {
            "source": {"type": "file", "file": path.name},
            "file": path.name,
            "path": "/jetson/uploads/" + path.name,
            "note": note,
        }, None

    monkeypatch.setattr(server, "save_upload", fake_save)
    monkeypatch.setattr(server, "_is_remote_perception", lambda: True)
    monkeypatch.setattr(server, "_forward_upload", fake_forward)
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    response = client.post(
        "/api/upload",
        files={"file": ("elephant.jpg", buffer.tobytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    assert captured["path"].suffix == ".mp4"
    assert captured["path"].is_file()
    assert response.json()["path"].startswith("/jetson/uploads/")


def test_source_presets(monkeypatch):
    captured = {}

    def fake_switch(payload):
        captured.update(payload)
        return {"type": payload.get("type")}, None

    monkeypatch.setattr(server, "_switch_source", fake_switch)
    response = client.post("/api/source", json={"preset": "webcam"})
    assert response.status_code == 200
    assert captured["type"] == "webcam"


class FakeResponse:
    def __init__(self, payload=None, status_code=200, content=b"", headers=None):
        self._payload = payload
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}
        self.text = ""

    def json(self):
        if self._payload is None:
            raise ValueError("no json body")
        return self._payload


def install_fake_client(monkeypatch, handler):
    calls = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, **kwargs):
            calls.append(("GET", url, kwargs))
            return handler("GET", url, kwargs)

        def post(self, url, **kwargs):
            calls.append(("POST", url, kwargs))
            return handler("POST", url, kwargs)

    monkeypatch.setattr(server.httpx, "Client", FakeClient)
    return calls


def test_analyze_proxies_to_perception_jobs(monkeypatch):
    def handler(method, url, kwargs):
        assert method == "POST"
        assert url.endswith("/jobs")
        body = kwargs["json"]
        assert body["path"] == "D:/media/clip.mp4"
        return FakeResponse(
            {"id": "job-1", "kind": "video", "path": body["path"], "status": "queued"}
        )

    calls = install_fake_client(monkeypatch, handler)
    response = client.post("/api/analyze", json={"path": "D:/media/clip.mp4"})
    assert response.status_code == 200
    assert response.json()["id"] == "job-1"
    assert response.json()["status"] == "queued"
    assert len(calls) == 1


def test_analyze_rejects_blank_path(monkeypatch):
    def handler(method, url, kwargs):
        raise AssertionError("should not call perception")

    install_fake_client(monkeypatch, handler)
    response = client.post("/api/analyze", json={"path": "   "})
    assert response.status_code == 400


def test_job_proxy_returns_status(monkeypatch):
    def handler(method, url, kwargs):
        assert method == "GET"
        assert url.endswith("/jobs/job-1")
        return FakeResponse(
            {
                "id": "job-1",
                "kind": "video",
                "path": "clip.mp4",
                "status": "done",
                "progress": 1.0,
                "frames": 90,
            }
        )

    calls = install_fake_client(monkeypatch, handler)
    response = client.get("/api/jobs/job-1")
    assert response.status_code == 200
    assert response.json()["status"] == "done"
    assert calls[0][1].endswith("/jobs/job-1")


def test_ui_pending_proxies_actions(monkeypatch):
    def handler(method, url, kwargs):
        assert method == "GET"
        assert url.endswith("/ui/pending")
        return FakeResponse(
            {"actions": [{"type": "open_panel", "payload": {"panel": "report"}}]}
        )

    install_fake_client(monkeypatch, handler)
    response = client.get("/api/ui/pending")
    assert response.status_code == 200
    actions = response.json()["actions"]
    assert actions[0]["type"] == "open_panel"
    assert actions[0]["payload"]["panel"] == "report"


def test_voice_proxy_forwards_upload(monkeypatch):
    seen = {}

    def handler(method, url, kwargs):
        assert method == "POST"
        assert url.endswith("/voice")
        seen["files"] = kwargs["files"]
        return FakeResponse(
            {
                "transcript": "hello",
                "reply": "hi there",
                "tools": [],
                "audio_base64": "",
                "audio_mime": "audio/wav",
            }
        )

    install_fake_client(monkeypatch, handler)
    response = client.post(
        "/api/voice",
        files={"file": ("voice.webm", b"audio-bytes", "audio/webm")},
    )
    assert response.status_code == 200
    assert response.json()["transcript"] == "hello"
    assert seen["files"]["file"][1] == b"audio-bytes"
