"""Tests for the perception HTTP and websocket API."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from common.schemas import Event, State, Track, ZoneSummary
from perception.api import create_app

DOOR = [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]
EVENT = Event(id="e1", ts=10.0, type="person_enter", track_id=1, label="person", zone="door")


class FakePipeline:
    def __init__(self):
        self.state = State(
            ts=1.0,
            fps=12.5,
            latency_ms=40.0,
            tracks=[Track(track_id=1, label="person", conf=0.9, box=[1, 2, 3, 4], zone="door")],
            admin_present=True,
            zones={"door": ZoneSummary(count=1, labels=["person"])},
            last_events=[EVENT],
        )
        self.events = [EVENT]
        self.zones = {"door": DOOR}
        self.evidence = None
        self.source = {"type": "file", "file": "sample.mp4"}
        self._jpeg = cv2.imencode(".jpg", np.zeros((8, 8, 3), dtype=np.uint8))[1].tobytes()

    def health(self):
        return {"status": "ok", "fps": 12.5, "uptime_s": 1.0}

    def get_state(self):
        return self.state

    def snapshot(self, annotated=False):
        return self._jpeg

    def get_events(self, since=0.0, limit=100):
        return [event for event in self.events if event.ts > since][-limit:]

    def get_zones(self):
        return dict(self.zones)

    def set_zones(self, zones):
        self.zones = dict(zones)
        return self.zones

    def evidence_file(self, name):
        if self.evidence is not None and name == "ev.jpg":
            return self.evidence
        return None

    def get_source(self):
        return dict(self.source)

    def set_source(self, source):
        self.source = {**self.source, **source}
        return dict(self.source)


def make_client():
    app = create_app(FakePipeline(), "test-token")
    return TestClient(app), {"Authorization": "Bearer test-token"}


def test_requires_token():
    client, _ = make_client()
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_health_and_state():
    client, headers = make_client()
    health = client.get("/health", headers=headers)
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    state = client.get("/state", headers=headers)
    assert state.status_code == 200
    assert state.json()["admin_present"] is True


def test_snapshot_jpeg():
    client, headers = make_client()
    response = client.get("/snapshot?annotated=1", headers=headers)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content[:2] == b"\xff\xd8"


def test_events_endpoint():
    client, headers = make_client()
    response = client.get("/events?since=0&limit=10", headers=headers)
    assert response.status_code == 200
    payload = response.json()
    assert len(payload) == 1
    assert payload[0]["type"] == "person_enter"


def test_zones_get_and_post():
    client, headers = make_client()
    zones = client.get("/zones", headers=headers).json()["zones"]
    assert "door" in zones
    new = {"front": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3]]}
    response = client.post("/zones", json=new, headers=headers)
    assert response.status_code == 200
    assert "front" in response.json()["zones"]
    bad = client.post("/zones", json={"x": [[0, 0], [1, 1]]}, headers=headers)
    assert bad.status_code == 400


def test_websocket_receives_event_fast():
    client, _ = make_client()
    with client.websocket_connect("/events/stream?token=test-token&since=0") as websocket:
        started = time.perf_counter()
        payload = websocket.receive_json()
        elapsed = time.perf_counter() - started
    assert payload["type"] == "person_enter"
    assert elapsed < 0.5


def test_websocket_rejects_bad_token():
    client, _ = make_client()
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/events/stream?token=nope"):
            pass


def test_evidence_endpoint(tmp_path):
    pipeline = FakePipeline()
    file = tmp_path / "ev.jpg"
    file.write_bytes(b"\xff\xd8evidence")
    pipeline.evidence = file
    client = TestClient(create_app(pipeline, "test-token"))
    headers = {"Authorization": "Bearer test-token"}
    response = client.get("/evidence/ev.jpg", headers=headers)
    assert response.status_code == 200
    assert response.content[:2] == b"\xff\xd8"
    assert client.get("/evidence/missing.jpg", headers=headers).status_code == 404


def test_source_get_and_post():
    client, headers = make_client()
    current = client.get("/source", headers=headers)
    assert current.status_code == 200
    assert current.json()["source"]["type"] == "file"
    changed = client.post(
        "/source",
        json={"type": "rtsp", "url": "rtsp://127.0.0.1:8554/live"},
        headers=headers,
    )
    assert changed.status_code == 200
    assert changed.json()["source"]["type"] == "rtsp"
    invalid = client.post("/source", json={"type": "bogus"}, headers=headers)
    assert invalid.status_code == 422
