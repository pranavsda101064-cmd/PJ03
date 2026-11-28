"""Tests for the wired perception pipeline."""

from __future__ import annotations

import time

import numpy as np
import pytest

from common.config import load_perception
from common.schemas import FaceResult, PoseResult, Track
from perception.events import EventEngine
from perception.pipeline import PerceptionPipeline

DOOR = [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]


class FakeCamera:
    def __init__(self, frame):
        self.frame = frame

    def read(self):
        return True, self.frame, 1.0

    def health(self):
        return {"connected": True, "fps": 10.0, "frame_age_s": 0.0}

    def close(self):
        pass


class FakeTracker:
    def __init__(self, tracks):
        self.tracks = tracks

    def update(self, detections, frame):
        return list(self.tracks)


class FakeFace:
    def __init__(self):
        self.calls = 0

    def identify(self, frame, person_boxes):
        self.calls += 1
        return [FaceResult(track_id=track_id, is_admin=True, score=0.9) for track_id, _ in person_boxes]


class FakePose:
    def estimate(self, frame, person_boxes):
        return [PoseResult(track_id=track_id, posture="standing", gesture=None) for track_id, _ in person_boxes]


def build(tmp_path):
    cfg = load_perception()
    cfg.zones = {"door": DOOR}
    events_cfg = cfg.events.model_copy(
        update={"debounce_frames": 1, "save_clips": False, "evidence_dir": str(tmp_path)}
    )
    engine = EventEngine(events_cfg, cfg.zones)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    track = Track(track_id=1, label="person", conf=0.9, box=[45.0, 45.0, 55.0, 55.0])
    pipeline = PerceptionPipeline(
        cfg,
        None,
        camera=FakeCamera(frame),
        tracker=FakeTracker([track]),
        face=FakeFace(),
        pose=FakePose(),
        events=engine,
    )
    return pipeline, frame


def test_process_updates_state_and_events(tmp_path):
    pipeline, frame = build(tmp_path)
    events = pipeline.process(frame, 1.0)
    types = [event.type for event in events]
    assert "person_enter" in types
    assert "object_enter_zone" in types
    assert "admin_seen" in types
    state = pipeline.get_state()
    assert state.admin_present is True
    assert state.tracks[0].zone == "door"
    assert state.zones["door"].count == 1
    assert state.last_events


def test_snapshot_and_health(tmp_path):
    pipeline, frame = build(tmp_path)
    pipeline.process(frame, 1.0)
    raw = pipeline.snapshot()
    annotated = pipeline.snapshot(annotated=True)
    assert raw is not None and raw[:2] == b"\xff\xd8"
    assert annotated is not None and annotated[:2] == b"\xff\xd8"
    health = pipeline.health()
    assert health["status"] == "ok"
    assert health["tracks"] == 1


def test_events_filter(tmp_path):
    pipeline, frame = build(tmp_path)
    pipeline.process(frame, 5.0)
    assert pipeline.get_events(since=0.0)
    assert pipeline.get_events(since=10.0) == []


def test_start_and_stop(tmp_path):
    pipeline, _ = build(tmp_path)
    pipeline.start()
    time.sleep(0.2)
    pipeline.stop()
    assert pipeline._thread is not None
    assert not pipeline._thread.is_alive()


def test_evidence_file_is_sandboxed(tmp_path):
    pipeline, _ = build(tmp_path)
    good = tmp_path / "ev.jpg"
    good.write_bytes(b"x")
    assert pipeline.evidence_file("ev.jpg") == good
    assert pipeline.evidence_file("../ev.jpg") is None
    assert pipeline.evidence_file("ev.txt") is None
    assert pipeline.evidence_file("missing.jpg") is None


def test_set_source_switches_camera(tmp_path, monkeypatch):
    pipeline, frame = build(tmp_path)
    new_camera = FakeCamera(frame)
    new_tracker = FakeTracker([Track(track_id=9, label="person", conf=0.9, box=[45.0, 45.0, 55.0, 55.0])])
    monkeypatch.setattr("perception.pipeline.create_camera", lambda cfg: new_camera)
    monkeypatch.setattr("perception.pipeline.create_tracker", lambda cfg, detector: new_tracker)
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"not a real video")
    try:
        source = pipeline.set_source({"type": "file", "path": str(video), "target_fps": 10})
        assert source["type"] == "file"
        assert pipeline.camera is new_camera
        assert pipeline.get_source()["file"] == str(video)
    finally:
        pipeline.stop()


def test_set_source_rejects_missing_file(tmp_path):
    pipeline, _ = build(tmp_path)
    try:
        with pytest.raises(ValueError):
            pipeline.set_source({"type": "file", "path": str(tmp_path / "missing.mp4")})
    finally:
        pipeline.stop()
