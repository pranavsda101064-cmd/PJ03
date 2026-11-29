"""Tests for zone events, debouncing, evidence, and clips."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common.config import EventsConfig
from common.schemas import FaceResult, PoseResult, Track
from perception.events import EventEngine, point_in_polygon

DOOR = [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]


def make_engine(tmp_path, debounce=2, clips=False, zones=None):
    cfg = EventsConfig(
        debounce_frames=debounce,
        evidence_dir=str(tmp_path),
        clip_seconds=1,
        save_clips=clips,
        clip_fps=10.0,
        clip_max_side=320,
    )
    return EventEngine(cfg, zones or {})


def person(track_id=1, x1=5.0, label="person"):
    return Track(track_id=track_id, label=label, conf=0.9, box=[x1, 45.0, x1 + 10, 55.0])


def blank():
    return np.zeros((100, 100, 3), dtype=np.uint8)


def test_point_in_polygon():
    square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    assert point_in_polygon(0.5, 0.5, square) is True
    assert point_in_polygon(1.5, 0.5, square) is False
    assert point_in_polygon(0.5, 0.5, [[0.0, 0.0], [1.0, 0.0]]) is False


def test_zone_crossing_one_enter_one_exit(tmp_path):
    engine = make_engine(tmp_path, debounce=2, zones={"door": DOOR})
    frame = blank()
    per_frame = []
    by_frame = []
    for index, x in enumerate([5, 5, 45, 45, 5, 5]):
        events = engine.update([person(1, x)], frame, ts=float(index))
        per_frame.extend(events)
        by_frame.append(events)
    enters = [event for event in per_frame if event.type == "object_enter_zone"]
    exits = [event for event in per_frame if event.type == "object_exit_zone"]
    assert len(enters) == 1
    assert len(exits) == 1
    assert enters[0].zone == "door"
    assert not any(event.type == "object_enter_zone" for event in by_frame[2])
    assert any(event.type == "object_enter_zone" for event in by_frame[3])
    for event in enters + exits:
        assert event.evidence_path is not None
        assert Path(event.evidence_path).is_file()


def test_person_enter_once_and_exit(tmp_path):
    engine = make_engine(tmp_path, debounce=2)
    frame = blank()
    events = []
    for index in range(3):
        events.extend(engine.update([person(1, 5)], frame, ts=float(index)))
    assert sum(event.type == "person_enter" for event in events) == 1
    exits = []
    for index in range(3, 6):
        exits.extend(engine.update([], frame, ts=float(index)))
    assert sum(event.type == "person_exit" for event in exits) == 1
    exit_event = [event for event in exits if event.type == "person_exit"][0]
    assert exit_event.evidence_path is not None
    assert Path(exit_event.evidence_path).is_file()


def test_admin_seen_and_lost_and_unknown(tmp_path):
    engine = make_engine(tmp_path, debounce=1)
    frame = blank()
    seen = engine.update(
        [person(1, 5)], frame, face_results=[FaceResult(track_id=1, is_admin=True, score=0.9)], ts=0.0
    )
    assert any(event.type == "admin_seen" for event in seen)
    lost = engine.update(
        [person(1, 5)], frame, face_results=[FaceResult(track_id=1, is_admin=False, score=0.1)], ts=1.0
    )
    types = [event.type for event in lost]
    assert "admin_lost" in types
    assert "unknown_person" in types
    again = engine.update(
        [person(1, 5)], frame, face_results=[FaceResult(track_id=1, is_admin=False, score=0.1)], ts=2.0
    )
    assert not any(event.type == "unknown_person" for event in again)


def test_posture_change_and_gesture(tmp_path):
    engine = make_engine(tmp_path, debounce=1)
    frame = blank()
    engine.update(
        [person(1, 5)], frame, pose_results=[PoseResult(track_id=1, posture="standing")], ts=0.0
    )
    events = engine.update(
        [person(1, 5)], frame, pose_results=[PoseResult(track_id=1, posture="sitting", gesture="wave")], ts=1.0
    )
    types = [event.type for event in events]
    assert "posture_change" in types
    assert "gesture" in types
    change = [event for event in events if event.type == "posture_change"][0]
    assert change.detail["to"] == "sitting"


def test_external_event(tmp_path):
    engine = make_engine(tmp_path, debounce=2)
    event = engine.emit_external("loud_sound", {"class": "clap"}, blank(), ts=5.0)
    assert event.type == "loud_sound"
    assert event.evidence_path is not None


def test_clip_saved_for_important_event(tmp_path):
    engine = make_engine(tmp_path, debounce=2, clips=True)
    frame = blank()
    engine.update([person(1, 5)], frame, ts=0.0)
    events = engine.update([person(1, 5)], frame, ts=0.1)
    person_enter = [event for event in events if event.type == "person_enter"][0]
    assert "clip_path" in person_enter.detail
    clip = Path(person_enter.detail["clip_path"])
    assert clip.is_file()
    assert clip.stat().st_size > 0


def behaviour_track(track_id=1, behaviour="walking"):
    return Track(track_id=track_id, label="person", conf=0.9, box=[5.0, 45.0, 15.0, 55.0], behaviour=behaviour)


def test_animal_enter_and_exit(tmp_path):
    engine = make_engine(tmp_path, debounce=2)
    frame = blank()
    events = []
    for index in range(3):
        events.extend(engine.update([person(1, 5, label="dog")], frame, ts=float(index)))
    enters = [event for event in events if event.type == "animal_enter"]
    assert len(enters) == 1
    assert enters[0].label == "dog"
    assert enters[0].evidence_path is not None
    assert Path(enters[0].evidence_path).is_file()

    exits = []
    for index in range(3, 6):
        exits.extend(engine.update([], frame, ts=float(index)))
    animal_exits = [event for event in exits if event.type == "animal_exit"]
    assert len(animal_exits) == 1
    assert animal_exits[0].label == "dog"
    assert animal_exits[0].evidence_path is not None
    assert Path(animal_exits[0].evidence_path).is_file()
    assert not any(event.type == "person_exit" for event in exits)


def test_behaviour_change_event(tmp_path):
    engine = make_engine(tmp_path, debounce=2)
    frame = blank()
    first = engine.update([behaviour_track(1, "walking")], frame, ts=0.0)
    assert not any(event.type == "behaviour_change" for event in first)

    events = []
    for index in range(1, 4):
        events.extend(engine.update([behaviour_track(1, "running")], frame, ts=float(index)))
    changes = [event for event in events if event.type == "behaviour_change"]
    assert len(changes) == 1
    assert changes[0].detail == {"from": "walking", "to": "running"}
    assert changes[0].evidence_path is not None
    assert Path(changes[0].evidence_path).is_file()


def test_behaviour_unknown_is_ignored(tmp_path):
    engine = make_engine(tmp_path, debounce=1)
    frame = blank()
    engine.update([behaviour_track(1, "walking")], frame, ts=0.0)
    events = engine.update([behaviour_track(1, "unknown")], frame, ts=1.0)
    assert not any(event.type == "behaviour_change" for event in events)