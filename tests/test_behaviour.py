"""Tests for motion, behaviour, grouping, and animal interaction analysis."""

from __future__ import annotations

from common.config import BehaviourConfig
from common.schemas import Track
from perception.behaviour import BehaviourEngine

FRAME = (100, 100, 3)


def make_config(**overrides: float | int | bool) -> BehaviourConfig:
    values: dict[str, float | int | bool] = {
        "enabled": True,
        "window_s": 2.0,
        "stationary_speed": 0.01,
        "running_speed": 0.2,
        "group_distance": 0.2,
        "interaction_distance": 0.15,
        "min_track_frames": 2,
    }
    values.update(overrides)
    return BehaviourConfig(**values)


def make_track(track_id: int, label: str, x: float = 10.0, y: float = 45.0) -> Track:
    return Track(track_id=track_id, label=label, conf=0.9, box=[float(x), float(y), float(x + 10), float(y + 10)])


def feed(engine: BehaviourEngine, tracks: list[Track], start: int, count: int, moving: bool = False) -> list[Track]:
    result: list[Track] = []
    for index in range(start, start + count):
        current = tracks
        if moving:
            current = [
                make_track(track.track_id, track.label, track.box[0] + index * 10.0, track.box[1])
                for track in tracks
            ]
        result = engine.update(current, float(index), FRAME)
    return result


def test_stationary_behaviour_and_direction():
    engine = BehaviourEngine(make_config())
    tracks = [make_track(1, "dog", 10.0)]
    result = feed(engine, tracks, 0, 6)
    track = result[0]
    assert track.behaviour == "stationary"
    assert track.direction == "stationary"
    assert track.speed == 0.0
    events = engine.drain_events()
    assert any(event.type == "animal_stationary" for event in events)
    assert not any(event.type == "animal_running" for event in events)


def test_walking_right_and_left():
    engine = BehaviourEngine(make_config())
    positions_right = [10.0, 20.0, 30.0, 40.0, 50.0]
    result: list[Track] = []
    for index, x in enumerate(positions_right):
        result = engine.update([make_track(1, "person", x)], float(index), FRAME)
    assert result[0].behaviour == "walking"
    assert result[0].direction == "right"
    assert 0.09 <= result[0].speed <= 0.11

    engine_left = BehaviourEngine(make_config())
    positions_left = [50.0, 40.0, 30.0, 20.0, 10.0]
    for index, x in enumerate(positions_left):
        result = engine_left.update([make_track(2, "person", x)], float(index), FRAME)
    assert result[0].behaviour == "walking"
    assert result[0].direction == "left"


def test_running_and_unusual_motion():
    engine = BehaviourEngine(make_config())
    positions = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0]
    result: list[Track] = []
    for index, x in enumerate(positions):
        result = engine.update([make_track(1, "person", x)], float(index), FRAME)
    assert result[0].behaviour == "running"
    assert result[0].direction == "right"
    events = engine.drain_events()
    assert any(event.type == "unusual_motion" for event in events)


def test_animal_running_event():
    engine = BehaviourEngine(make_config())
    positions = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0]
    for index, x in enumerate(positions):
        engine.update([make_track(1, "dog", x)], float(index), FRAME)
    events = engine.drain_events()
    running = [event for event in events if event.type == "animal_running"]
    assert len(running) == 1
    assert running[0].label == "dog"
    assert running[0].detail["direction"] == "right"


def test_vertical_direction():
    engine_up = BehaviourEngine(make_config())
    result: list[Track] = []
    for index, y in enumerate([90.0, 65.0, 40.0, 15.0]):
        result = engine_up.update([make_track(1, "person", 10.0, y)], float(index), FRAME)
    assert result[0].direction == "up"

    engine_down = BehaviourEngine(make_config())
    for index, y in enumerate([15.0, 40.0, 65.0, 90.0]):
        result = engine_down.update([make_track(1, "person", 10.0, y)], float(index), FRAME)
    assert result[0].direction == "down"


def test_grouping_and_separation():
    engine = BehaviourEngine(make_config())
    close = [make_track(1, "dog", 10.0), make_track(2, "dog", 20.0)]
    result: list[Track] = []
    for index in range(8):
        result = engine.update(close, float(index), FRAME)
    assert result[0].group_id is not None
    assert result[0].group_id == result[1].group_id
    events = engine.drain_events()
    assert any(event.type == "herd_grouping" for event in events)

    far = [make_track(1, "dog", 10.0), make_track(2, "dog", 80.0)]
    for index in range(8, 16):
        result = engine.update(far, float(index), FRAME)
    events = engine.drain_events()
    assert any(event.type == "herd_separation" for event in events)


def test_human_animal_interaction():
    engine = BehaviourEngine(make_config())
    tracks = [make_track(1, "person", 10.0), make_track(2, "dog", 15.0)]
    for index in range(8):
        engine.update(tracks, float(index), FRAME)
    events = engine.drain_events()
    interactions = [event for event in events if event.type == "human_animal_interaction"]
    assert len(interactions) == 1
    assert interactions[0].detail["person_id"] == 1
    assert interactions[0].detail["animal_id"] == 2


def test_summary_and_segments():
    engine = BehaviourEngine(make_config())
    result: list[Track] = []
    for index, x in enumerate([10.0, 20.0, 30.0, 40.0, 50.0]):
        result = engine.update([make_track(1, "person", x)], float(index), FRAME)
    for index in range(5, 9):
        result = engine.update([make_track(1, "person", 50.0)], float(index), FRAME)
    summary = engine.summarize()[0]
    assert summary.track_id == 1
    assert summary.behaviour == "stationary"
    assert summary.frames == 9
    assert summary.max_speed > 0.0
    assert summary.path
    behaviours = {segment.behaviour for segment in engine.segments()}
    assert "walking" in behaviours
    assert "stationary" in behaviours


def test_reset_clears_state():
    engine = BehaviourEngine(make_config())
    feed(engine, [make_track(1, "dog", 10.0)], 0, 5)
    engine.drain_events()
    engine.reset()
    assert engine.summarize() == []
    assert engine.segments() == []
    assert engine.drain_events() == []


def test_disabled_returns_unchanged_copies():
    engine = BehaviourEngine(make_config(enabled=False))
    source = [make_track(1, "dog", 10.0)]
    result = engine.update(source, 0.0, FRAME)
    assert result[0].behaviour is None
    assert result[0].group_id is None
    assert engine.drain_events() == []
