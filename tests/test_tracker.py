"""Tests for tracker implementations."""

from __future__ import annotations

import numpy as np

from common.config import DetectorConfig, TrackerConfig
from common.schemas import Detection
from perception.tracker import SimpleTracker, UltralyticsByteTrack, create_tracker, iou


def det(label: str = "person", box: tuple = (0, 0, 10, 10), conf: float = 0.9) -> Detection:
    return Detection(label=label, conf=conf, box=[float(v) for v in box])


def test_iou_exact_and_disjoint():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_simple_tracker_persists_id():
    tracker = SimpleTracker(TrackerConfig(match_iou=0.3, max_age=2))
    first = tracker.update([det(box=(0, 0, 10, 10))])
    second = tracker.update([det(box=(0, 0, 10, 10))])
    assert first[0].track_id == second[0].track_id
    assert second[0].age_frames == 1


def test_simple_tracker_new_id_for_other_label():
    tracker = SimpleTracker(TrackerConfig())
    first = tracker.update([det("person", (0, 0, 10, 10))])
    second = tracker.update([det("cup", (0, 0, 10, 10))])
    assert first[0].track_id != second[0].track_id


def test_simple_tracker_retires_after_max_age():
    tracker = SimpleTracker(TrackerConfig(match_iou=0.3, max_age=1))
    first = tracker.update([det(box=(0, 0, 10, 10))])[0].track_id
    tracker.update([])
    tracker.update([])
    fresh = tracker.update([det(box=(0, 0, 10, 10))])[0].track_id
    assert fresh != first


def test_simple_tracker_separates_distant_boxes():
    tracker = SimpleTracker(TrackerConfig(match_iou=0.3))
    tracks = tracker.update([det(box=(0, 0, 10, 10)), det(box=(100, 100, 110, 110))])
    assert len({track.track_id for track in tracks}) == 2


class _Boxes:
    def __init__(self, xyxy, conf, cls, ids):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls
        self.id = ids


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class _Model:
    names = {0: "person"}

    def __init__(self):
        self.calls = []

    def track(self, frame, **kwargs):
        self.calls.append(kwargs)
        return [_Result(_Boxes([[1, 2, 3, 4]], [0.9], [0], [[7]]))]


def test_ultralytics_bytetrack_mapping():
    model = _Model()
    tracker = UltralyticsByteTrack(
        TrackerConfig(),
        DetectorConfig(weights="x", classes=["person"], device="cpu"),
        model=model,
    )
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    first = tracker.update([], frame)
    second = tracker.update([], frame)
    assert first[0].track_id == 7
    assert first[0].label == "person"
    assert second[0].age_frames == 2
    assert model.calls[0]["tracker"] == "bytetrack.yaml"
    assert model.calls[0]["persist"] is True
    assert model.calls[0]["classes"] == [0]
    assert model.calls[0]["device"] == "cpu"


def test_create_tracker_selects_implementation():
    bytetrack = create_tracker(TrackerConfig(type="bytetrack"), DetectorConfig(weights="x"))
    assert isinstance(bytetrack, UltralyticsByteTrack)
    fallback = create_tracker(TrackerConfig(type="bytetrack"))
    assert isinstance(fallback, SimpleTracker)
    assert isinstance(create_tracker(TrackerConfig(type="iou")), SimpleTracker)


def test_bytetrack_uses_model_factory(monkeypatch):
    import perception.tracker as tracker_module

    created = {}

    class WorldModel(_Model):
        names = {0: "tiger", 1: "person"}

    def fake_factory(cfg):
        created["cfg"] = cfg
        return WorldModel()

    monkeypatch.setattr(tracker_module, "create_yolo_model", fake_factory)
    cfg = DetectorConfig(mode="world", prompts=["tiger"], classes=[], device="cpu")
    tracker = UltralyticsByteTrack(TrackerConfig(), cfg)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    tracks = tracker.update([], frame)
    assert created["cfg"] is cfg
    assert tracks[0].label == "tiger"
    assert tracker._model.calls[0]["classes"] == [0]
