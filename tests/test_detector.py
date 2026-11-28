"""Tests for the YOLO detector wrapper."""

from __future__ import annotations

import numpy as np

from common.config import DetectorConfig
from perception.detector import YoloDetector, class_ids


class FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    def __init__(self, boxes, names=None):
        self._boxes = boxes
        self.names = names or {0: "person", 1: "cup", 2: "car"}
        self.calls = []

    def predict(self, frame, **kwargs):
        self.calls.append(kwargs)
        return [FakeResult(self._boxes)]


def test_detector_filters_and_maps():
    boxes = FakeBoxes(
        xyxy=[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
        conf=[0.9, 0.8, 0.7],
        cls=[0, 2, 1],
    )
    model = FakeModel(boxes)
    detector = YoloDetector(DetectorConfig(weights="x", classes=["person", "cup"]), model=model)
    out = detector.detect(np.zeros((8, 8, 3), dtype=np.uint8))
    assert [det.label for det in out] == ["person", "cup"]
    assert out[0].box == [1.0, 2.0, 3.0, 4.0]
    assert out[0].conf == 0.9
    assert model.calls[0]["classes"] == [0, 1]
    assert model.calls[0]["imgsz"] == 640
    assert model.calls[0]["verbose"] is False


def test_detector_handles_empty_results():
    model = FakeModel(FakeBoxes(xyxy=[], conf=[], cls=[]))
    detector = YoloDetector(DetectorConfig(weights="x"), model=model)
    assert detector.detect(np.zeros((4, 4, 3), dtype=np.uint8)) == []


def test_detector_passes_device():
    boxes = FakeBoxes(xyxy=[[1, 2, 3, 4]], conf=[0.9], cls=[0])
    model = FakeModel(boxes)
    detector = YoloDetector(DetectorConfig(weights="x", device="cpu", classes=["person"]), model=model)
    detector.detect(np.zeros((4, 4, 3), dtype=np.uint8))
    assert model.calls[0]["device"] == "cpu"


def test_class_ids_mapping():
    assert class_ids({0: "person", 1: "cup", 2: "car"}, ["car", "person"]) == [0, 2]
    assert class_ids(["person", "cup"], ["cup"]) == [1]
    assert class_ids({0: "person"}, []) == []
