"""Tests for the YOLO detector wrapper."""

from __future__ import annotations

import sys
import types

import numpy as np

from common.config import DetectorConfig
from perception.detector import YoloDetector, class_ids, create_yolo_model, effective_classes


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
    assert class_ids(None, ["person"]) == []


class FakeModelBase:
    def __init__(self, weights):
        self.weights = weights
        self.classes_calls = []
        self.names = {}

    def set_classes(self, labels, embeddings=None):
        self.classes_calls.append((list(labels), embeddings))
        self.names = {index: name for index, name in enumerate(labels)}


class FakeYolo(FakeModelBase):
    pass


class FakeWorld(FakeModelBase):
    pass


class FakeYoloe(FakeModelBase):
    def __init__(self, weights):
        super().__init__(weights)
        self.embedding_calls = []

    def get_text_pe(self, labels):
        self.embedding_calls.append(list(labels))
        return ("embedding", tuple(labels))


def install_fake_ultralytics(monkeypatch, yolo=None, world=None, yoloe=None):
    module = types.ModuleType("ultralytics")
    module.YOLO = yolo or FakeYolo
    module.YOLOWorld = world or FakeWorld
    module.YOLOE = yoloe or FakeYoloe
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    return module


def test_factory_coco_uses_yolo_weights(monkeypatch):
    install_fake_ultralytics(monkeypatch)
    model = create_yolo_model(DetectorConfig(mode="coco", weights="yolo11n.pt"))
    assert isinstance(model, FakeYolo)
    assert model.weights == "yolo11n.pt"


def test_factory_custom_uses_yolo_weights(monkeypatch):
    install_fake_ultralytics(monkeypatch)
    model = create_yolo_model(DetectorConfig(mode="custom", weights="best.pt"))
    assert isinstance(model, FakeYolo)
    assert model.weights == "best.pt"


def test_factory_world_sets_prompts(monkeypatch):
    install_fake_ultralytics(monkeypatch)
    cfg = DetectorConfig(mode="world", world_weights="w.pt", prompts=["tiger", "person"])
    model = create_yolo_model(cfg)
    assert isinstance(model, FakeWorld)
    assert model.weights == "w.pt"
    assert model.classes_calls == [(["tiger", "person"], None)]


def test_factory_accepts_directly_patched_classes(monkeypatch):
    monkeypatch.setattr("perception.detector.YOLO", FakeYolo)
    model = create_yolo_model(DetectorConfig(mode="coco", weights="direct.pt"))
    assert isinstance(model, FakeYolo)
    assert model.weights == "direct.pt"


def test_factory_world_falls_back_to_classes(monkeypatch):
    install_fake_ultralytics(monkeypatch)
    cfg = DetectorConfig(mode="world", world_weights="w.pt", prompts=[], classes=["dog"])
    model = create_yolo_model(cfg)
    assert model.classes_calls == [(["dog"], None)]


def test_factory_yoloe_uses_text_embeddings(monkeypatch):
    install_fake_ultralytics(monkeypatch)
    cfg = DetectorConfig(mode="yoloe", yoloe_weights="e.pt", prompts=["lion"])
    model = create_yolo_model(cfg)
    assert isinstance(model, FakeYoloe)
    assert model.weights == "e.pt"
    assert model.embedding_calls == [["lion"]]
    assert model.classes_calls == [(["lion"], ("embedding", ("lion",)))]


def test_factory_yoloe_falls_back_to_world(monkeypatch):
    class BrokenYoloe(FakeYoloe):
        def set_classes(self, labels, embeddings=None):
            raise RuntimeError("prompt setup failed")

    install_fake_ultralytics(monkeypatch, yoloe=BrokenYoloe)
    cfg = DetectorConfig(mode="yoloe", yoloe_weights="e.pt", world_weights="w.pt", prompts=["tiger"])
    model = create_yolo_model(cfg)
    assert isinstance(model, FakeWorld)
    assert model.weights == "w.pt"
    assert model.classes_calls == [(["tiger"], None)]


def test_effective_classes_for_world_uses_prompts():
    assert effective_classes(DetectorConfig(mode="world", prompts=["tiger"])) == ["tiger"]
    assert effective_classes(DetectorConfig(mode="world", prompts=["tiger"], classes=["person"])) == ["person"]
    assert effective_classes(DetectorConfig(mode="coco")) == []


def test_detector_world_filters_prompt_labels():
    boxes = FakeBoxes(xyxy=[[1, 2, 3, 4], [5, 6, 7, 8]], conf=[0.9, 0.8], cls=[0, 1])
    model = FakeModel(boxes, names={0: "tiger", 1: "person"})
    cfg = DetectorConfig(mode="world", prompts=["tiger"], classes=[])
    detector = YoloDetector(cfg, model=model)
    out = detector.detect(np.zeros((8, 8, 3), dtype=np.uint8))
    assert [det.label for det in out] == ["tiger"]
    assert model.calls[0]["classes"] == [0]
