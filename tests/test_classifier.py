"""Tests for the species classifier and pipeline integration."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from common.config import ClassifierConfig, load_perception
from common.schemas import Track
from perception.classifier import SpeciesClassifier
from perception.events import EventEngine
from perception.pipeline import PerceptionPipeline


class FakeModel:
    def __init__(self) -> None:
        self.names = {0: "cat", 1: "dog", 2: "tiger"}
        self.calls: list[np.ndarray] = []

    def predict(self, crop, **kwargs):
        self.calls.append(crop)
        probs = SimpleNamespace(top5=[2, 1, 0], top5conf=[0.91, 0.06, 0.03])
        return [SimpleNamespace(probs=probs)]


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
    def identify(self, frame, person_boxes):
        return []


class FakePose:
    def estimate(self, frame, person_boxes):
        return []


class FakeClassifier:
    def __init__(self) -> None:
        self.calls = 0

    def classify(self, frame, box):
        self.calls += 1
        return "elephant", 0.88, [("elephant", 0.88), ("cow", 0.07)]


def test_species_classifier_returns_top_label():
    model = FakeModel()
    classifier = SpeciesClassifier(ClassifierConfig(weights="x", device="cpu"), model=model)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    label, confidence, top3 = classifier.classify(frame, [20, 20, 80, 80])
    assert label == "tiger"
    assert confidence == 0.91
    assert top3[0] == ("tiger", 0.91)
    assert model.calls and model.calls[0].shape[0] > 0


def test_pipeline_attaches_species_to_animal_track():
    cfg = load_perception()
    cfg.zones = {}
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    track = Track(track_id=7, label="elephant", conf=0.9, box=[20.0, 20.0, 80.0, 80.0])
    events = EventEngine(cfg.events.model_copy(update={"save_clips": False}), {})
    classifier = FakeClassifier()
    pipeline = PerceptionPipeline(
        cfg,
        None,
        camera=FakeCamera(frame),
        tracker=FakeTracker([track]),
        face=FakeFace(),
        pose=FakePose(),
        events=events,
        classifier=classifier,
    )
    try:
        pipeline.process(frame, 1.0)
        state = pipeline.get_state()
        assert state.tracks[0].species == "elephant"
        assert state.tracks[0].species_conf == 0.88
        assert classifier.calls == 1
    finally:
        pipeline.stop()
