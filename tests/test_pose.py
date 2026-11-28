"""Tests for pose classification and estimators."""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from common.config import PoseConfig
from perception.pose import (
    MediaPipePoseEstimator,
    YoloPoseEstimator,
    classify,
    create_pose_estimator,
    joint_angle,
)

ROOT = Path(__file__).resolve().parent.parent
POSE_MODEL = ROOT / "models" / "pose_landmarker_lite.task"
MESSI = ROOT / "tests" / "data" / "messi5.jpg"


def base_points() -> dict:
    return {
        "left_shoulder": (0.45, 0.3, 0.95),
        "right_shoulder": (0.55, 0.3, 0.95),
        "left_hip": (0.45, 0.5, 0.95),
        "right_hip": (0.55, 0.5, 0.95),
        "left_knee": (0.45, 0.7, 0.95),
        "right_knee": (0.55, 0.7, 0.95),
        "left_ankle": (0.45, 0.9, 0.95),
        "right_ankle": (0.55, 0.9, 0.95),
        "left_wrist": (0.4, 0.55, 0.95),
        "right_wrist": (0.6, 0.55, 0.95),
    }


def test_joint_angle():
    assert joint_angle((0, 0, 1), (0, 1, 1), (2, 1, 1)) > 80


def test_classify_standing_and_walking():
    cfg = PoseConfig()
    posture, gesture = classify(base_points(), 0.0, cfg)
    assert posture == "standing"
    assert gesture is None
    posture, _ = classify(base_points(), 0.5, cfg)
    assert posture == "walking"


def test_classify_sitting():
    points = base_points()
    points["left_knee"] = (0.55, 0.52, 0.95)
    points["right_knee"] = (0.65, 0.52, 0.95)
    points["left_ankle"] = (0.45, 0.8, 0.95)
    points["right_ankle"] = (0.55, 0.8, 0.95)
    posture, _ = classify(points, 0.0, PoseConfig())
    assert posture == "sitting"


def test_classify_lying():
    points = base_points()
    points["left_shoulder"] = (0.2, 0.5, 0.95)
    points["right_shoulder"] = (0.4, 0.5, 0.95)
    points["left_hip"] = (0.6, 0.52, 0.95)
    points["right_hip"] = (0.8, 0.52, 0.95)
    posture, _ = classify(points, 0.0, PoseConfig())
    assert posture == "lying"


def test_classify_raised_hand():
    points = base_points()
    points["left_wrist"] = (0.4, 0.1, 0.95)
    _, gesture = classify(points, 0.0, PoseConfig())
    assert gesture == "raised_hand"


def _landmarks() -> list:
    marks = [SimpleNamespace(x=0.5, y=0.5, visibility=0.9) for _ in range(33)]
    coords = {
        11: (0.45, 0.3),
        12: (0.55, 0.3),
        23: (0.45, 0.5),
        24: (0.55, 0.5),
        25: (0.45, 0.7),
        26: (0.55, 0.7),
        27: (0.45, 0.9),
        28: (0.55, 0.9),
        15: (0.4, 0.55),
        16: (0.6, 0.55),
    }
    for index, (x, y) in coords.items():
        marks[index] = SimpleNamespace(x=x, y=y, visibility=0.9)
    return marks


class FakeLandmarker:
    def __init__(self) -> None:
        self.calls = 0
        self.marks = _landmarks()

    def detect(self, image):
        self.calls += 1
        return SimpleNamespace(pose_landmarks=[self.marks])


def test_throttle_caches_between_calls():
    fake = FakeLandmarker()
    cfg = PoseConfig(max_hz=0.1, model_path="unused")
    estimator = MediaPipePoseEstimator(cfg, landmarker=fake)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    first = estimator.estimate(frame, [(1, [0, 0, 50, 50])])
    second = estimator.estimate(frame, [(1, [0, 0, 50, 50])])
    assert fake.calls == 1
    assert first == second
    assert first[0].posture == "standing"


def test_factory_selects_yolo_fallback():
    estimator = create_pose_estimator(PoseConfig(backend="yolo"))
    assert isinstance(estimator, YoloPoseEstimator)


NEEDS_POSE = POSE_MODEL.is_file() and MESSI.is_file()


@pytest.mark.skipif(
    not NEEDS_POSE or os.environ.get("PJ03_TEST_MEDIAPIPE") != "1",
    reason="optional MediaPipe backend test disabled",
)
def test_real_mediapipe_pose_and_timing():
    cfg = PoseConfig(model_path=str(POSE_MODEL), max_hz=1000.0, min_visibility=0.3)
    estimator = MediaPipePoseEstimator(cfg)
    image = cv2.imread(str(MESSI))
    timings = []
    result = None
    for _ in range(3):
        started = time.perf_counter()
        result = estimator.estimate(image, [(1, [0, 0, image.shape[1] - 1, image.shape[0] - 1])])
        timings.append(time.perf_counter() - started)
    assert result is not None
    assert result[0].posture in {"standing", "walking", "sitting", "lying"}
    assert result[0].posture != "unknown"
    print("pose_ms", [round(value * 1000, 1) for value in timings])


YOLO_POSE = ROOT / "yolo11n-pose.pt"


@pytest.mark.skipif(not (YOLO_POSE.is_file() and MESSI.is_file()), reason="yolo pose weights missing")
def test_real_yolo_pose():
    cfg = PoseConfig(
        backend="yolo",
        yolo_weights=str(YOLO_POSE),
        yolo_device="cpu",
        max_hz=1000.0,
        min_confidence=0.3,
    )
    estimator = YoloPoseEstimator(cfg)
    image = cv2.imread(str(MESSI))
    result = estimator.estimate(image, [(1, [0, 0, image.shape[1] - 1, image.shape[0] - 1])])
    assert result
    assert result[0].posture != "unknown"
