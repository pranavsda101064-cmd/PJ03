"""Pose estimation with MediaPipe Tasks, plus a YOLO pose fallback."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from math import acos, degrees, hypot
from typing import Any, Iterator

import cv2
import numpy as np

from common.config import DetectorConfig, PoseConfig
from common.interfaces import PoseEstimator
from common.schemas import PoseResult

Point = tuple[float, float, float]

MP_INDEX = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}

COCO_INDEX = {
    "nose": 0,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}


def joint_angle(a: Point, b: Point, c: Point) -> float:
    """Return the angle at b in degrees for points a, b, c."""
    abx, aby = a[0] - b[0], a[1] - b[1]
    cbx, cby = c[0] - b[0], c[1] - b[1]
    norm_ab = hypot(abx, aby)
    norm_cb = hypot(cbx, cby)
    if norm_ab == 0 or norm_cb == 0:
        return 180.0
    cosine = max(-1.0, min(1.0, (abx * cbx + aby * cby) / (norm_ab * norm_cb)))
    return degrees(acos(cosine))


def classify(points: dict[str, Point], speed: float, cfg: PoseConfig) -> tuple[str, str | None]:
    """Classify posture and gesture from named landmarks."""
    def visible(name: str) -> Point | None:
        point = points.get(name)
        if point is None or point[2] < cfg.min_visibility:
            return None
        return point

    gesture: str | None = None
    for side in ("left", "right"):
        wrist = visible(f"{side}_wrist")
        shoulder = visible(f"{side}_shoulder")
        if wrist and shoulder and wrist[1] < shoulder[1] - cfg.raise_margin:
            gesture = "raised_hand"
            break

    left_shoulder, right_shoulder = visible("left_shoulder"), visible("right_shoulder")
    left_hip, right_hip = visible("left_hip"), visible("right_hip")
    if left_shoulder and right_shoulder and left_hip and right_hip:
        shoulder_x = (left_shoulder[0] + right_shoulder[0]) / 2
        shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
        hip_x = (left_hip[0] + right_hip[0]) / 2
        hip_y = (left_hip[1] + right_hip[1]) / 2
        if abs(hip_y - shoulder_y) < abs(hip_x - shoulder_x) * 0.6 and abs(hip_x - shoulder_x) > 0.1:
            return "lying", gesture

    angles: list[float] = []
    for side in ("left", "right"):
        hip = visible(f"{side}_hip")
        knee = visible(f"{side}_knee")
        ankle = visible(f"{side}_ankle")
        if hip and knee and ankle:
            angles.append(joint_angle(hip, knee, ankle))
    if angles and min(angles) < cfg.sit_knee_angle:
        posture = "sitting"
    elif speed >= cfg.walk_speed:
        posture = "walking"
    else:
        posture = "standing"
    return posture, gesture


def iterate_person_boxes(person_boxes: list[Any]) -> Iterator[tuple[int, list[float]]]:
    """Yield (track_id, box) from tracks, tuples, or bare boxes."""
    for index, item in enumerate(person_boxes):
        if hasattr(item, "box"):
            yield int(getattr(item, "track_id", index + 1)), [float(v) for v in item.box]
        elif (
            isinstance(item, (tuple, list))
            and len(item) == 2
            and isinstance(item[0], (int, np.integer))
            and isinstance(item[1], (list, tuple, np.ndarray))
        ):
            yield int(item[0]), [float(v) for v in item[1]]
        else:
            yield index + 1, [float(v) for v in item]


def crop_box(frame: np.ndarray, box: list[float]) -> tuple[np.ndarray | None, tuple[int, int, int, int]]:
    """Clip a box to the frame and return the crop plus its origin and size."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None, (x1, y1, x2, y2)
    return crop, (x1, y1, x2, y2)


class _PoseBase(PoseEstimator):
    """Shared throttling, motion, and wave tracking."""

    def __init__(self, cfg: PoseConfig) -> None:
        self.cfg = cfg
        self._cache: dict[int, tuple[float, PoseResult]] = {}
        self._previous: dict[int, tuple[float, float, float]] = {}
        self._wrists: dict[int, deque[tuple[float, float]]] = defaultdict(lambda: deque(maxlen=60))

    def _period(self) -> float:
        return 1.0 / max(self.cfg.max_hz, 0.1)

    def reset(self) -> None:
        """Clear per track caches, used when the camera source changes."""
        self._cache.clear()
        self._previous.clear()
        self._wrists.clear()

    def _speed(self, track_id: int, center: tuple[float, float], now: float) -> float:
        previous = self._previous.get(track_id)
        self._previous[track_id] = (center[0], center[1], now)
        if previous is None:
            return 0.0
        dt = max(now - previous[2], 1e-3)
        return hypot(center[0] - previous[0], center[1] - previous[1]) / dt

    def _wave(self, track_id: int, points: dict[str, Point], now: float) -> str:
        wrist: Point | None = None
        for side in ("left", "right"):
            candidate = points.get(f"{side}_wrist")
            shoulder = points.get(f"{side}_shoulder")
            if candidate and shoulder and candidate[1] < shoulder[1] - self.cfg.raise_margin:
                wrist = candidate
                break
        if wrist is None:
            return "raised_hand"
        history = self._wrists[track_id]
        history.append((now, wrist[0]))
        recent = [(ts, x) for ts, x in history if now - ts <= self.cfg.gesture_window_s]
        xs = [x for _, x in recent]
        changes = 0
        last_sign = 0
        for previous, current in zip(xs, xs[1:]):
            delta = current - previous
            if abs(delta) < 0.01:
                continue
            sign = 1 if delta > 0 else -1
            if last_sign and sign != last_sign:
                changes += 1
            last_sign = sign
        return "wave" if changes >= self.cfg.wave_min_oscillations else "raised_hand"

    def _center(self, frame: np.ndarray, box: list[float]) -> tuple[float, float]:
        height, width = frame.shape[:2]
        return ((box[0] + box[2]) / 2 / max(width, 1), (box[1] + box[3]) / 2 / max(height, 1))

    def _estimate_box(self, frame: np.ndarray, box: list[float]) -> tuple[dict[str, Point] | None, tuple[int, int, int, int]]:
        raise NotImplementedError

    def estimate(self, frame: np.ndarray, person_boxes: list[Any]) -> list[PoseResult]:
        """Return throttled posture and gesture results per tracked person."""
        now = time.time()
        period = self._period()
        results: list[PoseResult] = []
        for track_id, box in iterate_person_boxes(person_boxes):
            cached = self._cache.get(track_id)
            if cached is not None and now - cached[0] < period:
                results.append(cached[1])
                continue
            points, origin = self._estimate_box(frame, box)
            speed = self._speed(track_id, self._center(frame, box), now)
            if points is None:
                result = PoseResult(track_id=track_id, posture="unknown", gesture=None)
            else:
                posture, gesture = classify(points, speed, self.cfg)
                if gesture == "raised_hand":
                    gesture = self._wave(track_id, points, now)
                result = PoseResult(track_id=track_id, posture=posture, gesture=gesture)
            self._cache[track_id] = (now, result)
            results.append(result)
        return results


class MediaPipePoseEstimator(_PoseBase):
    """MediaPipe Tasks PoseLandmarker run per person crop."""

    def __init__(self, cfg: PoseConfig, landmarker: Any | None = None) -> None:
        super().__init__(cfg)
        self._landmarker = landmarker or self._create_landmarker()

    def _create_landmarker(self) -> Any:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.cfg.model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=self.cfg.min_confidence,
        )
        return vision.PoseLandmarker.create_from_options(options)

    def _estimate_box(self, frame: np.ndarray, box: list[float]) -> tuple[dict[str, Point] | None, tuple[int, int, int, int]]:
        import mediapipe as mp

        crop, origin = crop_box(frame, box)
        if crop is None:
            return None, origin
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        result = self._landmarker.detect(image)
        if not result.pose_landmarks:
            return None, origin
        landmarks = result.pose_landmarks[0]
        points: dict[str, Point] = {}
        for name, index in MP_INDEX.items():
            if index < len(landmarks):
                landmark = landmarks[index]
                points[name] = (
                    float(landmark.x),
                    float(landmark.y),
                    float(getattr(landmark, "visibility", 1.0)),
                )
        return points, origin


class YoloPoseEstimator(_PoseBase):
    """YOLO pose fallback using COCO keypoints, run per person crop."""

    def __init__(
        self,
        cfg: PoseConfig,
        detector_cfg: DetectorConfig | None = None,
        model: Any | None = None,
    ) -> None:
        super().__init__(cfg)
        self.detector_cfg = detector_cfg
        self._model = model

    def _ensure_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.cfg.yolo_weights)
        return self._model

    def _estimate_box(self, frame: np.ndarray, box: list[float]) -> tuple[dict[str, Point] | None, tuple[int, int, int, int]]:
        crop, origin = crop_box(frame, box)
        if crop is None:
            return None, origin
        model = self._ensure_model()
        results = model.predict(
            crop,
            imgsz=self.cfg.yolo_imgsz,
            conf=self.cfg.min_confidence,
            classes=[0],
            device=self.cfg.yolo_device,
            verbose=False,
        )
        if not results:
            return None, origin
        keypoints = getattr(results[0], "keypoints", None)
        if keypoints is None or keypoints.xy is None or len(keypoints.xy) == 0:
            return None, origin
        height, width = crop.shape[:2]
        xy = keypoints.xy[0].tolist() if hasattr(keypoints.xy[0], "tolist") else keypoints.xy[0]
        confidence = keypoints.conf[0].tolist() if keypoints.conf is not None else [1.0] * len(xy)
        points: dict[str, Point] = {}
        for name, index in COCO_INDEX.items():
            if index < len(xy):
                x, y = xy[index]
                score = confidence[index] if index < len(confidence) else 1.0
                points[name] = (float(x) / max(width, 1), float(y) / max(height, 1), float(score))
        return points, origin


def create_pose_estimator(cfg: PoseConfig, detector_cfg: DetectorConfig | None = None) -> PoseEstimator:
    """Build the configured pose estimator, falling back to YOLO pose."""
    if cfg.backend == "mediapipe":
        try:
            return MediaPipePoseEstimator(cfg)
        except Exception:
            pass
    return YoloPoseEstimator(cfg, detector_cfg)
