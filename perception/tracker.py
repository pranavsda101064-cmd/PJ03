"""Tracking implementations: Ultralytics ByteTrack and a pure IoU fallback."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from common.config import DetectorConfig, TrackerConfig
from common.interfaces import Tracker
from common.schemas import Detection, Track
from perception.detector import as_list, class_ids, create_yolo_model, effective_classes


def _scalar(value: Any) -> Any:
    """Unwrap a single element list or array to a plain scalar."""
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    return value


def iou(a: list[float], b: list[float]) -> float:
    """Intersection over union of two xyxy boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _TrackState:
    track: Track
    missed: int


class SimpleTracker(Tracker):
    """Deterministic IoU tracker used as a dependency free fallback."""

    def __init__(self, cfg: TrackerConfig) -> None:
        self.cfg = cfg
        self._state: dict[int, _TrackState] = {}
        self._next_id = 0

    def update(self, detections: list[Detection], frame: np.ndarray | None = None) -> list[Track]:
        """Match detections to existing tracks by label and IoU."""
        used: set[int] = set()
        active: list[Track] = []
        for track_id, state in list(self._state.items()):
            best_index = -1
            best_iou = self.cfg.match_iou
            for index, det in enumerate(detections):
                if index in used or det.label != state.track.label:
                    continue
                score = iou(state.track.box, det.box)
                if score >= best_iou:
                    best_iou = score
                    best_index = index
            if best_index >= 0:
                det = detections[best_index]
                used.add(best_index)
                state.track = Track(
                    track_id=track_id,
                    label=det.label,
                    conf=det.conf,
                    box=det.box,
                    zone=state.track.zone,
                    age_frames=state.track.age_frames + 1,
                )
                state.missed = 0
                active.append(state.track)
            else:
                state.missed += 1
                if state.missed > self.cfg.max_age:
                    del self._state[track_id]
        for index, det in enumerate(detections):
            if index in used:
                continue
            self._next_id += 1
            track = Track(
                track_id=self._next_id,
                label=det.label,
                conf=det.conf,
                box=det.box,
                age_frames=0,
            )
            self._state[self._next_id] = _TrackState(track=track, missed=0)
            active.append(track)
        return active


class UltralyticsByteTrack(Tracker):
    """ByteTrack through Ultralytics model.track with persistent state.

    The tracker runs its own detector on the frame, so the detections argument
    is ignored. This matches the Ultralytics built-in ByteTrack workflow.
    """

    def __init__(
        self,
        cfg: TrackerConfig,
        detector_cfg: DetectorConfig,
        model: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.detector_cfg = detector_cfg
        self._model = model
        self._class_ids: list[int] | None = None
        self._ages: dict[int, int] = defaultdict(int)
        self.tracker_name = "bytetrack.yaml"

    def _ensure_model(self) -> Any:
        if self._model is None:
            self._model = create_yolo_model(self.detector_cfg)
        if self._class_ids is None:
            names = getattr(self._model, "names", None)
            self._class_ids = class_ids(names, effective_classes(self.detector_cfg))
        return self._model

        self.tracker_name = "bytetrack.yaml"

    def update(self, detections: list[Detection], frame: np.ndarray) -> list[Track]:
        """Run ByteTrack/BotSort on the frame and return active tracks."""
        model = self._ensure_model()
        options: dict[str, Any] = {
            "persist": True,
            "tracker": getattr(self, "tracker_name", "bytetrack.yaml"),
            "imgsz": self.detector_cfg.imgsz,
            "conf": self.detector_cfg.conf,
            "classes": self._class_ids or None,
            "verbose": False,
        }
        if self.detector_cfg.device and self.detector_cfg.device != "auto":
            options["device"] = self.detector_cfg.device
        results = model.track(frame, **options)
        return self._to_tracks(results)

    def _to_tracks(self, results: Any) -> list[Track]:
        tracks: list[Track] = []
        if not results:
            return tracks
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return tracks
        names = getattr(self._model, "names", None) or {}
        xyxy = as_list(boxes.xyxy)
        conf = as_list(boxes.conf)
        cls = as_list(boxes.cls)
        ids = as_list(getattr(boxes, "id", None))
        for i, box in enumerate(xyxy):
            raw_id = _scalar(ids[i]) if i < len(ids) else None
            track_id = int(raw_id) if raw_id is not None else -(i + 1)
            class_id = int(cls[i])
            label = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
            if track_id > 0:
                self._ages[track_id] += 1
            tracks.append(
                Track(
                    track_id=track_id,
                    label=str(label),
                    conf=float(conf[i]),
                    box=[float(v) for v in box],
                    age_frames=self._ages.get(track_id, 0),
                )
            )
        return tracks


def create_tracker(cfg: TrackerConfig, detector_cfg: DetectorConfig | None = None) -> Tracker:
    """Build the configured tracker. ByteTrack/BotSort requires detector settings."""
    if cfg.type in {"bytetrack", "botsort"} and detector_cfg is not None:
        tracker = UltralyticsByteTrack(cfg, detector_cfg)
        if cfg.type == "botsort":
            tracker.tracker_name = "botsort.yaml"
        return tracker
    return SimpleTracker(cfg)
