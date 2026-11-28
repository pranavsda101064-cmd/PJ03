"""YOLO object detector via Ultralytics."""

from __future__ import annotations

from typing import Any

import numpy as np

from common.config import DetectorConfig
from common.interfaces import Detector
from common.schemas import Detection


def as_list(value: Any) -> list[Any]:
    """Convert tensors, arrays, or sequences to a plain list."""
    if value is None:
        return []
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def class_ids(names: Any, wanted: list[str]) -> list[int]:
    """Map configured class names to model class ids."""
    if not wanted:
        return []
    wanted_set = set(wanted)
    if isinstance(names, dict):
        pairs = names.items()
    else:
        pairs = enumerate(names)
    return [int(idx) for idx, name in pairs if name in wanted_set]


class YoloDetector(Detector):
    """Ultralytics YOLO detector restricted to configured classes."""

    def __init__(self, cfg: DetectorConfig, model: Any | None = None) -> None:
        self.cfg = cfg
        self._model = model
        self._class_ids: list[int] | None = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.cfg.weights)
        if self._class_ids is None:
            self._class_ids = class_ids(self._model.names, self.cfg.classes)
        return self._model

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect configured objects in one BGR frame."""
        model = self._ensure_model()
        options: dict[str, Any] = {
            "imgsz": self.cfg.imgsz,
            "conf": self.cfg.conf,
            "classes": self._class_ids or None,
            "verbose": False,
        }
        if self.cfg.device and self.cfg.device != "auto":
            options["device"] = self.cfg.device
        results = model.predict(frame, **options)
        return self._to_detections(results)

    def _to_detections(self, results: Any) -> list[Detection]:
        detections: list[Detection] = []
        if not results:
            return detections
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return detections
        names = self._model.names
        wanted = set(self.cfg.classes)
        xyxy = as_list(boxes.xyxy)
        conf = as_list(boxes.conf)
        cls = as_list(boxes.cls)
        for i, box in enumerate(xyxy):
            label = names[int(cls[i])] if isinstance(names, dict) else names[int(cls[i])]
            if wanted and label not in wanted:
                continue
            detections.append(
                Detection(
                    label=str(label),
                    conf=float(conf[i]),
                    box=[float(v) for v in box],
                )
            )
        return detections
