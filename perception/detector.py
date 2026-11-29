"""YOLO object detector via Ultralytics with open vocabulary modes."""

from __future__ import annotations

from typing import Any

import numpy as np

from common.config import DetectorConfig
from common.interfaces import Detector
from common.schemas import Detection

YOLO: Any | None = None
YOLOWorld: Any | None = None
YOLOE: Any | None = None


def _resolve(name: str) -> Any:
    """Resolve an Ultralytics class lazily so tests can patch it."""
    patched = globals().get(name)
    if patched is not None:
        return patched
    import ultralytics

    return getattr(ultralytics, name)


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
    if not wanted or names is None:
        return []
    wanted_set = set(wanted)
    if isinstance(names, dict):
        pairs = names.items()
    else:
        pairs = enumerate(names)
    return [int(idx) for idx, name in pairs if name in wanted_set]


def prompt_labels(cfg: DetectorConfig) -> list[str]:
    """Return open vocabulary prompts, falling back to configured classes."""
    prompts = [str(item).strip() for item in (getattr(cfg, "prompts", None) or []) if str(item).strip()]
    if prompts:
        return prompts
    return [str(item).strip() for item in (getattr(cfg, "classes", None) or []) if str(item).strip()]


def effective_classes(cfg: DetectorConfig) -> list[str]:
    """Return the labels to keep for the active detector mode."""
    classes = [str(item).strip() for item in (getattr(cfg, "classes", None) or []) if str(item).strip()]
    if classes:
        return classes
    mode = (getattr(cfg, "mode", "coco") or "coco").lower()
    if mode in ("world", "yoloe"):
        return prompt_labels(cfg)
    return []


def _build_world(cfg: DetectorConfig, labels: list[str]) -> Any:
    """Build a YOLOWorld model and apply text prompts when present."""
    world_class = _resolve("YOLOWorld")
    model = world_class(getattr(cfg, "world_weights", "yolov8s-worldv2.pt"))
    setter = getattr(model, "set_classes", None)
    if labels and callable(setter):
        setter(labels)
    return model


def _build_yoloe(cfg: DetectorConfig, labels: list[str]) -> Any:
    """Build a YOLOE model and apply text prompt embeddings when possible."""
    yoloe_class = _resolve("YOLOE")
    model = yoloe_class(getattr(cfg, "yoloe_weights", "yoloe-11s-seg.pt"))
    if not labels:
        return model
    setter = getattr(model, "set_classes", None)
    if not callable(setter):
        raise RuntimeError("YOLOE model has no set_classes method")
    embedder = getattr(model, "get_text_pe", None)
    if callable(embedder):
        setter(labels, embedder(labels))
    else:
        setter(labels)
    return model


def create_yolo_model(cfg: DetectorConfig) -> Any:
    """Build the Ultralytics model for the configured detector mode.

    Modes:
    coco and custom load cfg.weights with plain YOLO.
    world loads cfg.world_weights and sets prompt labels.
    yoloe loads cfg.yoloe_weights, tries text prompt setup, and falls back
    to YOLOWorld when the YOLOE prompt path fails.
    """
    mode = (getattr(cfg, "mode", "coco") or "coco").lower()
    labels = prompt_labels(cfg)
    if mode == "world":
        return _build_world(cfg, labels)
    if mode == "yoloe":
        try:
            return _build_yoloe(cfg, labels)
        except Exception:
            return _build_world(cfg, labels)
    yolo_class = _resolve("YOLO")
    return yolo_class(getattr(cfg, "weights", "yolo11n.pt"))


class YoloDetector(Detector):
    """Ultralytics YOLO detector restricted to configured classes."""

    def __init__(self, cfg: DetectorConfig, model: Any | None = None) -> None:
        self.cfg = cfg
        self._model = model
        self._class_ids: list[int] | None = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            self._model = create_yolo_model(self.cfg)
        if self._class_ids is None:
            names = getattr(self._model, "names", None)
            self._class_ids = class_ids(names, effective_classes(self.cfg))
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
        names = getattr(self._model, "names", None) or {}
        wanted = set(effective_classes(self.cfg))
        xyxy = as_list(boxes.xyxy)
        conf = as_list(boxes.conf)
        cls = as_list(boxes.cls)
        for i, box in enumerate(xyxy):
            class_id = int(cls[i])
            label = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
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
