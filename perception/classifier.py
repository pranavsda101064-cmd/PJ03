"""Species classifier for detector crops."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from common.config import ClassifierConfig

LOGGER = logging.getLogger(__name__)


class SpeciesClassifier:
    """Classify one cropped animal box with a trained YOLO classifier."""

    def __init__(self, cfg: ClassifierConfig, model: Any | None = None) -> None:
        self.cfg = cfg
        self._model = model

    def _ensure(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.cfg.weights)
        return self._model

    def classify(self, frame: np.ndarray, box: list[float]) -> tuple[str | None, float, list[tuple[str, float]]]:
        """Return the top species, confidence, and top three alternatives."""
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = box
        pad_x = (x2 - x1) * 0.05
        pad_y = (y2 - y1) * 0.05
        left = max(0, min(width - 1, int(x1 - pad_x)))
        top = max(0, min(height - 1, int(y1 - pad_y)))
        right = max(left + 1, min(width, int(x2 + pad_x)))
        bottom = max(top + 1, min(height, int(y2 + pad_y)))
        crop = frame[top:bottom, left:right]
        if crop.size == 0:
            return None, 0.0, []
        model = self._ensure()
        results = model.predict(
            crop,
            imgsz=self.cfg.imgsz,
            device=None if self.cfg.device in {"", "auto"} else self.cfg.device,
            verbose=False,
        )
        if not results:
            return None, 0.0, []
        probs = getattr(results[0], "probs", None)
        if probs is None:
            return None, 0.0, []
        names = getattr(model, "names", {}) or {}
        raw_indices = getattr(probs, "top5", None)
        raw_conf = getattr(probs, "top5conf", None)
        if raw_indices is None or raw_conf is None:
            return None, 0.0, []
        top_indices = raw_indices.tolist() if hasattr(raw_indices, "tolist") else list(raw_indices)
        top_conf = raw_conf.tolist() if hasattr(raw_conf, "tolist") else list(raw_conf)
        items: list[tuple[str, float]] = []
        for index, score in zip(top_indices, top_conf):
            class_id = int(index)
            name = names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id)
            items.append((str(name), float(score)))
        if not items:
            return None, 0.0, []
        label, confidence = items[0]
        return label, confidence, items[:3]
