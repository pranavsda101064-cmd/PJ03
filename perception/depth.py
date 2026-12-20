"""Heuristic and model-backed relative depth for railway perception."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from common.config import DepthConfig
from common.interfaces import Detector
from common.schemas import Detection, Track


def box_area(box: list[float]) -> float:
    """Return the pixel area of an xyxy box."""
    return max(0.0, (box[2] - box[0]) * (box[3] - box[1]))


class DepthEstimator:
    """Estimates relative closeness from bbox size with optional model backend."""

    def __init__(self, cfg: DepthConfig) -> None:
        self.cfg = cfg
        self._model: Any | None = None
        self._history: dict[int, list[tuple[float, float]]] = {}

    def _model_depth(self, frame: np.ndarray, box: list[float]) -> float | None:
        if self._model is None:
            return None
        try:
            x1, y1, x2, y2 = [int(v) for v in box]
            crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            if crop.size == 0:
                return None
            result = self._model.infer(crop)
            return float(np.asarray(result).mean())
        except Exception:
            return None

    def estimate(self, tracks: list[Track], frame: np.ndarray, ts: float) -> list[Track]:
        """Attach relative depth and approach rate to each track."""
        if not self.cfg.enabled:
            return tracks
        height, width = frame.shape[:2]
        frame_area = float(max(1, width * height))
        output: list[Track] = []
        for track in tracks:
            area_ratio = box_area(track.box) / frame_area
            closeness = min(1.0, max(0.0, area_ratio * 6.0))
            model_value = self._model_depth(frame, track.box)
            if model_value is not None:
                closeness = 1.0 / (1.0 + max(0.0, model_value))
            history = self._history.setdefault(track.track_id, [])
            history.append((ts, closeness))
            history[:] = [item for item in history if ts - item[0] <= 3.0]
            approach = 0.0
            if len(history) >= 2:
                dt = history[-1][0] - history[0][0]
                if dt > 1e-6:
                    approach = (history[-1][1] - history[0][1]) / dt
            output.append(
                track.model_copy(
                    update={
                        "depth_rel": round(closeness, 4),
                        "approach_rate": round(approach, 4),
                    }
                )
            )
        return output

    def reset(self) -> None:
        """Clear depth history."""
        self._history.clear()
