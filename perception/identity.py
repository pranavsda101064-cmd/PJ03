"""Spatial + appearance identity memory that keeps one unique ID per elephant."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import cv2
import numpy as np

from common.schemas import Track


def center_of(box: list[float]) -> tuple[float, float]:
    """Return the center of an xyxy box."""
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def area_of(box: list[float]) -> float:
    """Return the area of an xyxy box."""
    return max(0.0, (box[2] - box[0]) * (box[3] - box[1]))


def box_iou(a: list[float], b: list[float]) -> float:
    """Compute IoU between two xyxy boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = area_of(a) + area_of(b) - inter
    return inter / union if union > 0.0 else 0.0


def format_display_id(elephant_id: str | None, track_id: int | None = None) -> str:
    """Convert internal ID like 'E001' into clean 'ID 1' display tag."""
    if elephant_id:
        raw = elephant_id.strip().upper()
        if raw.startswith("E") and raw[1:].isdigit():
            return f"ID {int(raw[1:])}"
        return raw
    if track_id is not None:
        return f"ID {int(track_id)}"
    return "ID ?"


def appearance_hist(frame: np.ndarray | None, box: list[float]) -> np.ndarray | None:
    """Compute a normalized HSV histogram from the inner 70% crop of a detection box."""
    if frame is None or frame.size == 0 or len(frame.shape) < 3:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return None
    mx, my = int(bw * 0.15), int(bh * 0.15)
    cx1 = max(0, min(w - 1, x1 + mx))
    cy1 = max(0, min(h - 1, y1 + my))
    cx2 = max(cx1 + 1, min(w, x2 - mx))
    cy2 = max(cy1 + 1, min(h, y2 - my))
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
    norm = cv2.normalize(hist, None).flatten()
    return norm


def hist_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Return histogram correlation in [0, 1], or 0.5 when unavailable."""
    if a is None or b is None:
        return 0.5
    score = float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_CORREL))
    return max(0.0, min(1.0, (score + 1.0) / 2.0))


@dataclass
class _AnimalState:
    animal_id: str
    center: tuple[float, float]
    area: float
    ts: float
    direction: tuple[float, float]
    frames: int
    box: list[float] = field(default_factory=list)
    hist: np.ndarray | None = None
    camera_id: str = "cam0"
    missing: int = 0


class SpatialIdentity:
    """Maintains stable unique IDs and suppresses duplicate elephant tracks."""

    def __init__(
        self,
        labels: Iterable[str] | None = None,
        max_distance: float = 0.14,
        max_gap_s: float = 10.0,
        reid_window_s: float = 30.0,
    ) -> None:
        self.labels = set(labels or ["elephant"])
        self.max_distance = max_distance
        self.max_gap_s = max_gap_s
        self.reid_window_s = reid_window_s
        self._by_track: dict[tuple[str, int], str] = {}
        self._animals: dict[str, _AnimalState] = {}
        self._next = 1

    def reset(self) -> None:
        """Clear identity state."""
        self._by_track.clear()
        self._animals.clear()
        self._next = 1

    def _new_id(self) -> str:
        value = f"E{self._next:03d}"
        self._next += 1
        return value

    def _direction(self, state: _AnimalState | None, center: tuple[float, float]) -> tuple[float, float]:
        if state is None:
            return (0.0, 0.0)
        return (center[0] - state.center[0], center[1] - state.center[1])

    def assign(
        self,
        tracks: list[Track],
        ts: float,
        frame_shape: tuple[int, ...] | None = None,
        frame: np.ndarray | None = None,
        camera_id: str = "cam0",
    ) -> list[Track]:
        """Assign unique elephant IDs and suppress duplicate or overlapping detections."""
        height = float(frame_shape[0]) if frame_shape and len(frame_shape) > 0 else 1.0
        width = float(frame_shape[1]) if frame_shape and len(frame_shape) > 1 else 1.0
        output: list[Track] = []
        seen_animals: set[str] = set()
        seen_boxes: list[list[float]] = []

        # Sort highest confidence first so duplicate suppression keeps the strongest box.
        ordered = sorted(tracks, key=lambda item: float(item.conf or 0.0), reverse=True)
        for track in ordered:
            if track.label not in self.labels:
                output.append(track)
                continue

            # Suppress overlapping duplicate boxes for the same elephant in one frame.
            if any(box_iou(track.box, prev) > 0.45 for prev in seen_boxes):
                continue

            cx, cy = center_of(track.box)
            nx, ny = cx / max(width, 1.0), cy / max(height, 1.0)
            area = area_of(track.box) / max(1.0, width * height)
            hist = appearance_hist(frame, track.box)
            track_key = (camera_id, track.track_id)
            known_id = self._by_track.get(track_key)
            candidate: _AnimalState | None = self._animals.get(known_id) if known_id else None

            if candidate is None:
                best_score = self.max_distance
                for animal in self._animals.values():
                    if animal.animal_id in seen_animals:
                        continue
                    age = ts - animal.ts
                    if animal.camera_id == camera_id:
                        if age > self.max_gap_s:
                            continue
                        dt = max(0.1, age)
                        px = animal.center[0] + animal.direction[0] / dt * 0.1
                        py = animal.center[1] + animal.direction[1] / dt * 0.1
                        dist = math.hypot(nx - px, ny - py)
                        size_penalty = 1.0 + abs(math.log(max(area, 1e-6) / max(animal.area, 1e-6)))
                        app_sim = hist_similarity(hist, animal.hist)
                        app_factor = 1.35 - 0.55 * app_sim
                        score = dist * size_penalty * app_factor
                        if score < best_score:
                            best_score = score
                            candidate = animal
                    elif age <= self.reid_window_s:
                        # Cross-camera re-identification using appearance + relative size.
                        app_sim = hist_similarity(hist, animal.hist)
                        size_ratio = abs(math.log(max(area, 1e-6) / max(animal.area, 1e-6)))
                        if app_sim >= 0.78 and size_ratio < 0.65:
                            candidate = animal
                            break

            if candidate is not None and candidate.animal_id in seen_animals:
                continue

            if candidate is None:
                duplicate = False
                for seen_id in seen_animals:
                    seen = self._animals.get(seen_id)
                    if seen is None:
                        continue
                    if math.hypot(nx - seen.center[0], ny - seen.center[1]) < (self.max_distance * 0.65):
                        duplicate = True
                        break
                if duplicate:
                    continue
                animal_id = self._new_id()
                candidate = _AnimalState(
                    animal_id=animal_id,
                    center=(nx, ny),
                    area=area,
                    ts=ts,
                    direction=(0.0, 0.0),
                    frames=0,
                    box=list(track.box),
                    hist=hist,
                    camera_id=camera_id,
                )
                self._animals[animal_id] = candidate

            direction = self._direction(candidate, (nx, ny))
            candidate.center = (nx, ny)
            candidate.area = area
            candidate.ts = ts
            candidate.direction = direction
            candidate.frames += 1
            candidate.missing = 0
            candidate.box = list(track.box)
            candidate.camera_id = camera_id
            if hist is not None:
                candidate.hist = hist if candidate.hist is None else (0.7 * candidate.hist + 0.3 * hist)
            self._by_track[track_key] = candidate.animal_id
            seen_animals.add(candidate.animal_id)
            seen_boxes.append(list(track.box))
            output.append(track.model_copy(update={"elephant_id": candidate.animal_id}))

        for animal_id, animal in list(self._animals.items()):
            if animal_id not in seen_animals:
                animal.missing += 1
                if ts - animal.ts > self.reid_window_s and animal.missing > max(15, int(self.max_gap_s * 10)):
                    self._animals.pop(animal_id, None)
        return output
