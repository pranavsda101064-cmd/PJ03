"""Railway scene understanding, train speed estimation, and deterministic risk alerts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from common.railway_config import RailwayConfig
from common.schemas import Track
from perception.events import point_in_polygon


def center_norm(box: list[float], frame_shape: tuple[int, ...] | None) -> tuple[float, float]:
    """Return the normalized center of a box."""
    height = float(frame_shape[0]) if frame_shape and len(frame_shape) > 0 else 1.0
    width = float(frame_shape[1]) if frame_shape and len(frame_shape) > 1 else 1.0
    return ((box[0] + box[2]) / 2.0 / width, (box[1] + box[3]) / 2.0 / height)


def _center_px(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _area(box: list[float]) -> float:
    return max(0.0, (box[2] - box[0]) * (box[3] - box[1]))


@dataclass
class _ElephantState:
    zones: set[str] = field(default_factory=set)
    events: set[str] = field(default_factory=set)
    last_ts: float = 0.0


class RailwayEngine:
    """Turns generic tracks into railway events, train speed, and a risk level."""

    def __init__(self, cfg: RailwayConfig, elephants: set[str] | None = None) -> None:
        self.cfg = cfg
        self.elephant_labels = elephants or {"elephant"}
        self.train_label = cfg.classes.get("train", "train")
        self._elephants: dict[str, _ElephantState] = {}
        self._trains: dict[int, dict[str, Any]] = {}
        self._risk = "none"
        self._detail: dict[str, Any] = {}
        self._train_state = "unknown"
        self._train_speed_kmh = 0.0
        self._pending: dict[tuple[str, str], int] = {}

    def reset(self) -> None:
        """Clear railway state."""
        self._elephants.clear()
        self._trains.clear()
        self._risk = "none"
        self._detail = {}
        self._train_state = "unknown"
        self._train_speed_kmh = 0.0
        self._pending.clear()

    def _confirm(self, key: tuple[str, str], condition: bool) -> bool:
        need = max(1, int(self.cfg.alerts.consecutive_frames))
        if not condition:
            self._pending.pop(key, None)
            return False
        count = self._pending.get(key, 0) + 1
        self._pending[key] = count
        if count >= need:
            self._pending.pop(key, None)
            return True
        return False

    def _zone(self, name: str, point: tuple[float, float]) -> bool:
        polygon = getattr(self.cfg, name, [])
        return bool(polygon) and point_in_polygon(point[0], point[1], polygon)

    @property
    def risk(self) -> str:
        return self._risk

    @property
    def detail(self) -> dict[str, Any]:
        return dict(self._detail)

    @property
    def train_state(self) -> str:
        return self._train_state

    @property
    def train_speed_kmh(self) -> float:
        return self._train_speed_kmh

    def _estimate_train_speed_kmh(
        self,
        box: list[float],
        prev_px: tuple[float, float],
        dt: float,
        area_growth: float,
        prev_kmh: float,
    ) -> float:
        cx_px, cy_px = _center_px(box)
        dist_px = math.hypot(cx_px - prev_px[0], cy_px - prev_px[1])
        px_per_s = dist_px / max(0.05, dt)
        box_h = max(32.0, float(box[3] - box[1]))
        ppm = (
            float(self.cfg.calibration.pixels_per_meter)
            if self.cfg.calibration.enabled and self.cfg.calibration.pixels_per_meter
            else box_h / 4.2
        )
        lateral_kmh = (px_per_s / max(1.0, ppm)) * 3.6
        # Head-on approach contributes via apparent expansion rate.
        approach_kmh = max(0.0, area_growth) * 45.0
        raw_kmh = min(160.0, max(lateral_kmh, approach_kmh))
        if raw_kmh < 2.5 and abs(area_growth) < 0.02:
            raw_kmh = 0.0
        smoothed = 0.65 * prev_kmh + 0.35 * raw_kmh if prev_kmh > 0.0 else raw_kmh
        return round(smoothed, 1)

    def update(
        self,
        tracks: list[Track],
        ts: float,
        frame_shape: tuple[int, ...] | None = None,
    ) -> tuple[list[Track], list[tuple[str, int | None, str | None, dict[str, Any]]]]:
        """Update railway state and return events to be materialized with evidence."""
        alerts: list[tuple[str, int | None, str | None, dict[str, Any]]] = []
        output: list[Track] = []
        train_approaching = False
        train_seen = False
        max_train_kmh = 0.0
        for track in tracks:
            point = center_norm(track.box, frame_shape)
            in_track = self._zone("track_zone", point)
            in_danger = self._zone("danger_zone", point)
            in_approach = self._zone("approach_zone", point)
            if track.label == self.train_label:
                train_seen = True
                px_now = _center_px(track.box)
                state = self._trains.setdefault(
                    track.track_id,
                    {"area": _area(track.box), "ts": ts, "center": point, "px": px_now, "kmh": 0.0, "state": "static"},
                )
                dt = max(0.05, ts - state["ts"])
                area_growth = (_area(track.box) - state["area"]) / max(1.0, state["area"]) / dt
                speed_kmh = self._estimate_train_speed_kmh(
                    track.box, state.get("px", px_now), dt, area_growth, float(state.get("kmh", 0.0))
                )
                approach = float(track.approach_rate or 0.0)
                moving = abs(track.speed or 0.0) > 0.005 or area_growth > 0.02 or speed_kmh >= 3.0
                train_state = "incoming" if (approach > 0.01 or area_growth > 0.05 or speed_kmh >= 5.0) and moving else "static" if moving else "stationary"
                state.update({"area": _area(track.box), "ts": ts, "center": point, "px": px_now, "kmh": speed_kmh, "state": train_state})
                max_train_kmh = max(max_train_kmh, speed_kmh)
                if train_state == "incoming":
                    train_approaching = True
                beh = f"{train_state} {speed_kmh:.0f} km/h" if speed_kmh >= 2.5 else train_state
                output.append(
                    track.model_copy(
                        update={
                            "behaviour": beh,
                            "speed": speed_kmh,
                            "zone": "train_approach" if in_approach else track.zone,
                        }
                    )
                )
                continue
            if track.label not in self.elephant_labels:
                output.append(track)
                continue
            animal_id = track.elephant_id or f"T{track.track_id}"
            state = self._elephants.setdefault(animal_id, _ElephantState(last_ts=ts))
            state.last_ts = ts
            current = set()
            if in_track:
                current.add("track")
            if in_danger:
                current.add("danger")
            if in_approach:
                current.add("approach")
            if "danger" in current and "danger" not in state.zones and self._confirm((animal_id, "danger"), True):
                alerts.append(("elephant_enter_danger_zone", track.track_id, track.label, {"elephant_id": animal_id, "zone": "danger_zone"}))
            if "track" in current and "track" not in state.zones and self._confirm((animal_id, "track"), True):
                alerts.append(("elephant_on_track", track.track_id, track.label, {"elephant_id": animal_id, "zone": "track_zone"}))
            if "track" not in current and "track" in state.zones and self._confirm((animal_id, "cleared"), True):
                alerts.append(("elephant_cleared", track.track_id, track.label, {"elephant_id": animal_id, "reason": "left_track"}))
            if "danger" in current and "danger" not in state.zones and in_track is False and self._confirm((animal_id, "crossing"), True):
                alerts.append(("elephant_crossing", track.track_id, track.label, {"elephant_id": animal_id, "zone": "danger_zone"}))
            state.zones = current
            risk = "high" if in_track else "medium" if in_danger else "low"
            zone_name = "track_zone" if in_track else "danger_zone" if in_danger else "approach_zone" if in_approach else track.zone
            crossing_beh = "crossing_track" if in_track else "entering_danger" if in_danger else track.behaviour
            output.append(track.model_copy(update={"zone": zone_name, "risk": risk, "behaviour": crossing_beh}))
        for animal_id, state in list(self._elephants.items()):
            if ts - state.last_ts > 5.0:
                self._elephants.pop(animal_id, None)
        self._train_state = "incoming" if train_approaching else "stationary" if train_seen else "unknown"
        self._train_speed_kmh = round(max_train_kmh, 1) if train_seen else 0.0
        on_track = any(track.label in self.elephant_labels and track.risk == "high" for track in output)
        in_danger = any(track.label in self.elephant_labels and track.risk in {"high", "medium"} for track in output)
        risk_level = "high" if on_track or (train_approaching and in_danger) else "medium" if in_danger or train_approaching else "low" if train_seen else "none"
        self._risk = risk_level
        self._detail = {
            "elephants": sum(1 for track in output if track.label in self.elephant_labels),
            "elephants_on_track": sum(1 for track in output if track.label in self.elephant_labels and track.risk == "high"),
            "train_state": self._train_state,
            "train_approaching": train_approaching,
            "train_speed_kmh": self._train_speed_kmh,
            "risk_level": risk_level,
        }
        if risk_level == "high" and self._confirm(("system", "risk_high"), True):
            alerts.append(("collision_risk_high", None, None, self._detail))
        return output, alerts
