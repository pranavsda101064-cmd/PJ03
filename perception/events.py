"""Zone aware event generation with debouncing and evidence capture."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from common.config import EventsConfig
from common.schemas import Event, FaceResult, PoseResult, Track

Polygon = list[list[float]]


def point_in_polygon(px: float, py: float, polygon: Polygon) -> bool:
    """Ray casting test for a point inside a polygon in normalized coordinates."""
    if len(polygon) < 3:
        return False
    inside = False
    count = len(polygon)
    j = count - 1
    for i in range(count):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > py) != (yj > py):
            denom = yj - yi
            if denom != 0 and px < (xj - xi) * (py - yi) / denom + xi:
                inside = not inside
        j = i
    return inside


def _fourcc(code: str) -> int:
    if hasattr(cv2, "VideoWriter_fourcc"):
        return cv2.VideoWriter_fourcc(*code)
    return cv2.VideoWriter.fourcc(*code)


@dataclass
class _TrackState:
    label: str
    first_seen_ts: float
    last_seen_ts: float
    missed: int = 0
    zone: str | None = None
    is_admin: bool = False
    seen_admin: bool = False
    announced: bool = False
    animal_announced: bool = False
    unknown_announced: bool = False
    posture: str | None = None
    gesture: str | None = None
    behaviour: str | None = None
    last_box: list[float] = field(default_factory=list)


class EventEngine:
    """Turns tracks, faces, and poses into debounced events with evidence."""

    def __init__(self, cfg: EventsConfig, zones: dict[str, Polygon] | None = None) -> None:
        self.cfg = cfg
        self._zones: dict[str, Polygon] = dict(zones or {})
        self._tracks: dict[int, _TrackState] = {}
        self._pending: dict[tuple, int] = {}
        self._zone_pending: dict[int, list] = {}
        self._buffer: deque[tuple[float, np.ndarray]] = deque()
        self.evidence_dir = Path(cfg.evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)

    def set_zones(self, zones: dict[str, Polygon]) -> None:
        """Replace the runtime zones."""
        self._zones = dict(zones)

    def reset(self) -> None:
        """Clear per track state, used when the camera source changes."""
        self._tracks.clear()
        self._pending.clear()
        self._zone_pending.clear()
        self._buffer.clear()

    @property
    def zones(self) -> dict[str, Polygon]:
        """Current zones."""
        return dict(self._zones)

    def zone_for_track(self, track: Track, frame_shape: tuple[int, ...]) -> str | None:
        """Return the first configured zone that contains the track center."""
        height, width = frame_shape[0], frame_shape[1]
        if not width or not height:
            return None
        x1, y1, x2, y2 = track.box
        cx = (x1 + x2) / 2 / width
        cy = (y1 + y2) / 2 / height
        for name, polygon in self._zones.items():
            if point_in_polygon(cx, cy, polygon):
                return name
        return None

    def _confirm(self, key: tuple, condition: bool) -> bool:
        if not condition:
            self._pending.pop(key, None)
            return False
        count = self._pending.get(key, 0) + 1
        self._pending[key] = count
        return count == max(self.cfg.debounce_frames, 1)

    def _push_buffer(self, frame: np.ndarray, now: float) -> None:
        if not self.cfg.save_clips:
            return
        height, width = frame.shape[:2]
        scaled = frame
        longest = max(height, width)
        if longest > self.cfg.clip_max_side:
            scale = self.cfg.clip_max_side / longest
            scaled = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))))
        self._buffer.append((now, scaled))
        cutoff = now - self.cfg.clip_seconds
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()

    def _save_clip(self, event: Event, now: float) -> Path | None:
        frames = [frame for ts, frame in self._buffer if now - ts <= self.cfg.clip_seconds]
        if len(frames) < 2:
            return None
        height, width = frames[0].shape[:2]
        path = self.evidence_dir / f"{event.id}.mp4"
        writer = cv2.VideoWriter(str(path), _fourcc("mp4v"), float(self.cfg.clip_fps), (width, height))
        if not writer.isOpened():
            return None
        try:
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()
        return path

    def _make_event(
        self,
        event_type: str,
        now: float,
        track_id: int | None,
        label: str | None,
        zone: str | None,
        detail: dict[str, Any],
        frame: np.ndarray | None,
    ) -> Event:
        event = Event(
            id=uuid4().hex[:12],
            ts=now,
            type=event_type,
            track_id=track_id,
            label=label,
            zone=zone,
            detail=dict(detail),
        )
        if frame is not None:
            snapshot = self.evidence_dir / f"{event.id}.jpg"
            if cv2.imwrite(str(snapshot), frame):
                event.evidence_path = str(snapshot)
            if self.cfg.save_clips and event_type in self.cfg.important_events:
                clip = self._save_clip(event, now)
                if clip is not None:
                    event.detail["clip_path"] = str(clip)
        return event

    def _update_zone(
        self,
        state: _TrackState,
        track: Track,
        zone: str | None,
        now: float,
        frame: np.ndarray,
        events: list[Event],
    ) -> None:
        if zone == state.zone:
            self._zone_pending.pop(track.track_id, None)
            return
        pending = self._zone_pending.get(track.track_id)
        if pending is not None and pending[0] == zone:
            pending[1] += 1
        else:
            pending = [zone, 1]
            self._zone_pending[track.track_id] = pending
        if pending[1] >= max(self.cfg.debounce_frames, 1):
            if state.zone is not None:
                events.append(
                    self._make_event(
                        "object_exit_zone",
                        now,
                        track.track_id,
                        track.label,
                        state.zone,
                        {"to": zone},
                        frame,
                    )
                )
            if zone is not None:
                events.append(
                    self._make_event(
                        "object_enter_zone",
                        now,
                        track.track_id,
                        track.label,
                        zone,
                        {"from": state.zone},
                        frame,
                    )
                )
            state.zone = zone
            self._zone_pending.pop(track.track_id, None)

    def update(
        self,
        tracks: list[Track],
        frame: np.ndarray,
        face_results: list[FaceResult] | None = None,
        pose_results: list[PoseResult] | None = None,
        ts: float | None = None,
    ) -> list[Event]:
        """Process one frame and return any events that became confirmed."""
        now = ts if ts is not None else time.time()
        self._push_buffer(frame, now)
        face_map = {result.track_id: result for result in (face_results or [])}
        pose_map = {result.track_id: result for result in (pose_results or [])}
        events: list[Event] = []
        active: set[int] = set()
        for track in tracks:
            tid = track.track_id
            active.add(tid)
            state = self._tracks.get(tid)
            if state is None:
                state = _TrackState(label=track.label, first_seen_ts=now, last_seen_ts=now)
                self._tracks[tid] = state
            state.last_seen_ts = now
            state.missed = 0
            state.last_box = list(track.box)
            zone = self.zone_for_track(track, frame.shape) if self._zones else None

            if track.label == "person" and not state.announced:
                if self._confirm(("enter", tid), True):
                    state.announced = True
                    events.append(
                        self._make_event("person_enter", now, tid, track.label, zone, {}, frame)
                    )
            elif track.label != "person" and not state.animal_announced:
                if self._confirm(("animal_enter", tid), True):
                    state.animal_announced = True
                    events.append(
                        self._make_event("animal_enter", now, tid, track.label, zone, {}, frame)
                    )

            behaviour = track.behaviour
            if behaviour and behaviour != "unknown":
                if state.behaviour is None:
                    state.behaviour = behaviour
                elif behaviour != state.behaviour:
                    if self._confirm(("behaviour", tid, behaviour), True):
                        events.append(
                            self._make_event(
                                "behaviour_change",
                                now,
                                tid,
                                track.label,
                                zone,
                                {"from": state.behaviour, "to": behaviour},
                                frame,
                            )
                        )
                        state.behaviour = behaviour
                        self._pending.pop(("behaviour", tid, behaviour), None)
                else:
                    for key in [
                        key
                        for key in self._pending
                        if len(key) >= 2 and key[0] == "behaviour" and key[1] == tid
                    ]:
                        self._pending.pop(key, None)

            self._update_zone(state, track, zone, now, frame, events)

            face = face_map.get(tid)
            if face is not None:
                state.is_admin = face.is_admin

            if track.label == "person":
                if state.is_admin and not state.seen_admin:
                    if self._confirm(("admin_seen", tid), True):
                        state.seen_admin = True
                        state.unknown_announced = False
                        events.append(
                            self._make_event("admin_seen", now, tid, track.label, zone, {}, frame)
                        )
                if not state.is_admin and state.seen_admin:
                    if self._confirm(("admin_lost", tid), True):
                        state.seen_admin = False
                        events.append(
                            self._make_event("admin_lost", now, tid, track.label, zone, {}, frame)
                        )
                if not state.is_admin and not state.seen_admin and not state.unknown_announced:
                    if self._confirm(("unknown", tid), True):
                        state.unknown_announced = True
                        events.append(
                            self._make_event("unknown_person", now, tid, track.label, zone, {}, frame)
                        )

            pose = pose_map.get(tid)
            if pose is not None:
                if pose.posture != "unknown" and pose.posture != state.posture:
                    if state.posture is None:
                        state.posture = pose.posture
                    elif self._confirm(("posture", tid, pose.posture), True):
                        events.append(
                            self._make_event(
                                "posture_change",
                                now,
                                tid,
                                track.label,
                                zone,
                                {"from": state.posture, "to": pose.posture},
                                frame,
                            )
                        )
                        state.posture = pose.posture
                        self._pending.pop(("posture", tid, pose.posture), None)
                if pose.gesture is None:
                    state.gesture = None
                elif pose.gesture != state.gesture:
                    if self._confirm(("gesture", tid, pose.gesture), True):
                        events.append(
                            self._make_event(
                                "gesture",
                                now,
                                tid,
                                track.label,
                                zone,
                                {"gesture": pose.gesture},
                                frame,
                            )
                        )
                        state.gesture = pose.gesture
                        self._pending.pop(("gesture", tid, pose.gesture), None)

        for tid, state in list(self._tracks.items()):
            if tid in active:
                continue
            state.missed += 1
            if state.missed < max(self.cfg.debounce_frames, 1):
                continue
            if state.label == "person":
                events.append(
                    self._make_event(
                        "person_exit", now, tid, state.label, state.zone, {"age_frames": state.missed}, frame
                    )
                )
            elif state.animal_announced:
                events.append(
                    self._make_event(
                        "animal_exit", now, tid, state.label, state.zone, {"age_frames": state.missed}, frame
                    )
                )
            if state.zone is not None:
                events.append(
                    self._make_event(
                        "object_exit_zone", now, tid, state.label, state.zone, {"reason": "left_scene"}, frame
                    )
                )
            if state.seen_admin:
                events.append(
                    self._make_event("admin_lost", now, tid, state.label, state.zone, {"reason": "exit"}, frame)
                )
            del self._tracks[tid]
            self._zone_pending.pop(tid, None)
            for key in [key for key in self._pending if len(key) > 1 and key[1] == tid]:
                self._pending.pop(key, None)
        return events

    def emit_external(
        self,
        event_type: str,
        detail: dict[str, Any] | None = None,
        frame: np.ndarray | None = None,
        ts: float | None = None,
        track_id: int | None = None,
        label: str | None = None,
        zone: str | None = None,
    ) -> Event:
        """Inject an event from another subsystem, such as loud_sound."""
        now = ts if ts is not None else time.time()
        return self._make_event(event_type, now, track_id, label, zone, detail or {}, frame)
