"""Per track motion, behaviour, grouping, and animal interaction analysis."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import hypot
from typing import Iterable
from uuid import uuid4

from common.config import BehaviourConfig
from common.schemas import BehaviourSegment, Event, Track, TrackSummary

Point = tuple[float, float, float]

ANIMAL_LABELS = frozenset(
    {
        "dog",
        "cat",
        "bird",
        "horse",
        "sheep",
        "cow",
        "goat",
        "pig",
        "rabbit",
        "deer",
        "fox",
        "bear",
        "elephant",
        "zebra",
        "giraffe",
        "chicken",
        "duck",
        "lion",
        "tiger",
        "mouse",
    }
)

_HISTORY_CAP = 600
_PATH_CAP = 300
_MIN_PATH_STEP = 0.005


def normalized_center(box: list[float], frame_shape: tuple[int, ...] | None) -> tuple[float, float]:
    """Return the box center in normalized frame coordinates."""
    x1, y1, x2, y2 = box
    if frame_shape and len(frame_shape) >= 2:
        height = float(frame_shape[0])
        width = float(frame_shape[1])
        if width > 0 and height > 0:
            return ((x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height)
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class _TrackState:
    label: str
    points: deque[Point] = field(default_factory=lambda: deque(maxlen=_HISTORY_CAP))
    first_ts: float = 0.0
    last_ts: float = 0.0
    frames: int = 0
    behaviour: str | None = None
    direction: str | None = None
    speed: float = 0.0
    group_id: int | None = None
    zones: list[str] = field(default_factory=list)
    max_speed: float = 0.0
    path: list[list[float]] = field(default_factory=list)
    last_path_point: tuple[float, float] | None = None
    segment_behaviour: str | None = None
    segment_start: float | None = None


class BehaviourEngine:
    """Derives speed, direction, behaviour, and grouping for tracked objects."""

    def __init__(
        self,
        cfg: BehaviourConfig,
        animal_labels: Iterable[str] | None = None,
    ) -> None:
        self.cfg = cfg
        self.animal_labels = frozenset(animal_labels) if animal_labels is not None else ANIMAL_LABELS
        self._tracks: dict[int, _TrackState] = {}
        self._events: list[Event] = []
        self._pending: dict[tuple, int] = {}
        self._announced_groups: set[int] = set()
        self._announced_interactions: set[tuple[int, int]] = set()
        self._emitted_behaviour: dict[int, str] = {}
        self._segments: list[BehaviourSegment] = []

    def reset(self) -> None:
        """Clear all track history, grouping, and pending events."""
        self._tracks.clear()
        self._events.clear()
        self._pending.clear()
        self._announced_groups.clear()
        self._announced_interactions.clear()
        self._emitted_behaviour.clear()
        self._segments.clear()

    def _need(self) -> int:
        return max(self.cfg.min_track_frames, 1)

    def _confirm(self, key: tuple, condition: bool) -> bool:
        if not condition:
            self._pending.pop(key, None)
            return False
        count = self._pending.get(key, 0) + 1
        if count >= self._need():
            self._pending.pop(key, None)
            return True
        self._pending[key] = count
        return False

    def _prune(self, state: _TrackState, ts: float) -> None:
        cutoff = ts - max(self.cfg.window_s, 0.0)
        while len(state.points) > 1 and state.points[0][0] < cutoff:
            state.points.popleft()

    def _speed(self, state: _TrackState) -> float:
        if len(state.points) < 2:
            return 0.0
        first = state.points[0]
        last = state.points[-1]
        dt = last[0] - first[0]
        if dt <= 1e-6:
            return 0.0
        return _distance((first[1], first[2]), (last[1], last[2])) / dt

    def _direction(self, state: _TrackState) -> str:
        if len(state.points) < 2 or state.speed < self.cfg.stationary_speed:
            return "stationary"
        first = state.points[0]
        last = state.points[-1]
        dx = last[1] - first[1]
        dy = last[2] - first[2]
        if abs(dx) >= abs(dy):
            return "right" if dx > 0 else "left"
        return "down" if dy > 0 else "up"

    def _behaviour(self, state: _TrackState) -> str | None:
        if state.frames < self._need():
            return None
        if state.speed < self.cfg.stationary_speed:
            return "stationary"
        if state.speed >= self.cfg.running_speed:
            return "running"
        return "walking"

    def _sample_path(self, state: _TrackState, center: tuple[float, float]) -> None:
        last = state.last_path_point
        if last is not None and _distance(last, center) < _MIN_PATH_STEP:
            return
        if len(state.path) >= _PATH_CAP:
            state.path = state.path[::2]
        state.path.append([round(center[0], 6), round(center[1], 6)])
        state.last_path_point = center

    def _update_segment(self, state: _TrackState, track_id: int, ts: float) -> None:
        behaviour = state.behaviour
        if behaviour is None:
            return
        if state.segment_behaviour is None:
            state.segment_behaviour = behaviour
            state.segment_start = ts
            return
        if behaviour != state.segment_behaviour:
            start = state.segment_start if state.segment_start is not None else ts
            self._segments.append(
                BehaviourSegment(
                    track_id=track_id,
                    label=state.label,
                    behaviour=state.segment_behaviour,
                    start_ts=start,
                    end_ts=ts,
                )
            )
            state.segment_behaviour = behaviour
            state.segment_start = ts

    def _emit(self, event_type: str, ts: float, track_id: int | None, label: str | None, detail: dict) -> None:
        self._events.append(
            Event(
                id=uuid4().hex[:12],
                ts=ts,
                type=event_type,
                track_id=track_id,
                label=label,
                detail=dict(detail),
            )
        )

    def _compute_groups(self, drafts: list[tuple[Track, _TrackState, tuple[float, float]]]) -> dict[int, int]:
        by_label: dict[str, list[tuple[int, tuple[float, float]]]] = {}
        for track, state, center in drafts:
            if state.frames < self._need():
                continue
            by_label.setdefault(track.label, []).append((track.track_id, center))
        group_map: dict[int, int] = {}
        for items in by_label.values():
            if len(items) < 2:
                continue
            parent = {track_id: track_id for track_id, _ in items}

            def find(node: int) -> int:
                while parent[node] != node:
                    parent[node] = parent[parent[node]]
                    node = parent[node]
                return node

            for index in range(len(items)):
                for other in range(index + 1, len(items)):
                    if _distance(items[index][1], items[other][1]) <= self.cfg.group_distance:
                        root_a = find(items[index][0])
                        root_b = find(items[other][0])
                        if root_a != root_b:
                            parent[root_b] = root_a
            components: dict[int, list[int]] = {}
            for track_id, _ in items:
                components.setdefault(find(track_id), []).append(track_id)
            for members in components.values():
                if len(members) < 2:
                    continue
                group_id = min(members)
                for track_id in members:
                    group_map[track_id] = group_id
        return group_map

    def _emit_group_events(
        self,
        group_map: dict[int, int],
        drafts: list[tuple[Track, _TrackState, tuple[float, float]]],
        ts: float,
    ) -> None:
        labels = {track.track_id: track.label for track, _, _ in drafts}
        current: dict[int, list[int]] = {}
        for track_id, group_id in group_map.items():
            current.setdefault(group_id, []).append(track_id)
        for key in [key for key in self._pending if key[0] == "group" and key[1] not in current]:
            self._pending.pop(key, None)
        for key in [key for key in self._pending if key[0] == "sepg" and key[1] in current]:
            self._pending.pop(key, None)
        for group_id, members in current.items():
            if group_id in self._announced_groups:
                continue
            if self._confirm(("group", group_id), True):
                self._announced_groups.add(group_id)
                self._emit(
                    "herd_grouping",
                    ts,
                    group_id,
                    labels.get(group_id),
                    {"group_id": group_id, "members": sorted(members), "size": len(members)},
                )
        for group_id in list(self._announced_groups):
            if group_id in current:
                continue
            if self._confirm(("sepg", group_id), True):
                self._announced_groups.discard(group_id)
                self._emit("herd_separation", ts, group_id, labels.get(group_id), {"group_id": group_id})

    def _emit_interaction_events(
        self,
        drafts: list[tuple[Track, _TrackState, tuple[float, float]]],
        ts: float,
    ) -> None:
        persons = [
            (track.track_id, center)
            for track, state, center in drafts
            if track.label == "person" and state.frames >= self._need()
        ]
        animals = [
            (track.track_id, center)
            for track, state, center in drafts
            if track.label in self.animal_labels and state.frames >= self._need()
        ]
        current: set[tuple[int, int]] = set()
        for person_id, person_center in persons:
            for animal_id, animal_center in animals:
                if _distance(person_center, animal_center) <= self.cfg.interaction_distance:
                    current.add((person_id, animal_id))
        for key in [key for key in self._pending if key[0] == "inter" and key[1:] not in current]:
            self._pending.pop(key, None)
        for pair in current:
            if pair in self._announced_interactions:
                continue
            if self._confirm(("inter", pair[0], pair[1]), True):
                self._announced_interactions.add(pair)
                distance = _distance(
                    next(center for tid, center in persons if tid == pair[0]),
                    next(center for tid, center in animals if tid == pair[1]),
                )
                self._emit(
                    "human_animal_interaction",
                    ts,
                    pair[0],
                    "person",
                    {"person_id": pair[0], "animal_id": pair[1], "distance": round(distance, 4)},
                )
        for pair in list(self._announced_interactions):
            if pair not in current:
                self._announced_interactions.discard(pair)

    def _emit_behaviour_events(self, state: _TrackState, track_id: int, label: str, ts: float) -> None:
        behaviour = state.behaviour
        if behaviour is None:
            return
        if self._emitted_behaviour.get(track_id) == behaviour:
            self._pending.pop(("beh", track_id, behaviour), None)
            return
        if not self._confirm(("beh", track_id, behaviour), True):
            return
        self._emitted_behaviour[track_id] = behaviour
        event_type: str | None = None
        if behaviour == "running":
            event_type = "unusual_motion" if label == "person" else "animal_running"
        elif behaviour == "stationary" and label != "person":
            event_type = "animal_stationary"
        if event_type is None:
            return
        self._emit(
            event_type,
            ts,
            track_id,
            label,
            {"behaviour": behaviour, "label": label, "speed": round(state.speed, 4), "direction": state.direction},
        )

    def update(
        self,
        tracks: list[Track],
        ts: float,
        frame_shape: tuple[int, ...] | None = None,
    ) -> list[Track]:
        """Update motion state and return track copies with behaviour fields set."""
        if not self.cfg.enabled:
            return [track.model_copy() for track in tracks]
        drafts: list[tuple[Track, _TrackState, tuple[float, float]]] = []
        for track in tracks:
            center = normalized_center(track.box, frame_shape)
            state = self._tracks.get(track.track_id)
            if state is None:
                state = _TrackState(label=track.label, first_ts=ts)
                self._tracks[track.track_id] = state
            state.label = track.label
            state.frames += 1
            state.last_ts = max(state.last_ts, ts)
            state.points.append((ts, center[0], center[1]))
            self._prune(state, ts)
            state.speed = self._speed(state)
            state.max_speed = max(state.max_speed, state.speed)
            state.direction = self._direction(state)
            state.behaviour = self._behaviour(state)
            if track.zone and track.zone not in state.zones:
                state.zones.append(track.zone)
            self._sample_path(state, center)
            self._update_segment(state, track.track_id, ts)
            drafts.append((track, state, center))

        group_map = self._compute_groups(drafts)
        self._emit_group_events(group_map, drafts, ts)
        self._emit_interaction_events(drafts, ts)

        result: list[Track] = []
        for track, state, _ in drafts:
            state.group_id = group_map.get(track.track_id)
            self._emit_behaviour_events(state, track.track_id, track.label, ts)
            result.append(
                track.model_copy(
                    update={
                        "speed": round(state.speed, 6),
                        "direction": state.direction,
                        "behaviour": state.behaviour,
                        "group_id": state.group_id,
                    }
                )
            )
        return result

    def drain_events(self) -> list[Event]:
        """Return and clear behaviour events accumulated since the last drain."""
        events = self._events
        self._events = []
        return events

    def summarize(self) -> list[TrackSummary]:
        """Return accumulated per track summaries."""
        summaries: list[TrackSummary] = []
        for track_id, state in sorted(self._tracks.items()):
            summaries.append(
                TrackSummary(
                    track_id=track_id,
                    label=state.label,
                    first_ts=state.first_ts,
                    last_ts=state.last_ts,
                    frames=state.frames,
                    zones=list(state.zones),
                    behaviour=state.behaviour or "unknown",
                    max_speed=round(state.max_speed, 6),
                    path=[list(point) for point in state.path],
                )
            )
        return summaries

    def segments(self) -> list[BehaviourSegment]:
        """Return closed behaviour segments plus the currently open ones."""
        segments = list(self._segments)
        for track_id, state in sorted(self._tracks.items()):
            if state.segment_behaviour is None or state.segment_start is None:
                continue
            segments.append(
                BehaviourSegment(
                    track_id=track_id,
                    label=state.label,
                    behaviour=state.segment_behaviour,
                    start_ts=state.segment_start,
                    end_ts=state.last_ts,
                )
            )
        return sorted(segments, key=lambda segment: (segment.track_id, segment.start_ts))
