"""Structured scene reports for images, videos, and live segments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from common.schemas import BehaviourSegment, Event, SceneReport, Track, TrackSummary, ZoneSummary
from perception.behaviour import normalized_center

_PATH_CAP = 300
_MIN_PATH_STEP = 0.005


@dataclass
class _ObjectState:
    track_id: int
    label: str
    first_ts: float
    last_ts: float
    frames: int = 0
    zones: list[str] = field(default_factory=list)
    behaviour: str = "unknown"
    max_speed: float = 0.0
    path: list[list[float]] = field(default_factory=list)
    last_path_point: tuple[float, float] | None = None


class SceneGraph:
    """Accumulates track, event, and zone observations into one SceneReport."""

    def __init__(
        self,
        report_id: str | None = None,
        media_path: str | None = None,
        kind: str = "video",
    ) -> None:
        self.report_id = report_id or uuid4().hex[:12]
        self.media_path = media_path
        self.kind = kind
        self._objects: dict[int, _ObjectState] = {}
        self._events: list[Event] = []
        self._zones: dict[str, ZoneSummary] = {}
        self._summary = ""
        self._segments: list[BehaviourSegment] = []
        self._open_segments: dict[int, tuple[str, float, str]] = {}
        self._started_ts: float | None = None
        self._last_ts: float | None = None
        self._frames = 0

    def _sample_path(self, state: _ObjectState, center: tuple[float, float]) -> None:
        last = state.last_path_point
        if last is not None:
            dx = center[0] - last[0]
            dy = center[1] - last[1]
            if (dx * dx + dy * dy) ** 0.5 < _MIN_PATH_STEP:
                return
        if len(state.path) >= _PATH_CAP:
            state.path = state.path[::2]
        state.path.append([round(center[0], 6), round(center[1], 6)])
        state.last_path_point = center

    def _record_segment(self, track: Track, ts: float) -> None:
        behaviour = track.behaviour
        if not behaviour or behaviour == "unknown":
            return
        current = self._open_segments.get(track.track_id)
        if current is None:
            self._open_segments[track.track_id] = (behaviour, ts, track.label)
            return
        if current[0] == behaviour:
            return
        self._segments.append(
            BehaviourSegment(
                track_id=track.track_id,
                label=current[2],
                behaviour=current[0],
                start_ts=current[1],
                end_ts=ts,
            )
        )
        self._open_segments[track.track_id] = (behaviour, ts, track.label)

    def observe(
        self,
        tracks: list[Track],
        ts: float,
        frame_shape: tuple[int, ...] | None = None,
    ) -> None:
        """Record the tracks seen in one frame."""
        if self._started_ts is None:
            self._started_ts = ts
        self._last_ts = ts if self._last_ts is None else max(self._last_ts, ts)
        self._frames += 1
        for track in tracks:
            state = self._objects.get(track.track_id)
            if state is None:
                state = _ObjectState(
                    track_id=track.track_id,
                    label=track.label,
                    first_ts=ts,
                    last_ts=ts,
                )
                self._objects[track.track_id] = state
            state.label = track.label
            state.last_ts = max(state.last_ts, ts)
            state.frames += 1
            if track.zone and track.zone not in state.zones:
                state.zones.append(track.zone)
            if track.behaviour and track.behaviour != "unknown":
                state.behaviour = track.behaviour
            if track.speed > state.max_speed:
                state.max_speed = track.speed
            self._sample_path(state, normalized_center(track.box, frame_shape))
            self._record_segment(track, ts)

    def add_events(self, events: list[Event]) -> None:
        """Append events, ignoring duplicates by id."""
        seen = {event.id for event in self._events}
        for event in events:
            if event.id in seen:
                continue
            self._events.append(event)
            seen.add(event.id)

    def add_zones(self, zones: dict[str, Any]) -> None:
        """Merge zone summaries from ZoneSummary, dict, or label list values."""
        for name, value in zones.items():
            if isinstance(value, ZoneSummary):
                self._zones[name] = value
            elif isinstance(value, dict):
                self._zones[name] = ZoneSummary.model_validate(value)
            elif isinstance(value, (list, tuple)):
                labels = [str(item) for item in value]
                self._zones[name] = ZoneSummary(count=len(labels), labels=labels)
            else:
                self._zones[name] = ZoneSummary(count=int(value))

    def set_summary(self, text: str) -> None:
        """Set the human readable report summary."""
        self._summary = text

    def build(
        self,
        metadata: dict[str, Any] | None = None,
        duration_s: float | None = None,
        fps: float | None = None,
    ) -> SceneReport:
        """Build a SceneReport from the accumulated observations."""
        segments = list(self._segments)
        for track_id, (behaviour, start_ts, label) in sorted(self._open_segments.items()):
            state = self._objects.get(track_id)
            end_ts = state.last_ts if state is not None else (self._last_ts or start_ts)
            segments.append(
                BehaviourSegment(
                    track_id=track_id,
                    label=label,
                    behaviour=behaviour,
                    start_ts=start_ts,
                    end_ts=end_ts,
                )
            )
        objects = [
            TrackSummary(
                track_id=state.track_id,
                label=state.label,
                first_ts=state.first_ts,
                last_ts=state.last_ts,
                frames=state.frames,
                zones=list(state.zones),
                behaviour=state.behaviour,
                max_speed=round(state.max_speed, 6),
                path=[list(point) for point in state.path],
            )
            for state in sorted(self._objects.values(), key=lambda item: item.track_id)
        ]
        started_ts = self._started_ts or 0.0
        finished_ts = self._last_ts
        if duration_s is None and finished_ts is not None:
            duration_s = max(0.0, finished_ts - started_ts)
        if fps is None and duration_s and duration_s > 0:
            fps = self._frames / duration_s
        return SceneReport(
            id=self.report_id,
            kind=self.kind,
            media_path=self.media_path,
            started_ts=started_ts,
            finished_ts=finished_ts,
            duration_s=duration_s,
            frames=self._frames,
            fps=fps,
            objects=objects,
            segments=segments,
            events=list(self._events),
            zones=dict(self._zones),
            summary=self._summary,
            metadata=dict(metadata or {}),
        )
