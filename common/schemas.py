"""Pydantic schemas shared by the perception and brain nodes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Posture = Literal["standing", "sitting", "lying", "walking", "unknown"]


class Detection(BaseModel):
    """A single object detection in absolute pixel coordinates."""

    label: str
    conf: float
    box: list[float] = Field(min_length=4, max_length=4)


class Track(BaseModel):
    """A detection with a stable track id across frames."""

    track_id: int
    label: str
    conf: float
    box: list[float] = Field(min_length=4, max_length=4)
    zone: str | None = None
    age_frames: int = 0
    behaviour: str | None = None
    speed: float = 0.0
    direction: str | None = None
    group_id: int | None = None
    species: str | None = None
    species_conf: float | None = None
    elephant_id: str | None = None
    depth_rel: float | None = None
    approach_rate: float | None = None
    risk: str | None = None


class FaceResult(BaseModel):
    """Admin match decision for one tracked person."""

    track_id: int
    is_admin: bool
    score: float


class PoseResult(BaseModel):
    """Posture and optional gesture for one tracked person."""

    track_id: int
    posture: Posture = "unknown"
    gesture: str | None = None


class Event(BaseModel):
    """A discrete thing that happened, with optional evidence."""

    id: str
    ts: float
    type: str
    track_id: int | None = None
    label: str | None = None
    zone: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    evidence_path: str | None = None


class ZoneSummary(BaseModel):
    """Aggregate counts for a named zone."""

    count: int = 0
    labels: list[str] = Field(default_factory=list)


class State(BaseModel):
    """Full perception snapshot served to the brain node."""

    ts: float
    fps: float
    latency_ms: float
    tracks: list[Track] = Field(default_factory=list)
    admin_present: bool = False
    zones: dict[str, ZoneSummary] = Field(default_factory=dict)
    last_events: list[Event] = Field(default_factory=list)
    risk_level: str = "none"
    risk_detail: dict[str, Any] = Field(default_factory=dict)
    train_state: str = "unknown"


class TrackSummary(BaseModel):
    """Aggregate facts about one tracked object over a media item."""

    track_id: int
    label: str
    first_ts: float
    last_ts: float
    frames: int = 0
    zones: list[str] = Field(default_factory=list)
    behaviour: str = "unknown"
    max_speed: float = 0.0
    path: list[list[float]] = Field(default_factory=list)


class BehaviourSegment(BaseModel):
    """One continuous behaviour label for a track."""

    track_id: int
    label: str
    behaviour: str
    start_ts: float
    end_ts: float


class SceneReport(BaseModel):
    """Full structured description of an image, video, or live segment."""

    id: str
    kind: Literal["image", "video", "live"] = "video"
    media_path: str | None = None
    started_ts: float = 0.0
    finished_ts: float | None = None
    duration_s: float | None = None
    frames: int = 0
    fps: float | None = None
    objects: list[TrackSummary] = Field(default_factory=list)
    segments: list[BehaviourSegment] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    zones: dict[str, ZoneSummary] = Field(default_factory=dict)
    summary: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class JobStatus(BaseModel):
    """State of one offline media analysis job."""

    id: str
    kind: Literal["image", "video"] = "video"
    path: str
    status: Literal["queued", "running", "done", "failed", "cancelled"] = "queued"
    progress: float = 0.0
    message: str = ""
    created_ts: float = 0.0
    finished_ts: float | None = None
    report: SceneReport | None = None
    annotated_path: str | None = None
    thumbnail_path: str | None = None
    error: str | None = None


class FrameSample(BaseModel):
    """One JPEG frame returned for temporal vision."""

    ts: float
    image_base64: str
    width: int = 0
    height: int = 0


class UiAction(BaseModel):
    """One dashboard action requested by the agent."""

    type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_ts: float = 0.0


class Transcript(BaseModel):
    """Speech to text result for one utterance."""

    text: str
    start: float = 0.0
    end: float = 0.0
    language: str | None = None
    confidence: float | None = None


class ToolCall(BaseModel):
    """A tool invocation requested by the language model."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMReply(BaseModel):
    """A language model reply, optionally containing tool calls."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    model: str | None = None


class MemoryHit(BaseModel):
    """One ranked result from a memory search."""

    id: str
    text: str
    score: float
    meta: dict[str, Any] = Field(default_factory=dict)
