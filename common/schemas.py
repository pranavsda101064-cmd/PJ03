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
