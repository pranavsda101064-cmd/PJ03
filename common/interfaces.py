"""Abstract interfaces implemented by device specific components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from common.schemas import (
    Detection,
    FaceResult,
    LLMReply,
    MemoryHit,
    PoseResult,
    Track,
    Transcript,
)

if TYPE_CHECKING:
    import numpy as np

    Frame = np.ndarray
else:
    Frame = Any


class CameraSource(ABC):
    """A frame source: RTSP, MJPEG, video file, or webcam."""

    @abstractmethod
    def read(self) -> tuple[bool, Frame, float]:
        """Return ok, the latest BGR frame, and its capture timestamp."""

    @abstractmethod
    def close(self) -> None:
        """Release the underlying capture resources."""


class Detector(ABC):
    """Object detector that returns raw detections for a frame."""

    @abstractmethod
    def detect(self, frame: Frame) -> list[Detection]:
        """Detect objects in one BGR frame."""


class Tracker(ABC):
    """Assigns stable track ids to detections across frames."""

    @abstractmethod
    def update(self, detections: list[Detection], frame: Frame) -> list[Track]:
        """Update tracker state and return active tracks."""


class FaceMatcher(ABC):
    """Decides whether tracked people are the enrolled admin."""

    @abstractmethod
    def identify(self, frame: Frame, person_boxes: list[tuple[int, list[float]]]) -> list[FaceResult]:
        """Return one face match result per (track_id, box)."""


class PoseEstimator(ABC):
    """Estimates posture and gestures for tracked people."""

    @abstractmethod
    def estimate(self, frame: Frame, person_boxes: list[tuple[int, list[float]]]) -> list[PoseResult]:
        """Return one pose result per (track_id, box)."""


class STT(ABC):
    """Speech to text."""

    @abstractmethod
    def transcribe(self, audio_chunk: Frame) -> Transcript:
        """Transcribe one audio chunk to text."""


class TTS(ABC):
    """Text to speech."""

    @abstractmethod
    def speak(self, text: str) -> None:
        """Speak text, blocking until playback completes or is interrupted."""


class LLMBackend(ABC):
    """A language model backend such as Ollama or llama.cpp."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
    ) -> LLMReply:
        """Run one chat completion, optionally with tools."""

    @abstractmethod
    def unload(self, model: str) -> None:
        """Unload a model from memory."""


class MemoryStore(ABC):
    """Semantic memory with metadata."""

    @abstractmethod
    def add(self, text: str, meta: dict[str, Any]) -> str:
        """Store one memory and return its id."""

    @abstractmethod
    def search(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[MemoryHit]:
        """Return the k most relevant memories for a query."""
