"""Temporal vision question answering over a short sequence of live frames."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from brain.llm import ModelManager
from brain.vision_qa import VisionAnswer, VisionQA
from common.config import BrainConfig, NetworkConfig
from common.schemas import FrameSample

LOGGER = logging.getLogger(__name__)

TEMPORAL_PROMPT = (
    "Explain what the people and animals are doing across these frames. "
    "Cover movement, posture, and interactions over time. "
    "Never invent objects that are not listed in the detector context or clearly visible."
)


class TemporalVisionQA:
    """Fetch a burst of frames from perception and ask the vision model."""

    def __init__(
        self,
        brain: BrainConfig,
        network: NetworkConfig,
        manager: ModelManager | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.brain = brain
        self.network = network
        self.manager = manager if manager is not None else ModelManager(brain.llm)
        self.client = client if client is not None else httpx.Client(timeout=brain.llm.timeout_s)
        self.vision = VisionQA(brain, network, manager=self.manager, client=self.client)

    def fetch_frames(self, count: int = 6, span_s: float = 6.0) -> list[FrameSample]:
        """Return recent frames from the perception /frames endpoint, or an empty list."""
        headers = {"Authorization": f"Bearer {self.network.auth_token}"}
        url = self.network.jetson_url.rstrip("/") + "/frames"
        try:
            response = self.client.get(url, params={"count": count, "span_s": span_s}, headers=headers)
            response.raise_for_status()
            data: Any = response.json()
        except Exception:
            LOGGER.warning("failed to fetch temporal frames", exc_info=True)
            return []
        items = data.get("frames") if isinstance(data, dict) else data
        frames: list[FrameSample] = []
        for item in items or []:
            if isinstance(item, FrameSample):
                frames.append(item)
                continue
            if isinstance(item, dict):
                try:
                    frames.append(FrameSample.model_validate(item))
                except Exception:
                    LOGGER.debug("skipping invalid frame sample")
        return frames[: max(0, count)]

    def ask_temporal(
        self,
        question: str,
        count: int = 6,
        span_s: float = 6.0,
        context: str | None = None,
    ) -> VisionAnswer:
        """Ask about recent frames, falling back to one snapshot when frames fail."""
        frames = self.fetch_frames(count=count, span_s=span_s)
        if frames:
            return self.vision.ask_frames(question, frames, context=context)
        snapshot = self.vision.fetch_snapshot()
        return self.vision.ask_frames(question, [snapshot], context=context)

    def explain(self, context: str | None, count: int = 6, span_s: float = 6.0) -> VisionAnswer:
        """Explain ongoing behaviour across recent frames."""
        return self.ask_temporal(TEMPORAL_PROMPT, count=count, span_s=span_s, context=context)


def create_temporal_vision(
    brain: BrainConfig,
    network: NetworkConfig,
    manager: ModelManager | None = None,
    client: httpx.Client | None = None,
) -> TemporalVisionQA:
    """Build a TemporalVisionQA from config."""
    return TemporalVisionQA(brain, network, manager=manager, client=client)
