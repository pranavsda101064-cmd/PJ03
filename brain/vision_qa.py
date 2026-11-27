"""Vision question answering over a Jetson snapshot with a short cache."""

from __future__ import annotations

import base64
import hashlib
import time
from dataclasses import dataclass

import cv2
import httpx
import numpy as np

from brain.llm import ModelManager, load_system_prompt
from common.config import BrainConfig, NetworkConfig


@dataclass
class VisionAnswer:
    """One vision answer with timing and cache state."""

    text: str
    model: str
    cached: bool
    elapsed_s: float
    image_sha: str


class VisionQA:
    """Fetch a snapshot, downscale it, and ask the vision model."""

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
        self._cache: dict[tuple[str, str], tuple[float, VisionAnswer]] = {}

    def fetch_snapshot(self) -> bytes:
        """Download the latest JPEG snapshot from the perception node."""
        headers = {"Authorization": f"Bearer {self.network.auth_token}"}
        url = self.network.jetson_url.rstrip("/") + "/snapshot"
        response = self.client.get(url, headers=headers)
        response.raise_for_status()
        return response.content

    def _prepare(self, frame_bytes: bytes) -> tuple[str, str]:
        array = np.frombuffer(frame_bytes, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("invalid snapshot image")
        height, width = image.shape[:2]
        longest = max(height, width)
        if longest > self.brain.vision.max_side:
            scale = self.brain.vision.max_side / longest
            image = cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))))
        quality = [int(cv2.IMWRITE_JPEG_QUALITY), self.brain.vision.jpeg_quality]
        ok, buffer = cv2.imencode(".jpg", image, quality)
        if not ok:
            raise ValueError("failed to encode snapshot")
        data = buffer.tobytes()
        digest = hashlib.sha1(data).hexdigest()
        return base64.b64encode(data).decode("ascii"), digest

    def ask(self, question: str, frame_bytes: bytes | None = None) -> VisionAnswer:
        """Ask a question about a snapshot, reusing a recent identical answer."""
        started = time.perf_counter()
        raw = frame_bytes if frame_bytes is not None else self.fetch_snapshot()
        encoded, digest = self._prepare(raw)
        key = (question.strip().lower(), digest)
        now = time.time()
        cached = self._cache.get(key)
        if cached is not None and now - cached[0] <= self.brain.vision.cache_s:
            hit = cached[1]
            return VisionAnswer(
                text=hit.text,
                model=hit.model,
                cached=True,
                elapsed_s=time.perf_counter() - started,
                image_sha=digest,
            )
        system = load_system_prompt(self.brain.llm.system_prompt)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": question, "images": [encoded]})
        reply = self.manager.chat("vision", messages)
        answer = VisionAnswer(
            text=reply.text.strip(),
            model=reply.model or self.manager.model_for("vision"),
            cached=False,
            elapsed_s=time.perf_counter() - started,
            image_sha=digest,
        )
        self._cache[key] = (now, answer)
        return answer

    def clear_cache(self) -> None:
        """Drop all cached answers."""
        self._cache.clear()


def create_vision_qa(
    brain: BrainConfig,
    network: NetworkConfig,
    manager: ModelManager | None = None,
    client: httpx.Client | None = None,
) -> VisionQA:
    """Build a VisionQA from config."""
    return VisionQA(brain, network, manager=manager, client=client)
