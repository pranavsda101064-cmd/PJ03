"""Vision question answering over a Jetson snapshot with a short cache."""

from __future__ import annotations

import base64
import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any

import cv2
import httpx
import numpy as np

from brain.llm import ModelManager, load_system_prompt
from common.config import BrainConfig, NetworkConfig
from common.schemas import FrameSample, LLMReply

LOGGER = logging.getLogger(__name__)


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

    MAX_FRAMES = 8

    GROUNDING_PROMPT = (
        "You are describing a short sequence of camera frames. "
        "Ground every claim in the detector context and what is clearly visible. "
        "Never invent objects that are not listed in the context or plainly shown. "
        "Explain what people and animals are doing, including motion, posture, and interactions over time. "
        "Be concise, speak in plain spoken sentences, and admit when you are unsure."
    )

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
        self._cache: dict[tuple[str, str, str], tuple[float, VisionAnswer]] = {}

    def fetch_snapshot(self) -> bytes:
        """Download the latest JPEG snapshot from the perception node."""
        headers = {"Authorization": f"Bearer {self.network.auth_token}"}
        url = self.network.jetson_url.rstrip("/") + "/snapshot"
        response = self.client.get(url, headers=headers)
        response.raise_for_status()
        return response.content

    def _decode(self, frame_bytes: bytes) -> np.ndarray:
        """Decode JPEG bytes into a BGR image."""
        array = np.frombuffer(frame_bytes, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("invalid snapshot image")
        return image

    def _prepare(self, frame_bytes: bytes) -> tuple[str, str]:
        image = self._decode(frame_bytes)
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

    @staticmethod
    def _frame_bytes(frame: bytes | FrameSample) -> bytes:
        """Return raw JPEG bytes from bytes or a frame sample."""
        if isinstance(frame, FrameSample):
            return base64.b64decode(frame.image_base64)
        return frame

    def _prepare_frames(
        self,
        frames: list[bytes] | list[FrameSample],
        max_frames: int | None = None,
    ) -> tuple[list[str], list[str]]:
        """Downscale and encode up to max_frames images, returning encodings and hashes."""
        limit = max_frames if max_frames is not None else self.MAX_FRAMES
        limit = max(1, min(limit, self.MAX_FRAMES))
        encoded: list[str] = []
        digests: list[str] = []
        for frame in frames[:limit]:
            item, digest = self._prepare(self._frame_bytes(frame))
            encoded.append(item)
            digests.append(digest)
        if not encoded:
            raise ValueError("no frames provided")
        return encoded, digests

    def _collage(self, frames: list[bytes] | list[FrameSample]) -> str:
        """Tile frames into one chronological contact sheet and encode it."""
        side = max(128, int(self.brain.vision.temporal_panel_side))
        count = len(frames)
        columns = 2 if count <= 4 else 3
        rows = max(1, (count + columns - 1) // columns)
        canvas = np.full((rows * side, columns * side, 3), 245, dtype=np.uint8)
        for index, frame in enumerate(frames):
            image = self._decode(self._frame_bytes(frame))
            height, width = image.shape[:2]
            scale = min(side / max(1, width), side / max(1, height))
            resized = cv2.resize(
                image,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
            row, column = divmod(index, columns)
            top = row * side + (side - resized.shape[0]) // 2
            left = column * side + (side - resized.shape[1]) // 2
            canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
            cv2.putText(
                canvas,
                str(index + 1),
                (column * side + 8, row * side + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2,
            )
        quality = [int(cv2.IMWRITE_JPEG_QUALITY), self.brain.vision.jpeg_quality]
        ok, buffer = cv2.imencode(".jpg", canvas, quality)
        if not ok:
            raise ValueError("failed to encode contact sheet")
        return base64.b64encode(buffer.tobytes()).decode("ascii")

    @staticmethod
    def _context_hash(context: str | None) -> str:
        """Return a short stable hash for optional grounding context."""
        return hashlib.sha1((context or "").strip().encode("utf-8")).hexdigest()

    @staticmethod
    def _combined_sha(digests: list[str]) -> str:
        """Merge several frame hashes into one cache key value."""
        return hashlib.sha1("|".join(digests).encode("utf-8")).hexdigest()

    DESCRIPTION_PROMPT = "Describe the image in detail, including the main objects and what is happening."

    @staticmethod
    def _shape_question(question: str) -> str:
        """Rewrite question forms into imperative prompts the vision model answers."""
        cleaned = question.strip().rstrip("?.!")
        lowered = cleaned.lower()
        if "what color" in lowered:
            subject = lowered.split("what color", 1)[1].strip()
            for prefix in ("is the", "are the", "is", "are"):
                if subject.startswith(prefix):
                    subject = subject[len(prefix) :].strip()
                    break
            if subject:
                return f"Describe the color of the {subject}."
        if lowered.startswith("how many"):
            subject = lowered.split("how many", 1)[1].strip()
            for stop in ("are there", "are in", "in the", "in this", "do you see", "can you see"):
                if stop in subject:
                    subject = subject.split(stop, 1)[0].strip()
                    break
            if subject:
                return f"Count the {subject} in the image."
        if "what is in the image" in lowered or "what is in this image" in lowered:
            return "Describe the image in detail."
        if lowered.startswith("describe"):
            return cleaned + "."
        if "person holding" in lowered:
            return "Describe what the person is holding."
        if lowered.startswith(("is there", "are there", "what is", "what are", "who is", "who are")):
            return "Describe the image in detail."
        return cleaned + "."

    def _call(self, messages: list[dict[str, Any]], kind: str = "vision") -> LLMReply:
        try:
            return self.manager.chat(kind, messages)  # type: ignore[arg-type]
        except Exception:
            try:
                self.manager.unload_all()
            except Exception:
                pass
            time.sleep(1.0)
            return self.manager.chat(kind, messages)  # type: ignore[arg-type]

    def ask(
        self,
        question: str,
        frame_bytes: bytes | None = None,
        kind: str = "vision",
    ) -> VisionAnswer:
        """Ask a question about a snapshot, reusing a recent identical answer."""
        started = time.perf_counter()
        raw = frame_bytes if frame_bytes is not None else self.fetch_snapshot()
        encoded, digest = self._prepare(raw)
        key = (kind, question.strip().lower(), digest)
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
        base: list[dict[str, Any]] = []
        if system:
            base.append({"role": "system", "content": system})
        shaped = self._shape_question(question)
        reply = self._call(
            base + [{"role": "user", "content": shaped, "images": [encoded]}],
            kind=kind,
        )
        text = reply.text.strip()
        fallback_used = False
        if not text:
            fallback_used = True
            reply = self._call(
                base + [{"role": "user", "content": self.DESCRIPTION_PROMPT, "images": [encoded]}],
                kind=kind,
            )
            text = reply.text.strip()
        if not text:
            reply = self._call(
                [{"role": "user", "content": self.DESCRIPTION_PROMPT, "images": [encoded]}],
                kind=kind,
            )
            text = reply.text.strip()
        if fallback_used and text and "color" in question.lower():
            text = "I could not read the exact color, but here is what I see: " + text
        answer = VisionAnswer(
            text=text,
            model=reply.model or self.manager.model_for(kind),  # type: ignore[arg-type]
            cached=False,
            elapsed_s=time.perf_counter() - started,
            image_sha=digest,
        )
        self._cache[key] = (time.time(), answer)
        return answer

    def ask_frames(
        self,
        question: str,
        frames: list[bytes] | list[FrameSample],
        context: str | None = None,
    ) -> VisionAnswer:
        """Ask about a short frame sequence with detector context and a hash cache."""
        started = time.perf_counter()
        limit = max(1, min(int(self.brain.vision.temporal_max_frames), self.MAX_FRAMES))
        selected = frames[:limit]
        _, digests = self._prepare_frames(selected)
        digest = self._combined_sha(digests)
        if len(selected) == 1:
            encoded = [self._prepare(self._frame_bytes(selected[0]))[0]]
            sheet_note = "The image is one camera frame."
        else:
            encoded = [self._collage(selected)]
            sheet_note = (
                f"The image is a contact sheet with {len(selected)} panels in chronological order, "
                "left to right and top to bottom. Panel 1 is oldest and the last panel is newest. "
                "Use the panel order to describe motion and interaction."
            )
        key = (question.strip().lower(), digest, self._context_hash(context))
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
        base: list[dict[str, Any]] = []
        if system:
            base.append({"role": "system", "content": system})
        prompt = self.GROUNDING_PROMPT + "\n" + sheet_note
        if context:
            prompt += f"\nDetector context: {context.strip()}"
        prompt += f"\nQuestion: {question.strip()}"
        text = ""
        model = self.manager.model_for("vision")
        try:
            reply = self._call(base + [{"role": "user", "content": prompt, "images": encoded}])
            text = reply.text.strip()
            model = reply.model or model
        except Exception:
            LOGGER.warning("contact sheet vision call failed", exc_info=True)
        if not text:
            single = self._prepare(self._frame_bytes(selected[-1]))[0]
            fallback = self.GROUNDING_PROMPT
            if context:
                fallback += f"\nDetector context: {context.strip()}"
            fallback += f"\nQuestion: {question.strip()}\nDescribe what is visible and what is happening."
            reply = self._call(base + [{"role": "user", "content": fallback, "images": [single]}])
            text = reply.text.strip()
            model = reply.model or model
        answer = VisionAnswer(
            text=text,
            model=model,
            cached=False,
            elapsed_s=time.perf_counter() - started,
            image_sha=digest,
        )
        self._cache[key] = (time.time(), answer)
        return answer

    def explain_scene(
        self,
        context: str | None,
        frames: list[bytes] | list[FrameSample],
    ) -> VisionAnswer:
        """Explain the scene and current activity from a frame sequence."""
        return self.ask_frames(
            "Explain the scene, what is present, and what is happening, with confidence.",
            frames,
            context=context,
        )

    def explain_behaviour(
        self,
        context: str | None,
        frames: list[bytes] | list[FrameSample],
    ) -> VisionAnswer:
        """Explain the motion, posture, and interactions of people and animals."""
        return self.ask_frames(
            "Explain what the people and animals are doing, including motion, posture, and interactions.",
            frames,
            context=context,
        )

    def ask_deep(
        self,
        question: str,
        frame_bytes: bytes | None = None,
    ) -> VisionAnswer:
        """Ask the 8B deep-vision model about a snapshot."""
        return self.ask(question, frame_bytes=frame_bytes, kind="deep")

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
