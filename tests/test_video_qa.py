"""Tests for temporal vision over a frame sequence."""

from __future__ import annotations

import base64

import cv2
import httpx
import numpy as np

from brain.video_qa import TemporalVisionQA
from common.config import load_brain, load_network
from common.schemas import LLMReply


class FakeManager:
    def __init__(self, text: str = "A person walks with a dog.") -> None:
        self.text = text
        self.calls = []

    def chat(self, kind, messages, tools=None, options=None):
        self.calls.append((kind, messages))
        return LLMReply(text=self.text, model="qwen3-vl:8b-instruct")

    def model_for(self, kind):
        return "qwen3-vl:8b-instruct"

    def unload_all(self):
        return None


def jpeg(width: int = 120, height: int = 90, shade: int = 40) -> bytes:
    image = np.full((height, width, 3), shade, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return buffer.tobytes()


def frame_payload(count: int = 3) -> list[dict]:
    return [
        {
            "ts": float(index),
            "image_base64": base64.b64encode(jpeg(shade=20 + index * 10)).decode("ascii"),
            "width": 120,
            "height": 90,
        }
        for index in range(count)
    ]


def build(manager, frames_status=200, snapshot_status=200, frames_count=3):
    brain = load_brain()
    network = load_network()
    brain.vision.max_side = 320
    brain.vision.cache_s = 5.0
    seen: dict[str, int] = {"frames": 0, "snapshot": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/frames":
            seen["frames"] += 1
            if frames_status != 200:
                return httpx.Response(frames_status, json={"detail": "no frames"})
            return httpx.Response(200, json={"frames": frame_payload(frames_count)})
        if request.url.path == "/snapshot":
            seen["snapshot"] += 1
            if snapshot_status != 200:
                return httpx.Response(snapshot_status, content=b"")
            return httpx.Response(200, content=jpeg(shade=99), headers={"content-type": "image/jpeg"})
        return httpx.Response(404, json={"detail": "not found"})

    client = httpx.Client(transport=httpx.MockTransport(handler), timeout=5.0)
    qa = TemporalVisionQA(brain, network, manager=manager, client=client)
    return qa, seen


def test_ask_temporal_uses_contact_sheet():
    manager = FakeManager()
    qa, seen = build(manager, frames_count=3)
    answer = qa.ask_temporal("What is happening?", count=3, span_s=3.0, context="person, dog")
    call = manager.calls[0][1][-1]
    assert len(call["images"]) == 1
    assert "contact sheet with 2 panels" in call["content"]
    assert answer.cached is False
    assert seen["frames"] == 1
    assert seen["snapshot"] == 0
    assert "Detector context: person, dog" in call["content"]


def test_ask_temporal_falls_back_to_snapshot():
    manager = FakeManager()
    qa, seen = build(manager, frames_status=500, frames_count=0)
    answer = qa.ask_temporal("What is happening?", count=3)
    images = manager.calls[0][1][-1]["images"]
    assert len(images) == 1
    assert seen["frames"] == 1
    assert seen["snapshot"] == 1
    assert answer.cached is False


def test_ask_temporal_empty_frames_falls_back_to_snapshot():
    manager = FakeManager()
    qa, seen = build(manager, frames_count=0)
    qa.ask_temporal("What is happening?", count=3)
    assert len(manager.calls[0][1][-1]["images"]) == 1
    assert seen["snapshot"] == 1


def test_ask_temporal_cache_reuses_same_frames():
    manager = FakeManager()
    qa, _ = build(manager, frames_count=2)
    first = qa.ask_temporal("What is happening?", count=2)
    second = qa.ask_temporal("What is happening?", count=2)
    assert first.cached is False
    assert second.cached is True
    assert len(manager.calls) == 1


def test_explain_uses_temporal_prompt_and_context():
    manager = FakeManager()
    qa, _ = build(manager, frames_count=2)
    answer = qa.explain("dog running in the yard", count=2)
    content = manager.calls[0][1][-1]["content"]
    assert "dog running in the yard" in content
    assert "what the people and animals are doing" in content.lower()
    assert answer.text
