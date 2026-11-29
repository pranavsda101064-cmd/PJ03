"""Tests for vision question answering."""

from __future__ import annotations

import base64
import time
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from brain.llm import ModelManager, build_messages, load_system_prompt
from brain.vision_qa import VisionQA
from common.config import load_brain, load_network
from common.schemas import FrameSample, LLMReply

ROOT = Path(__file__).resolve().parent.parent


class FakeManager:
    def __init__(self, text="A cup is on the table."):
        self.text = text
        self.calls = []

    def chat(self, kind, messages, tools=None):
        self.calls.append((kind, messages))
        return LLMReply(text=self.text, model="moondream")

    def model_for(self, kind):
        return "moondream"


def jpeg(width: int, height: int) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (20, 120, 200)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return buffer.tobytes()


def snapshot_client(content: bytes, status: int = 200):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(status, content=content, headers={"content-type": "image/jpeg"})

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def build(manager, content, max_side=640, cache_s=5.0, status=200):
    brain = load_brain()
    network = load_network()
    brain.vision.max_side = max_side
    brain.vision.cache_s = cache_s
    client, seen = snapshot_client(content, status=status)
    return VisionQA(brain, network, manager=manager, client=client), seen, brain


def test_ask_fetches_authenticated_snapshot():
    manager = FakeManager()
    qa, seen, _ = build(manager, jpeg(200, 200))
    answer = qa.ask("What is on the table?")
    assert answer.text == "A cup is on the table."
    assert answer.cached is False
    assert seen["path"] == "/snapshot"
    assert seen["auth"] == "Bearer change-me"
    assert manager.calls[0][0] == "vision"


def test_downscales_and_attaches_image():
    manager = FakeManager()
    qa, _, brain = build(manager, jpeg(1000, 500), max_side=640)
    qa.ask("Describe the view.")
    message = manager.calls[0][1][-1]
    encoded = message["images"][0]
    image = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert max(image.shape[:2]) == brain.vision.max_side


def test_cache_reuses_same_question_and_scene():
    manager = FakeManager()
    qa, _, _ = build(manager, jpeg(200, 200))
    first = qa.ask("What is on the table?")
    second = qa.ask("What is on the table?")
    assert first.cached is False
    assert second.cached is True
    assert len(manager.calls) == 1
    third = qa.ask("Who is there?")
    assert third.cached is False
    assert len(manager.calls) == 2


def test_cache_expires():
    manager = FakeManager()
    qa, _, _ = build(manager, jpeg(200, 200), cache_s=0.0)
    qa.ask("What is on the table?")
    time.sleep(0.02)
    second = qa.ask("What is on the table?")
    assert second.cached is False
    assert len(manager.calls) == 2


def test_frame_bytes_skip_fetch():
    manager = FakeManager()
    qa, seen, _ = build(manager, jpeg(200, 200))
    qa.ask("What is this?", frame_bytes=jpeg(120, 120))
    assert "path" not in seen
    assert manager.calls


def test_http_error_raises():
    manager = FakeManager()
    qa, _, _ = build(manager, b"", status=500)
    with pytest.raises(httpx.HTTPStatusError):
        qa.ask("What is on the table?")


def test_invalid_image_raises():
    manager = FakeManager()
    qa, _, _ = build(manager, b"not an image")
    with pytest.raises(ValueError):
        qa.ask("What is on the table?")


def test_ask_frames_builds_one_contact_sheet_and_caps_frames():
    manager = FakeManager("A person walks with a dog.")
    qa, _, brain = build(manager, jpeg(200, 200))
    frames = [jpeg(100, 100) for _ in range(12)]
    answer = qa.ask_frames("What is happening?", frames, context="person, dog")
    call = manager.calls[0][1][-1]
    images = call["images"]
    assert len(images) == 1
    assert "contact sheet with 2 panels" in call["content"]
    assert answer.cached is False
    assert answer.image_sha
    image = cv2.imdecode(np.frombuffer(base64.b64decode(images[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
    side = brain.vision.temporal_panel_side
    assert image.shape[:2] == (side, side * 2)


def test_ask_frames_accepts_frame_samples():
    manager = FakeManager()
    qa, _, _ = build(manager, jpeg(200, 200))
    encoded = base64.b64encode(jpeg(120, 80)).decode("ascii")
    samples = [FrameSample(ts=1.0, image_base64=encoded, width=120, height=80)]
    qa.ask_frames("What is here?", samples)
    assert len(manager.calls[0][1][-1]["images"]) == 1


def test_ask_frames_cache_uses_question_images_and_context():
    manager = FakeManager()
    qa, _, _ = build(manager, jpeg(200, 200))
    frames = [jpeg(100, 100), jpeg(120, 120)]
    first = qa.ask_frames("What is happening?", frames, context="person")
    second = qa.ask_frames("What is happening?", frames, context="person")
    assert first.cached is False
    assert second.cached is True
    assert len(manager.calls) == 1
    third = qa.ask_frames("What is happening?", frames, context="dog")
    assert third.cached is False
    assert len(manager.calls) == 2
    fourth = qa.ask_frames("What is happening?", [frames[0]], context="person")
    assert fourth.cached is False
    assert len(manager.calls) == 3


def test_ask_frames_grounding_prompt_includes_context():
    manager = FakeManager()
    qa, _, _ = build(manager, jpeg(200, 200))
    qa.ask_frames("What is happening?", [jpeg(100, 100)], context="track 1 person standing")
    content = manager.calls[0][1][-1]["content"]
    assert "Detector context: track 1 person standing" in content
    assert "never invent" in content.lower() or "Never invent" in content


def test_ask_frames_empty_raises():
    manager = FakeManager()
    qa, _, _ = build(manager, jpeg(200, 200))
    with pytest.raises(ValueError):
        qa.ask_frames("What is happening?", [])


def test_explain_helpers_use_grounding():
    manager = FakeManager()
    qa, _, _ = build(manager, jpeg(200, 200))
    scene = qa.explain_scene("person at door", [jpeg(100, 100)])
    behaviour = qa.explain_behaviour("dog running", [jpeg(100, 100)])
    assert scene.text == behaviour.text
    assert len(manager.calls) == 2


def _ollama_available() -> bool:
    cfg = load_brain().llm
    try:
        return httpx.get(cfg.host + "/api/tags", timeout=2).status_code == 200
    except Exception:
        return False


def test_shape_question():
    assert VisionQA._shape_question("What color is the elephant?") == "Describe the color of the elephant."
    assert VisionQA._shape_question("How many elephants are there?") == "Count the elephants in the image."
    assert VisionQA._shape_question("What is in the image?") == "Describe the image in detail."
    assert (
        VisionQA._shape_question("Describe this image in one short sentence.")
        == "Describe this image in one short sentence."
    )


def test_empty_answer_falls_back_to_description():
    class SequenceManager:
        def __init__(self):
            self.calls = []
            self.replies = [LLMReply(text=""), LLMReply(text="A cup on a desk.", model="moondream")]

        def chat(self, kind, messages, tools=None):
            self.calls.append(messages)
            return self.replies.pop(0)

        def model_for(self, kind):
            return "moondream"

    manager = SequenceManager()
    qa, _, _ = build(manager, jpeg(200, 200))
    answer = qa.ask("What color is the cup?")
    assert "could not read the exact color" in answer.text
    assert "cup on a desk" in answer.text
    assert len(manager.calls) == 2


@pytest.mark.timeout(600)
@pytest.mark.skipif(not _ollama_available(), reason="ollama server not reachable")
def test_real_vision_then_text():
    brain = load_brain()
    network = load_network()
    brain.llm.keep_alive = 60
    brain.llm.max_tokens = 64
    brain.vision.max_side = 320
    manager = ModelManager(brain.llm)
    client, _ = snapshot_client((ROOT / "tests" / "data" / "lena.jpg").read_bytes())
    qa = VisionQA(brain, network, manager=manager, client=client)
    try:
        answer = qa.ask("Describe this image in one short sentence.")
        assert answer.text.strip()
        system = load_system_prompt(brain.llm.system_prompt)
        reply = manager.chat("text", build_messages(system, [], "Say ok in one word."))
        assert reply.text.strip()
        print("vision_s", round(answer.elapsed_s, 2), "model", answer.model, "text_reply", repr(reply.text[:40]))
    finally:
        manager.unload_all()
        manager.close()
