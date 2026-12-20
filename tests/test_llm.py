"""Tests for the Ollama backend and the single GPU ModelManager."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import httpx
import pytest

from brain.llm import (
    LlamaCppBackend,
    ModelManager,
    OllamaBackend,
    build_backend,
    build_messages,
    create_model_manager,
    load_system_prompt,
    vram_snapshot,
)
from common.config import load_brain
from common.schemas import LLMReply

ROOT = Path(__file__).resolve().parent.parent
SYSTEM = ROOT / "brain" / "prompts" / "system.md"


class FakeBackend:
    def __init__(self):
        self.unloaded = []
        self.chats = []

    def chat(self, messages, tools=None, model=None, options=None, keep_alive=None):
        self.chats.append(
            {"model": model, "messages": messages, "tools": tools, "options": options, "keep_alive": keep_alive}
        )
        return LLMReply(text="ok", model=model)

    def unload(self, model):
        self.unloaded.append(model)


def test_model_manager_swaps_and_unloads_other():
    cfg = load_brain().llm
    cfg.keep_alive = 60
    backend = FakeBackend()
    manager = ModelManager(cfg, backend=backend)
    assert manager.acquire("text") == cfg.text_model
    assert backend.unloaded == []
    assert manager.acquire("vision") == cfg.vision_model
    assert backend.unloaded == [cfg.text_model]
    assert manager.acquire("text") == cfg.text_model
    assert backend.unloaded == [cfg.text_model, cfg.vision_model]
    assert manager._current == cfg.text_model
    assert len(manager.switches) == 3


def test_chat_routes_model_and_clears_current_with_keep_alive_zero():
    cfg = load_brain().llm
    cfg.keep_alive = 0
    backend = FakeBackend()
    manager = ModelManager(cfg, backend=backend)
    manager.chat("text", [{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    assert backend.chats[-1]["model"] == cfg.text_model
    assert backend.chats[-1]["tools"] == [{"type": "function"}]
    assert manager._current is None


def test_model_for_task_returns_task_model():
    cfg = load_brain().llm
    manager = ModelManager(cfg, backend=FakeBackend())
    assert manager.model_for("task") == cfg.task_model
    assert manager.model_for("text") == cfg.text_model
    assert manager.model_for("vision") == cfg.vision_model


def test_task_cpu_coexists_with_gpu_vision():
    cfg = load_brain().llm
    cfg.keep_alive = 60
    cfg.task_num_gpu = 0
    cfg.task_coexist_with_vision = True
    backend = FakeBackend()
    manager = ModelManager(cfg, backend=backend)
    assert manager.acquire("vision") == cfg.vision_model
    assert manager.acquire("task") == cfg.task_model
    assert backend.unloaded == []
    assert manager._current_gpu == cfg.vision_model
    assert manager._current_cpu == cfg.task_model
    assert manager.acquire("vision") == cfg.vision_model
    assert backend.unloaded == []
    reply = manager.chat("task", [{"role": "user", "content": "pick a tool"}])
    assert reply.model == cfg.task_model
    assert backend.chats[-1]["options"]["num_gpu"] == 0
    assert manager._current_gpu == cfg.vision_model


def test_task_and_vision_swap_when_coexist_disabled():
    cfg = load_brain().llm
    cfg.task_num_gpu = 0
    cfg.task_coexist_with_vision = False
    backend = FakeBackend()
    manager = ModelManager(cfg, backend=backend)
    assert manager.acquire("vision") == cfg.vision_model
    assert manager.acquire("task") == cfg.task_model
    assert backend.unloaded == [cfg.vision_model]
    assert manager._current_gpu is None
    assert manager._current_cpu == cfg.task_model
    assert manager.acquire("vision") == cfg.vision_model
    assert backend.unloaded == [cfg.vision_model, cfg.task_model]
    assert manager._current_cpu is None


def test_task_cpu_survives_keep_alive_zero():
    cfg = load_brain().llm
    cfg.keep_alive = 0
    cfg.task_num_gpu = 0
    cfg.task_coexist_with_vision = True
    backend = FakeBackend()
    manager = ModelManager(cfg, backend=backend)
    manager.acquire("vision")
    manager.chat("task", [{"role": "user", "content": "x"}])
    assert manager._current_cpu == cfg.task_model
    assert manager._current_gpu == cfg.vision_model
    assert backend.unloaded == []


def test_options_per_kind():
    cfg = load_brain().llm
    cfg.keep_alive = 60
    cfg.text_num_gpu = None
    cfg.vision_num_gpu = None
    cfg.task_num_gpu = 0
    backend = FakeBackend()
    manager = ModelManager(cfg, backend=backend)
    manager.chat("text", [{"role": "user", "content": "x"}])
    text_options = backend.chats[-1]["options"]
    assert text_options["num_predict"] == cfg.max_tokens
    assert text_options["num_ctx"] == cfg.num_ctx
    assert "num_gpu" not in text_options
    manager.chat("vision", [{"role": "user", "content": "x"}])
    vision_options = backend.chats[-1]["options"]
    assert vision_options["num_predict"] == cfg.vision_max_tokens
    assert vision_options["num_ctx"] == cfg.vision_num_ctx
    manager.chat("task", [{"role": "user", "content": "x"}])
    task_options = backend.chats[-1]["options"]
    assert task_options["num_predict"] == cfg.task_max_tokens
    assert task_options["num_gpu"] == 0


def test_ollama_parses_tool_calls():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "hi there",
                    "tool_calls": [
                        {"function": {"name": "speak", "arguments": {"text": "hi"}}},
                        {"function": {"name": "remember", "arguments": "{\"text\": \"keys\"}"}},
                    ],
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")
    cfg = load_brain().llm
    backend = OllamaBackend(cfg, client=client)
    reply = backend.chat([{"role": "user", "content": "x"}], tools=[{"type": "function"}], model=cfg.text_model)
    assert reply.text == "hi there"
    assert [call.name for call in reply.tool_calls] == ["speak", "remember"]
    assert reply.tool_calls[0].arguments == {"text": "hi"}
    assert reply.tool_calls[1].arguments == {"text": "keys"}
    assert reply.model == cfg.text_model


def test_ollama_merges_options():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "ok"}})

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")
    cfg = load_brain().llm
    backend = OllamaBackend(cfg, client=client)
    backend.chat(
        [{"role": "user", "content": "x"}],
        model=cfg.task_model,
        options={"num_predict": 7, "num_ctx": 512, "num_gpu": 0},
    )
    options = seen[0]["options"]
    assert options["num_predict"] == 7
    assert options["num_ctx"] == 512
    assert options["num_gpu"] == 0


def test_ollama_unload_payload():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"done_reason": "unload"})

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")
    backend = OllamaBackend(load_brain().llm, client=client)
    backend.unload("qwen2.5:3b")
    assert seen[0] == {"model": "qwen2.5:3b", "messages": [], "keep_alive": 0}


def test_llama_cpp_backend_parses_openai_reply_and_tools():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "looking",
                            "tool_calls": [
                                {"function": {"name": "get_scene_state", "arguments": "{}"}},
                            ],
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")
    cfg = load_brain().llm
    backend = LlamaCppBackend(cfg, client=client)
    reply = backend.chat(
        [{"role": "user", "content": "who is here"}],
        tools=[{"type": "function"}],
        model=cfg.vision_model,
        options={"num_predict": 32},
    )
    assert reply.text == "looking"
    assert reply.model == cfg.vision_model
    assert reply.tool_calls[0].name == "get_scene_state"
    assert seen[0]["stream"] is False
    assert seen[0]["max_tokens"] == 32
    assert seen[0]["tool_choice"] == "auto"


def test_build_backend_selects_llama_cpp():
    cfg = load_brain().llm
    cfg.backend = "llama_cpp"
    assert isinstance(build_backend(cfg), LlamaCppBackend)


def test_vram_snapshot_shape():
    snapshot = vram_snapshot()
    assert set(snapshot) == {"used_mb", "total_mb"}
    assert snapshot["total_mb"] is None or snapshot["total_mb"] > 0


def test_system_prompt_and_messages():
    text = load_system_prompt(SYSTEM)
    assert text
    assert "camera" in text.lower()
    messages = build_messages(text, [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], "c")
    assert messages[0]["role"] == "system"
    assert messages[-1] == {"role": "user", "content": "c"}
    assert len(messages) == 4


def _ollama_available() -> bool:
    cfg = load_brain().llm
    try:
        return httpx.get(cfg.host + "/api/tags", timeout=2).status_code == 200
    except Exception:
        return False


@pytest.mark.timeout(600)
@pytest.mark.skipif(not _ollama_available(), reason="ollama server not reachable")
def test_ten_turns_then_vision_then_text():
    cfg = load_brain().llm
    cfg.keep_alive = 60
    cfg.max_tokens = 64
    manager = create_model_manager(cfg)
    system = load_system_prompt(SYSTEM)
    history = []
    max_used = 0
    total = None
    try:
        for turn in range(10):
            prompt = f"Reply with the single word turn{turn}."
            reply = manager.chat("text", build_messages(system, history, prompt))
            assert reply.text.strip()
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": reply.text})
            snapshot = vram_snapshot()
            total = snapshot["total_mb"] or total
            max_used = max(max_used, snapshot["used_mb"] or 0)

        image = cv2.imread(str(ROOT / "tests" / "data" / "lena.jpg"))
        ok, buffer = cv2.imencode(".jpg", image)
        assert ok
        encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
        vision = manager.chat(
            "vision",
            [
                {"role": "system", "content": system},
                {"role": "user", "content": "Describe this image in one short spoken sentence.", "images": [encoded]},
            ],
        )
        assert vision.text.strip()
        snapshot = vram_snapshot()
        max_used = max(max_used, snapshot["used_mb"] or 0)

        text = manager.chat("text", build_messages(system, [], "Say ok in one word."))
        assert text.text.strip()
        snapshot = vram_snapshot()
        max_used = max(max_used, snapshot["used_mb"] or 0)
        print("vram_max_mb", max_used, "vram_total_mb", total)
        assert total is None or max_used <= total
    finally:
        manager.unload_all()
        manager.close()
