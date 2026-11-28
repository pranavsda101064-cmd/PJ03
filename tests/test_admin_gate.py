"""Tests for the admin gate and its use inside the agent."""

from __future__ import annotations

import time

import httpx
import pytest

from brain.admin_gate import AdminGate
from brain.agent import Agent, PerceptionClient
from brain.vision_qa import VisionAnswer
from common.config import load_brain, load_network
from common.schemas import LLMReply, MemoryHit, ToolCall

NOW = 1000.0


def state(admin: bool = True, ts: float = NOW, persons: int = 1) -> dict:
    tracks = [
        {"track_id": index + 1, "label": "person", "conf": 0.9, "box": [0, 0, 10, 10], "age_frames": 5}
        for index in range(persons)
    ]
    return {"ts": ts, "admin_present": admin, "tracks": tracks, "zones": {}, "last_events": []}


class Provider:
    def __init__(self, value):
        self.value = value

    def state(self):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def make_gate(value):
    cfg = load_brain().admin
    return AdminGate(cfg, Provider(value), clock=lambda: NOW)


def test_allows_sensitive_with_admin_present():
    gate = make_gate(state(admin=True))
    allowed, reason = gate.allow("set_zone")
    assert allowed is True
    assert "admin present" in reason
    assert gate.decisions[-1].allowed is True


def test_refuses_with_unknown_person_only():
    gate = make_gate(state(admin=False))
    allowed, reason = gate.allow("set_zone")
    assert allowed is False
    assert "not present" in reason


def test_refuses_when_state_is_stale():
    gate = make_gate(state(admin=True, ts=NOW - 10))
    allowed, reason = gate.allow("delete_memory")
    assert allowed is False
    assert "stale" in reason


def test_refuses_when_no_person_in_view():
    gate = make_gate(state(admin=True, persons=0))
    allowed, reason = gate.allow("set_zone")
    assert allowed is False
    assert "no person" in reason


def test_refuses_when_state_unavailable():
    gate = make_gate(RuntimeError("jetson down"))
    allowed, reason = gate.allow("set_zone")
    assert allowed is False
    assert "unavailable" in reason


def test_non_sensitive_tool_always_allowed():
    gate = make_gate(RuntimeError("should not be called"))
    allowed, reason = gate.allow("get_scene_state")
    assert allowed is True
    assert reason == "not a sensitive tool"


def test_sensitive_tool_list_from_config():
    gate = make_gate(state())
    for name in ("set_zone", "delete_memory", "change_config", "show_evidence", "expose_evidence"):
        assert gate.is_sensitive(name) is True


class ScriptedManager:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, kind, messages, tools=None):
        self.calls.append({"kind": kind, "messages": list(messages), "tools": tools})
        if self.replies:
            return self.replies.pop(0)
        return LLMReply(text="done")

    def model_for(self, kind):
        return "qwen2.5:3b"


class FakePerception:
    def __init__(self):
        self.set_calls = []

    def state_summary(self):
        return "1 tracks"

    def recent_events(self, n):
        return "person_enter"

    def set_zone(self, name, polygon):
        self.set_calls.append((name, polygon))
        return f"zone {name} updated"


class FakeVision:
    def ask(self, question, frame_bytes=None):
        return VisionAnswer(text="A cup.", model="moondream", cached=False, elapsed_s=0.1, image_sha="x")


class FakeMemory:
    def add(self, text, meta):
        return "mem1"

    def search(self, query, k=5, filters=None):
        return [MemoryHit(id="m1", text="keys", score=0.9, meta={})]


class FakeSpeaker:
    def speak(self, text):
        pass


SET_ZONE_CALL = ToolCall(
    name="set_zone",
    arguments={"name": "front", "polygon": [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]},
)


def run_agent_with_state(value):
    brain = load_brain()
    manager = ScriptedManager([LLMReply(tool_calls=[SET_ZONE_CALL]), LLMReply(text="done")])
    perception = FakePerception()
    gate = AdminGate(brain.admin, Provider(value), clock=lambda: NOW)
    agent = Agent(
        brain,
        manager=manager,
        perception=perception,
        vision=FakeVision(),
        memory=FakeMemory(),
        speaker=FakeSpeaker(),
        gate=gate,
    )
    reply = agent.handle("set the front zone", speak=False)
    return reply, perception, manager


def test_agent_runs_sensitive_tool_for_admin():
    reply, perception, _ = run_agent_with_state(state(admin=True))
    assert reply.tools == ["set_zone"]
    assert len(perception.set_calls) == 1


def test_agent_refuses_sensitive_tool_for_unknown():
    reply, perception, manager = run_agent_with_state(state(admin=False))
    assert perception.set_calls == []
    tool_messages = [msg for msg in manager.calls[-1]["messages"] if msg.get("role") == "tool"]
    assert tool_messages and "refused" in str(tool_messages[0]["content"])


def test_agent_denies_when_face_feed_drops():
    reply, perception, _ = run_agent_with_state(state(admin=True, ts=NOW - 10))
    assert perception.set_calls == []


def test_perception_client_state_fetch():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer change-me"
        return httpx.Response(200, json=state(admin=True))

    network = load_network()
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url=network.jetson_url)
    perception = PerceptionClient(network, client=client)
    fetched = perception.state()
    assert fetched["admin_present"] is True
