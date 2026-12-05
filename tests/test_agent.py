"""Tests for the tool calling agent."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from brain.agent import Agent, PerceptionClient, tool_specs
from brain.llm import ModelManager
from brain.ui_actions import ActionBus
from brain.vision_qa import VisionAnswer
from common.config import load_brain, load_network
from common.schemas import LLMReply, MemoryHit, ToolCall

ROOT = Path(__file__).resolve().parent.parent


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


class LoopingManager:
    def __init__(self):
        self.calls = 0

    def chat(self, kind, messages, tools=None):
        self.calls += 1
        return LLMReply(text="", tool_calls=[ToolCall(name="get_scene_state", arguments={})])

    def model_for(self, kind):
        return "qwen2.5:3b"


class FakePerception:
    def __init__(self):
        self.state_calls = 0
        self.events = []
        self.set_calls = []
        self.zones = {"door": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]}
        self.raw_state = {
            "tracks": [
                {"track_id": 1, "label": "person", "conf": 0.91, "behaviour": "walking", "zone": "door"},
                {"track_id": 2, "label": "dog", "conf": 0.82, "behaviour": "running", "zone": "yard"},
            ],
            "zones": {},
            "admin_present": False,
        }
        self.report = {"summary": "one person and a dog"}

    def state_summary(self):
        self.state_calls += 1
        return "1 tracks; admin_present=True"

    def recent_events(self, n):
        self.events.append(n)
        return "person_enter"

    def set_zone(self, name, polygon):
        self.set_calls.append((name, polygon))
        return f"zone {name} updated"

    def state(self, timeout=None):
        return self.raw_state

    def latest_report(self):
        return self.report


class FakeVision:
    def __init__(self):
        self.questions = []

    def ask(self, question, frame_bytes=None):
        self.questions.append(question)
        return VisionAnswer(text="A cup.", model="moondream", cached=False, elapsed_s=0.1, image_sha="x")


class FakeTemporalVision:
    def __init__(self):
        self.calls = []

    def explain(self, context, count=6, span_s=6.0):
        self.calls.append({"context": context, "count": count, "span_s": span_s})
        return VisionAnswer(
            text="The dog is running and the person is walking.",
            model="qwen3-vl:8b-instruct",
            cached=False,
            elapsed_s=0.2,
            image_sha="frames",
        )


class FakeMemory:
    def __init__(self):
        self.added = []
        self.queries = []

    def add(self, text, meta):
        self.added.append((text, meta))
        return "mem1"

    def search(self, query, k=5, filters=None):
        self.queries.append((query, filters))
        return [MemoryHit(id="m1", text="keys in bag", score=0.9, meta={})]


class FakeSpeaker:
    def __init__(self):
        self.spoken = []

    def speak(self, text):
        self.spoken.append(text)


class FakeGate:
    def __init__(self, decision):
        self.decision = decision
        self.calls = []

    def allow(self, name):
        self.calls.append(name)
        return self.decision


def make_agent(manager, gate=None, speaker=None, actions=None, temporal_vision=None):
    brain = load_brain()
    perception = FakePerception()
    vision = FakeVision()
    memory = FakeMemory()
    speaker = speaker or FakeSpeaker()
    agent = Agent(
        brain,
        manager=manager,
        perception=perception,
        vision=vision,
        memory=memory,
        speaker=speaker,
        gate=gate,
        actions=actions,
        temporal_vision=temporal_vision,
    )
    return agent, perception, vision, memory, speaker


def test_direct_answer_without_tools():
    manager = ScriptedManager([LLMReply(text="hello")])
    agent, perception, _, _, speaker = make_agent(manager)
    reply = agent.handle("hi", speak=False)
    assert reply.text == "hello"
    assert reply.tools == []
    assert perception.state_calls == 0
    assert speaker.spoken == []


def test_get_scene_state_then_answer():
    manager = ScriptedManager(
        [LLMReply(tool_calls=[ToolCall(name="get_scene_state", arguments={})]), LLMReply(text="One person is here.")]
    )
    agent, perception, _, _, _ = make_agent(manager)
    reply = agent.handle("who is there", speak=False)
    assert reply.tools == ["get_scene_state"]
    assert perception.state_calls == 1
    assert reply.text == "One person is here."
    tool_messages = [msg for msg in manager.calls[-1]["messages"] if msg.get("role") == "tool"]
    assert tool_messages and tool_messages[0]["tool_name"] == "get_scene_state"


def test_scene_guard_forces_scene_state_when_model_skips():
    manager = ScriptedManager(
        [
            LLMReply(text="The get_scene_state tool is checking the camera."),
            LLMReply(text="There are five elephants in front of the camera."),
        ]
    )
    agent, perception, _, _, _ = make_agent(manager)
    reply = agent.handle("Who is in front of the camera?", speak=False)
    assert reply.tools == ["get_scene_state"]
    assert perception.state_calls == 1
    assert "five elephants" in reply.text.lower()


def test_scene_guard_forces_scene_state_for_who_is_in_view():
    manager = ScriptedManager([LLMReply(text="I can see people.")])
    agent, perception, _, _, _ = make_agent(manager)
    reply = agent.handle("Who is in view?", speak=False)
    assert reply.tools == ["get_scene_state"]
    assert perception.state_calls == 1


def test_vision_intent_forces_ask_about_view():
    manager = ScriptedManager([LLMReply(text="I cannot see it."), LLMReply(text="A cup is on the desk.")])
    agent, _, vision, _, _ = make_agent(manager)
    reply = agent.handle("What is in the image?", speak=False)
    assert reply.tools == ["ask_about_view"]
    assert vision.questions == ["What is in the image?"]
    assert "cup" in reply.text.lower()
    assert len(manager.calls) == 0


def test_vision_followup_forces_ask_about_view():
    manager = ScriptedManager([LLMReply(text="I do not know."), LLMReply(text="It is red.")])
    agent, _, vision, _, _ = make_agent(manager)
    reply = agent.handle("What color is it?", speak=False)
    assert reply.tools == ["ask_about_view"]
    assert vision.questions == ["What color is it?"]
    assert "cup" in reply.text.lower()
    assert len(manager.calls) == 0


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("ask_about_view", {"question": "What is on the desk?"}),
        ("search_memory", {"query": "keys", "time_range": "yesterday"}),
        ("remember", {"text": "my keys are in the blue bag"}),
        ("list_recent_events", {"n": 7}),
        ("set_zone", {"name": "desk", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]}),
        ("speak", {"text": "good morning"}),
    ],
)
def test_tool_execution(name, arguments):
    manager = ScriptedManager([LLMReply(tool_calls=[ToolCall(name=name, arguments=arguments)]), LLMReply(text="done")])
    agent, perception, vision, memory, speaker = make_agent(manager)
    reply = agent.handle("do it", speak=False)
    assert reply.tools == [name]
    if name == "ask_about_view":
        assert vision.questions == ["What is on the desk?"]
    elif name == "search_memory":
        assert memory.queries == [("keys", {"time_range": "yesterday"})]
    elif name == "remember":
        assert memory.added[0][0] == "my keys are in the blue bag"
    elif name == "list_recent_events":
        assert perception.events == [7]
    elif name == "set_zone":
        assert perception.set_calls[0][0] == "desk"
    elif name == "speak":
        assert speaker.spoken == ["good morning"]


def test_caps_tool_calls_at_three():
    calls = [ToolCall(name="get_scene_state", arguments={}) for _ in range(5)]
    manager = ScriptedManager([LLMReply(tool_calls=calls), LLMReply(text="final")])
    agent, perception, _, _, _ = make_agent(manager)
    reply = agent.handle("do everything", speak=False)
    assert len(reply.tools) == 3
    assert perception.state_calls == 3
    assert manager.calls[-1]["tools"] is None


def test_malformed_call_retried_once_then_answers():
    bad = ToolCall(name="search_memory", arguments={"query": ""})
    manager = ScriptedManager([LLMReply(tool_calls=[bad]), LLMReply(text="I will answer directly.")])
    agent, _, _, memory, _ = make_agent(manager)
    reply = agent.handle("look it up", speak=False)
    assert reply.text == "I will answer directly."
    assert reply.tools == []
    assert memory.queries == []
    assert any("invalid" in str(msg.get("content", "")).lower() for msg in manager.calls[1]["messages"])


def test_malformed_twice_falls_back_without_tools():
    bad = ToolCall(name="search_memory", arguments={"query": ""})
    manager = ScriptedManager([LLMReply(tool_calls=[bad]), LLMReply(tool_calls=[bad]), LLMReply(text="fallback")])
    agent, _, _, _, _ = make_agent(manager)
    reply = agent.handle("look it up", speak=False)
    assert reply.text == "fallback"
    assert manager.calls[-1]["tools"] is None


def test_unknown_tool_is_malformed():
    bad = ToolCall(name="delete_everything", arguments={})
    manager = ScriptedManager([LLMReply(tool_calls=[bad]), LLMReply(text="ok")])
    agent, _, _, _, _ = make_agent(manager)
    reply = agent.handle("x", speak=False)
    assert reply.text == "ok"


def test_gate_refuses_sensitive_tool():
    gate = FakeGate((False, "admin required"))
    call = ToolCall(name="set_zone", arguments={"name": "x", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]})
    manager = ScriptedManager([LLMReply(tool_calls=[call]), LLMReply(text="I cannot do that.")])
    agent, perception, _, _, _ = make_agent(manager, gate=gate)
    reply = agent.handle("set a zone", speak=False)
    assert reply.tools == ["set_zone"]
    assert gate.calls == ["set_zone"]
    assert perception.set_calls == []
    assert "admin" in reply.text.lower()


def test_gate_allows_sensitive_tool():
    gate = FakeGate((True, "ok"))
    call = ToolCall(name="set_zone", arguments={"name": "x", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]})
    manager = ScriptedManager([LLMReply(tool_calls=[call]), LLMReply(text="done")])
    agent, perception, _, _, _ = make_agent(manager, gate=gate)
    agent.handle("set a zone", speak=False)
    assert len(perception.set_calls) == 1


def test_no_infinite_loop_with_endless_tool_calls():
    manager = LoopingManager()
    agent, _, _, _, _ = make_agent(manager)
    reply = agent.handle("loop", speak=False)
    assert len(reply.tools) <= 3
    assert reply.iterations <= agent.max_calls + 3


def test_perception_client_merges_zone_and_sends_auth():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        if request.method == "GET" and request.url.path == "/zones":
            return httpx.Response(200, json={"zones": {"door": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]}})
        if request.method == "POST" and request.url.path == "/zones":
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={"zones": seen["body"]})
        return httpx.Response(200, json={"tracks": [], "zones": {}, "admin_present": False})

    network = load_network()
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url=network.jetson_url)
    perception = PerceptionClient(network, client=client)
    perception.set_zone("desk", [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5]])
    assert seen["auth"] == "Bearer change-me"
    assert "door" in seen["body"] and "desk" in seen["body"]


def test_tool_specs_cover_all_tools():
    specs = tool_specs()
    names = {spec["function"]["name"] for spec in specs}
    assert names == {
        "get_scene_state",
        "ask_about_view",
        "search_memory",
        "remember",
        "list_recent_events",
        "set_zone",
        "speak",
        "explain_scene",
        "explain_behaviour",
        "list_detections",
        "focus_track",
        "show_panel",
        "analyse_media",
        "start_analysis",
        "stop_analysis",
        "toggle_narration",
        "open_everything",
    }


def test_behaviour_guard_uses_temporal_vision():
    temporal = FakeTemporalVision()
    manager = ScriptedManager([])
    agent, _, _, _, _ = make_agent(manager, temporal_vision=temporal)
    reply = agent.handle("What is the dog doing?", speak=False)
    assert reply.tools == ["explain_behaviour"]
    assert temporal.calls and "one person and a dog" in temporal.calls[0]["context"]
    assert "running" in reply.text.lower()
    assert len(manager.calls) == 0


def test_explain_scene_tool_via_model():
    temporal = FakeTemporalVision()
    manager = ScriptedManager(
        [LLMReply(tool_calls=[ToolCall(name="explain_scene", arguments={"question": "what is here"})]), LLMReply(text="done")]
    )
    agent, _, _, _, _ = make_agent(manager, temporal_vision=temporal)
    reply = agent.handle("analyze the scene carefully", speak=False)
    assert reply.tools == ["explain_scene"]
    assert temporal.calls


def test_explain_behaviour_falls_back_to_vision():
    manager = ScriptedManager([])
    agent, _, vision, _, _ = make_agent(manager)
    reply = agent.handle("What is the person doing?", speak=False)
    assert reply.tools == ["explain_behaviour"]
    assert vision.questions


def test_list_detections_includes_label_conf_and_behaviour():
    manager = ScriptedManager(
        [LLMReply(tool_calls=[ToolCall(name="list_detections", arguments={"label": "dog"})]), LLMReply(text="The dog is running.")]
    )
    agent, _, _, _, _ = make_agent(manager)
    reply = agent.handle("list detections for dog", speak=False)
    assert reply.tools == ["list_detections"]
    tool_message = [msg for msg in manager.calls[-1]["messages"] if msg.get("role") == "tool"][0]
    assert "dog" in tool_message["content"]
    assert "0.82" in tool_message["content"]
    assert "running" in tool_message["content"]


@pytest.mark.parametrize(
    "name,arguments,action_type,payload",
    [
        ("show_panel", {"panel": "events"}, "show_panel", {"panel": "events"}),
        ("focus_track", {"track_id": 3}, "focus_track", {"track_id": 3}),
        ("analyse_media", {"path": "data/clip.mp4"}, "analyse_media", {"path": "data/clip.mp4"}),
        ("start_analysis", {"path": None}, "start_analysis", {}),
        ("stop_analysis", {}, "stop_analysis", {}),
        ("toggle_narration", {"enabled": True}, "toggle_narration", {"enabled": True}),
        ("open_everything", {}, "open_everything", {}),
    ],
)
def test_ui_tools_publish_actions(name, arguments, action_type, payload):
    actions = ActionBus()
    manager = ScriptedManager([LLMReply(tool_calls=[ToolCall(name=name, arguments=arguments)]), LLMReply(text="done")])
    agent, _, _, _, _ = make_agent(manager, actions=actions)
    reply = agent.handle("do the ui thing", speak=False)
    assert reply.tools == [name]
    pending = actions.pending()
    assert pending and pending[-1].type == action_type
    for key, value in payload.items():
        assert pending[-1].payload[key] == value
    if name == "toggle_narration":
        assert agent.narration is True


def test_open_everything_natural_language_guard():
    actions = ActionBus()
    manager = ScriptedManager([])
    agent, _, _, _, _ = make_agent(manager, actions=actions)
    reply = agent.handle("Open everything", speak=False)
    assert reply.tools == ["open_everything"]
    assert actions.pending()[-1].type == "open_everything"
    assert len(manager.calls) == 0


def test_show_events_natural_language_guard():
    actions = ActionBus()
    manager = ScriptedManager([])
    agent, _, _, _, _ = make_agent(manager, actions=actions)
    reply = agent.handle("Show events", speak=False)
    assert reply.tools == ["show_panel"]
    assert actions.pending()[-1].payload["panel"] == "events"


def test_perception_client_new_endpoints():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, dict(request.url.params)))
        if request.url.path == "/frames":
            return httpx.Response(
                200,
                json={
                    "frames": [
                        {"ts": 1.0, "image_base64": "abc", "width": 10, "height": 10},
                    ]
                },
            )
        if request.url.path == "/jobs" and request.method == "POST":
            return httpx.Response(200, json={"id": "j1", "status": "queued", "path": "x", "kind": "video"})
        if request.url.path == "/jobs":
            return httpx.Response(200, json={"jobs": [{"id": "j1"}]})
        if request.url.path == "/jobs/j1":
            return httpx.Response(200, json={"id": "j1", "status": "done"})
        if request.url.path == "/jobs/j1/report":
            return httpx.Response(200, json={"id": "r1", "summary": "ok"})
        if request.url.path == "/reports/latest":
            return httpx.Response(200, json={"id": "r1", "summary": "latest"})
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(404, json={})

    network = load_network()
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url=network.jetson_url)
    perception = PerceptionClient(network, client=client)
    frames = perception.frames(count=1, span_s=2.0)
    assert frames and frames[0].image_base64 == "abc"
    assert perception.submit_job("data/clip.mp4", kind="video")["id"] == "j1"
    assert perception.jobs()[0]["id"] == "j1"
    assert perception.job("j1")["status"] == "done"
    assert perception.job_report("j1")["summary"] == "ok"
    assert perception.latest_report()["summary"] == "latest"
    assert perception.health()["status"] == "ok"
    assert ("GET", "/frames", {"count": "1", "span_s": "2.0"}) in seen


def _ollama_available() -> bool:
    cfg = load_brain().llm
    try:
        return httpx.get(cfg.host + "/api/tags", timeout=2).status_code == 200
    except Exception:
        return False


ROUTING_PROMPTS = [
    ("Who is in the room right now?", "get_scene_state"),
    ("What is happening in front of the camera?", "get_scene_state"),
    ("Is the admin currently present?", "get_scene_state"),
    ("How many people are being tracked now?", "get_scene_state"),
    ("Which zones currently contain people?", "get_scene_state"),
    ("What is on my desk right now, using the camera?", "ask_about_view"),
    ("What is the person holding in the image?", "ask_about_view"),
    ("Describe the current camera picture in detail.", "ask_about_view"),
    ("What color is the mug on the table in the camera view?", "ask_about_view"),
    ("What happened yesterday?", "search_memory"),
    ("What happened an hour ago?", "search_memory"),
    ("Where did I leave my keys?", "search_memory"),
    ("Do you remember where the blue bag is?", "search_memory"),
    ("Remember that my keys are in the blue bag.", "remember"),
    ("Please remember the spare battery is in the drawer.", "remember"),
    ("List the last five events.", "list_recent_events"),
    ("What were the most recent events?", "list_recent_events"),
    ("Show me the latest events from the camera.", "list_recent_events"),
    ("Set the zone named front to the polygon 0,0 0.5,0 0.5,0.5 0,0.5.", "set_zone"),
    ("Say good morning out loud.", "speak"),
]


@pytest.mark.timeout(900)
@pytest.mark.skipif(not _ollama_available(), reason="ollama server not reachable")
def test_twenty_prompt_routing():
    brain = load_brain()
    brain.llm.keep_alive = 60
    brain.llm.max_tokens = 192
    brain.llm.temperature = 0.0
    manager = ModelManager(brain.llm)
    agent, _, _, _, _ = make_agent(manager)
    hits = 0
    results = []
    try:
        for prompt, expected in ROUTING_PROMPTS:
            agent.reset()
            reply = agent.handle(prompt, speak=False)
            chosen = reply.tools[0] if reply.tools else None
            results.append((prompt, expected, chosen))
            if chosen == expected:
                hits += 1
    finally:
        manager.unload_all()
        manager.close()
    accuracy = hits / len(ROUTING_PROMPTS)
    print("routing_accuracy", round(accuracy, 3), "hits", hits, "of", len(ROUTING_PROMPTS))
    for prompt, expected, chosen in results:
        if chosen != expected:
            print("miss", repr(prompt), "expected", expected, "got", chosen)
    assert accuracy >= 0.85
