"""Tool calling agent over Qwen with schema validation and a call cap."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import BaseModel, Field, field_validator

from brain.llm import ModelManager, build_messages, load_system_prompt
from brain.memory import MemoryStore
from brain.vision_qa import VisionAnswer, VisionQA
from common.config import BrainConfig, NetworkConfig
from common.interfaces import TTS
from common.schemas import LLMReply, MemoryHit, ToolCall

LOGGER = logging.getLogger(__name__)

AGENT_SYSTEM = """
You are the PJ03 assistant and you can call tools.
Tool guide:
- get_scene_state: current people, objects, zones, and admin presence.
- ask_about_view: detailed questions about the current camera image.
- list_recent_events: what happened recently.
- search_memory: what happened earlier, yesterday, last hour, or previously remembered facts.
- remember: store a fact the user asks you to keep.
- set_zone: define a camera zone. Admin only.
- speak: say something out loud.
Use a tool when the answer depends on the camera, on memory, or on an action. If the user just chats, answer directly.
For anything about the past, earlier times, yesterday, last hour, an hour ago, or whether you remember something, use search_memory.
Use list_recent_events only when the user asks for the latest few events.
If a tool result starts with refused, say that the action needs the enrolled admin in front of the camera. Never claim the admin is present when the tool was refused.
Examples:
- "Where did I leave my keys?" calls search_memory.
- "Do you remember where the blue bag is?" calls search_memory.
- "What happened yesterday?" calls search_memory.
- "List the latest events." calls list_recent_events.
After tool results, reply in one or two short spoken sentences. Never invent camera details.
"""

SENSITIVE_TOOLS = {"set_zone"}


class EmptyArgs(BaseModel):
    pass


class AskViewArgs(BaseModel):
    question: str = Field(min_length=1, description="The question about the current camera image.")


class SearchMemoryArgs(BaseModel):
    query: str = Field(min_length=1, description="What to look for in memory.")
    time_range: str | None = Field(default=None, description="Optional time range such as last hour, today, yesterday.")


class RememberArgs(BaseModel):
    text: str = Field(min_length=1, description="The fact to remember.")


class RecentEventsArgs(BaseModel):
    n: int = Field(default=5, ge=1, le=50, description="How many recent events to list.")


class SetZoneArgs(BaseModel):
    name: str = Field(min_length=1, description="Zone name.")
    polygon: list[list[float]] = Field(min_length=3, description="Polygon points in normalized 0..1 coordinates.")

    @field_validator("polygon")
    @classmethod
    def _check_points(cls, value: list[list[float]]) -> list[list[float]]:
        for point in value:
            if len(point) != 2:
                raise ValueError("each polygon point needs exactly two coordinates")
        return value


class SpeakArgs(BaseModel):
    text: str = Field(min_length=1, description="Text to say out loud.")


ARG_MODELS: dict[str, type[BaseModel]] = {
    "get_scene_state": EmptyArgs,
    "ask_about_view": AskViewArgs,
    "search_memory": SearchMemoryArgs,
    "remember": RememberArgs,
    "list_recent_events": RecentEventsArgs,
    "set_zone": SetZoneArgs,
    "speak": SpeakArgs,
}

TOOL_DESCRIPTIONS = {
    "get_scene_state": "Get the current scene: people and objects visible now, zone counts, and whether the admin is present. Use for who is there, what is happening, or anyone at the door.",
    "ask_about_view": "Ask a detailed question about the current camera image, such as what is on the table or what someone is holding.",
    "search_memory": "Search stored memories and past events by meaning. Use for anything about the past: yesterday, last hour, an hour ago, previously, or whether you remember something.",
    "remember": "Store a fact the user wants remembered, such as where an object is or a note for later.",
    "list_recent_events": "List a short number of the newest perception events only. Do not use for time ranged history like yesterday or an hour ago.",
    "set_zone": "Create or update a named polygon zone for the camera. Admin only.",
    "speak": "Speak a message out loud immediately. Use only when the user asks you to say something.",
}


def tool_specs() -> list[dict[str, Any]]:
    """Return Ollama tool specifications generated from the argument models."""
    specs = []
    for name, model in ARG_MODELS.items():
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": TOOL_DESCRIPTIONS[name],
                    "parameters": model.model_json_schema(),
                },
            }
        )
    return specs


class PerceptionClient:
    """Small HTTP client for the perception state, events, and zones."""

    def __init__(self, network: NetworkConfig, client: httpx.Client | None = None) -> None:
        self.network = network
        self._headers = {"Authorization": f"Bearer {network.auth_token}"}
        self._client = client if client is not None else httpx.Client(
            base_url=network.jetson_url,
            timeout=10.0,
            headers=self._headers,
        )

    def state(self, timeout: float | None = None) -> dict[str, Any]:
        """Return the raw perception state."""
        response = self._client.get("/state", headers=self._headers, timeout=timeout)
        response.raise_for_status()
        return response.json()

    def state_summary(self) -> str:
        """Return a short human readable scene summary."""
        state = self.state()
        tracks = state.get("tracks", [])
        zones = state.get("zones", {})
        labels = sorted({str(track.get("label")) for track in tracks if track.get("label")})
        parts = [f"{len(tracks)} tracks", f"admin_present={state.get('admin_present')}"]
        if labels:
            parts.append("labels=" + ", ".join(labels))
        if zones:
            parts.append("zones=" + ", ".join(f"{name}:{info.get('count')}" for name, info in zones.items()))
        return "; ".join(parts)

    def recent_events(self, n: int) -> str:
        """Return the most recent events as short lines."""
        response = self._client.get("/events", params={"since": 0.0, "limit": n}, headers=self._headers)
        response.raise_for_status()
        events = response.json()
        if not events:
            return "no recent events"
        lines = []
        for event in events[-n:]:
            line = f"{event.get('ts')} {event.get('type')}"
            if event.get("zone"):
                line += f" zone={event['zone']}"
            if event.get("label"):
                line += f" label={event['label']}"
            lines.append(line)
        return "\n".join(lines)

    def zones(self) -> dict[str, list[list[float]]]:
        """Return current zones."""
        response = self._client.get("/zones", headers=self._headers)
        response.raise_for_status()
        return response.json().get("zones", {})

    def set_zone(self, name: str, polygon: list[list[float]]) -> str:
        """Merge one zone into the current set and post it."""
        current = self.zones()
        current[name] = polygon
        response = self._client.post("/zones", json=current, headers=self._headers)
        response.raise_for_status()
        return f"zone {name} updated"


@dataclass
class AgentReply:
    """Result of one agent turn."""

    text: str
    tools: list[str] = field(default_factory=list)
    spoken: bool = False
    iterations: int = 0


class Agent:
    """Runs the tool loop with validation and a hard tool call cap."""

    def __init__(
        self,
        brain: BrainConfig,
        network: NetworkConfig | None = None,
        manager: ModelManager | None = None,
        perception: Any | None = None,
        vision: Any | None = None,
        memory: MemoryStore | None = None,
        speaker: TTS | None = None,
        gate: Any | None = None,
    ) -> None:
        self.brain = brain
        self.manager = manager if manager is not None else ModelManager(brain.llm)
        self.perception = perception
        if self.perception is None:
            if network is None:
                raise ValueError("network or perception client is required")
            self.perception = PerceptionClient(network)
        self.vision = vision
        self.memory = memory
        self.speaker = speaker
        self.gate = gate
        self.max_calls = max(int(brain.agent.max_tool_calls), 0)
        self.system = (load_system_prompt(brain.llm.system_prompt) + "\n\n" + AGENT_SYSTEM).strip()
        self.history: list[dict[str, Any]] = []

    def reset(self) -> None:
        """Clear conversation history."""
        self.history.clear()

    MEMORY_CUES = (
        "do you remember",
        "where did i",
        "where are my",
        "where is my",
        "yesterday",
        "last hour",
        "an hour ago",
        "last week",
        "previously",
        "earlier today",
    )
    VISION_CUES = (
        "in the image",
        "in the picture",
        "in the photo",
        "what do you see",
        "describe the scene",
        "describe the image",
        "on my desk",
        "on the table",
        "in the view",
        "look like",
        "look at",
        "what color",
        "what does it look like",
        "describe it",
        "what is that",
        "what is this",
        "is there a",
        "is there an",
    )
    SCENE_CUES = (
        "who is in front",
        "who is at the door",
        "who is in the room",
        "who is there",
        "who's there",
        "is anyone",
        "is the admin",
        "admin present",
        "what is happening",
        "what is in front",
        "how many",
    )

    @classmethod
    def _memory_intent(cls, text: str) -> bool:
        lowered = text.lower()
        if "remember that" in lowered or "please remember" in lowered:
            return False
        return any(cue in lowered for cue in cls.MEMORY_CUES)

    @classmethod
    def _vision_intent(cls, text: str) -> bool:
        lowered = text.lower()
        return any(cue in lowered for cue in cls.VISION_CUES)

    @classmethod
    def _scene_intent(cls, text: str) -> bool:
        lowered = text.lower()
        return any(cue in lowered for cue in cls.SCENE_CUES)

    @staticmethod
    def _time_hint(text: str) -> str | None:
        lowered = text.lower()
        if "yesterday" in lowered:
            return "yesterday"
        if "an hour" in lowered or "last hour" in lowered:
            return "last hour"
        if "last week" in lowered:
            return "last week"
        if "today" in lowered:
            return "today"
        return None

    def _parse(self, call: ToolCall) -> BaseModel:
        model = ARG_MODELS.get(call.name)
        if model is None:
            raise ValueError(f"unknown tool {call.name}")
        return model.model_validate(call.arguments)

    def _execute(self, call: ToolCall, args: BaseModel) -> str:
        if call.name in SENSITIVE_TOOLS and self.gate is not None:
            allowed, reason = self.gate.allow(call.name)
            if not allowed:
                return f"refused: {reason}"
        try:
            if call.name == "get_scene_state":
                return self.perception.state_summary()
            if call.name == "list_recent_events":
                return self.perception.recent_events(args.n)  # type: ignore[attr-defined]
            if call.name == "set_zone":
                return self.perception.set_zone(args.name, args.polygon)  # type: ignore[attr-defined]
            if call.name == "ask_about_view":
                if self.vision is None:
                    return "vision is not available"
                answer = self.vision.ask(args.question)  # type: ignore[attr-defined]
                return answer.text
            if call.name == "search_memory":
                if self.memory is None:
                    return "memory is not available"
                filters = {"time_range": args.time_range} if args.time_range else None  # type: ignore[attr-defined]
                hits = self.memory.search(args.query, k=5, filters=filters)  # type: ignore[attr-defined]
                if not hits:
                    return "no memories found"
                return "\n".join(f"{index + 1}. {hit.text} (score {hit.score:.2f})" for index, hit in enumerate(hits))
            if call.name == "remember":
                if self.memory is None:
                    return "memory is not available"
                memory_id = self.memory.add(args.text, {"type": "note", "source": "user"})  # type: ignore[attr-defined]
                return f"remembered as {memory_id}"
            if call.name == "speak":
                if self.speaker is None:
                    return "speaker is not available"
                self.speaker.speak(args.text)  # type: ignore[attr-defined]
                return "spoken"
        except Exception as exc:
            LOGGER.exception("tool %s failed", call.name)
            return f"error: {exc}"
        return "no result"

    def _finish(self, text: str, executed: list[ToolCall], user_text: str, speak: bool, iterations: int) -> AgentReply:
        final = text.strip() or "I could not complete that."
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": final})
        spoken = False
        if speak and self.speaker is not None:
            self.speaker.speak(final)
            spoken = True
        return AgentReply(text=final, tools=[call.name for call in executed], spoken=spoken, iterations=iterations)

    def handle(self, user_text: str, speak: bool = True) -> AgentReply:
        """Run one user turn through the model and tools."""
        if (
            self.vision is not None
            and self._vision_intent(user_text)
            and not self._memory_intent(user_text)
        ):
            call = ToolCall(name="ask_about_view", arguments={"question": user_text})
            try:
                result = self._execute(call, self._parse(call))
            except Exception:
                result = "error: vision failed"
            if result and not result.startswith("error:") and result != "vision is not available":
                return self._finish(result, [call], user_text, speak, 1)
        messages = build_messages(self.system, self.history, user_text)
        executed: list[ToolCall] = []
        malformed_retried = False
        iterations = 0
        for _ in range(self.max_calls + 3):
            iterations += 1
            remaining = self.max_calls - len(executed)
            specs = tool_specs() if remaining > 0 else None
            reply = self.manager.chat("text", messages, tools=specs)
            calls = reply.tool_calls[:remaining] if reply.tool_calls else []
            force_memory = (
                remaining > 0
                and self._memory_intent(user_text)
                and not any(call.name == "search_memory" for call in executed)
                and (
                    not calls
                    or calls[0].name == "search_memory"
                    or (calls[0].name == "list_recent_events" and self._time_hint(user_text) is not None)
                )
            )
            if force_memory:
                call = ToolCall(
                    name="search_memory",
                    arguments={"query": user_text, "time_range": self._time_hint(user_text)},
                )
                result = self._execute(call, self._parse(call))
                executed.append(call)
                messages.append(
                    {
                        "role": "assistant",
                        "content": reply.text,
                        "tool_calls": [{"function": {"name": call.name, "arguments": call.arguments}}],
                    }
                )
                messages.append({"role": "tool", "content": result, "tool_name": call.name})
                messages.append(
                    {"role": "user", "content": "Use the memory results to answer the user in one or two short spoken sentences."}
                )
                continue
            force_vision = (
                remaining > 0
                and self._vision_intent(user_text)
                and not any(call.name == "search_memory" for call in executed)
                and not any(call.name == "ask_about_view" for call in executed)
                and (not calls or calls[0].name == "get_scene_state")
            )
            if force_vision:
                call = ToolCall(name="ask_about_view", arguments={"question": user_text})
                result = self._execute(call, self._parse(call))
                executed.append(call)
                if result and not result.startswith("error:"):
                    return self._finish(result, executed, user_text, speak, iterations)
                messages.append({"role": "tool", "content": result, "tool_name": call.name})
                messages.append(
                    {"role": "user", "content": "Vision is unavailable. Answer directly and say you cannot see it."}
                )
                continue
            force_scene = (
                remaining > 0
                and self._scene_intent(user_text)
                and not any(
                    call.name in {"get_scene_state", "ask_about_view", "search_memory"} for call in executed
                )
                and (not calls or calls[0].name != "get_scene_state")
            )
            if force_scene:
                call = ToolCall(name="get_scene_state", arguments={})
                result = self._execute(call, self._parse(call))
                executed.append(call)
                if result and not result.startswith("error:"):
                    messages.append(
                        {
                            "role": "assistant",
                            "content": reply.text,
                            "tool_calls": [{"function": {"name": call.name, "arguments": call.arguments}}],
                        }
                    )
                    messages.append({"role": "tool", "content": result, "tool_name": call.name})
                    messages.append(
                        {"role": "user", "content": "Answer the user using the scene state in one or two short sentences."}
                    )
                    continue
            if not calls:
                return self._finish(reply.text, executed, user_text, speak, iterations)
            calls = reply.tool_calls[:remaining]
            parsed: list[BaseModel] = []
            invalid: str | None = None
            for call in calls:
                try:
                    parsed.append(self._parse(call))
                except Exception as exc:
                    invalid = f"{call.name}: {exc}"
                    break
            if invalid is not None:
                if not malformed_retried:
                    malformed_retried = True
                    messages.append(
                        {
                            "role": "assistant",
                            "content": reply.text,
                            "tool_calls": [
                                {"function": {"name": call.name, "arguments": call.arguments}}
                                for call in reply.tool_calls
                            ],
                        }
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": f"That tool call was invalid ({invalid}). Reply with a valid tool call or answer directly.",
                        }
                    )
                    continue
                messages.append({"role": "user", "content": "Answer the user directly without tools."})
                final = self.manager.chat("text", messages)
                return self._finish(final.text, executed, user_text, speak, iterations)
            messages.append(
                {
                    "role": "assistant",
                    "content": reply.text,
                    "tool_calls": [
                        {"function": {"name": call.name, "arguments": call.arguments}} for call in calls
                    ],
                }
            )
            for call, args in zip(calls, parsed):
                result = self._execute(call, args)
                executed.append(call)
                messages.append({"role": "tool", "content": result, "tool_name": call.name})
                if result.startswith("refused:"):
                    return self._finish(
                        "I can only do that when the enrolled admin is in front of the camera.",
                        executed,
                        user_text,
                        speak,
                        iterations,
                    )
                if len(calls) == 1 and call.name == "ask_about_view" and result and not result.startswith("error:"):
                    return self._finish(result, executed, user_text, speak, iterations)
            if len(executed) >= self.max_calls:
                messages.append({"role": "user", "content": "Tool limit reached. Answer the user now using the results."})
                final = self.manager.chat("text", messages)
                return self._finish(final.text, executed, user_text, speak, iterations)
        final = self.manager.chat("text", messages)
        return self._finish(final.text, executed, user_text, speak, iterations)


def create_agent(
    brain: BrainConfig,
    network: NetworkConfig | None = None,
    manager: ModelManager | None = None,
    perception: Any | None = None,
    vision: Any | None = None,
    memory: MemoryStore | None = None,
    speaker: TTS | None = None,
    gate: Any | None = None,
) -> Agent:
    """Build an Agent from config and optional injected services."""
    return Agent(
        brain,
        network=network,
        manager=manager,
        perception=perception,
        vision=vision,
        memory=memory,
        speaker=speaker,
        gate=gate,
    )
