"""Tool calling agent over Qwen with schema validation and a call cap."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import BaseModel, Field, field_validator

from brain.llm import ModelManager, build_messages, load_system_prompt
from brain.memory import MemoryStore
from brain.ui_actions import ActionBus
from brain.vision_qa import VisionAnswer, VisionQA
from common.config import BrainConfig, NetworkConfig
from common.interfaces import TTS
from common.schemas import FrameSample, LLMReply, MemoryHit, ToolCall

LOGGER = logging.getLogger(__name__)

AGENT_SYSTEM = """
You are PJ03, a JARVIS style local assistant that can see through a camera, remember things, and drive the dashboard.
Tool guide:
- get_scene_state: current people, objects, zones, and admin presence.
- ask_about_view: detailed questions about the current camera image.
- explain_scene: a grounded description of the current scene from recent frames.
- explain_behaviour: what people and animals are doing, their motion, posture, and interactions.
- list_detections: tracked objects with label, confidence, and behaviour, optionally filtered by label.
- list_recent_events: what happened recently.
- search_memory: what happened earlier, yesterday, last hour, or previously remembered facts.
- remember: store a fact the user asks you to keep.
- set_zone: define a camera zone. Admin only.
- speak: say something out loud.
- show_panel: open a dashboard panel such as events, report, or all.
- focus_track: focus the dashboard on one track id.
- analyse_media or start_analysis: analyse an image or video on the perception node.
- stop_analysis: stop the current offline analysis.
- toggle_narration: turn live narration on or off.
- open_everything: open the full dashboard with view, events, and report.
Use a tool when the answer depends on the camera, on memory, or on an action. If the user just chats, answer directly.
For anything about the past, earlier times, yesterday, last hour, an hour ago, or whether you remember something, use search_memory.
When the user asks what someone or an animal is doing, about behaviour, a herd, an interaction, running, or walking, use explain_behaviour.
When the user asks to visualise something, open a panel, show events, show a report, analyse media, or turn on narration, use the matching UI tool.
Use list_recent_events only when the user asks for the latest few events.
If a tool result starts with refused, say that the action needs the enrolled admin in front of the camera. Never claim the admin is present when the tool was refused.
Examples:
- "Where did I leave my keys?" calls search_memory.
- "What is the dog doing?" calls explain_behaviour.
- "What happened yesterday?" calls search_memory.
- "Open everything." calls open_everything.
- "Show the events panel." calls show_panel.
After tool results, reply in one or two short spoken sentences. State confidence when you describe what you see. Never invent camera details.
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


class ExplainSceneArgs(BaseModel):
    question: str | None = Field(default=None, description="Optional focus for the scene explanation.")


class ExplainBehaviourArgs(BaseModel):
    window_s: float | None = Field(default=None, gt=0, le=60, description="Seconds of recent frames to inspect.")


class ListDetectionsArgs(BaseModel):
    label: str | None = Field(default=None, description="Optional label filter such as person or dog.")


class FocusTrackArgs(BaseModel):
    track_id: int = Field(ge=0, description="Track id to focus in the dashboard.")


class ShowPanelArgs(BaseModel):
    panel: str = Field(min_length=1, description="Panel name such as events, report, memory, or all.")


class AnalyseMediaArgs(BaseModel):
    path: str | None = Field(default=None, description="Path of the media to analyse on the perception node.")


class StartAnalysisArgs(BaseModel):
    path: str | None = Field(default=None, description="Optional path to analyse; empty analyses the live view.")


class StopAnalysisArgs(BaseModel):
    pass


class ToggleNarrationArgs(BaseModel):
    enabled: bool | None = Field(default=None, description="Turn narration on or off; empty toggles it.")


class OpenEverythingArgs(BaseModel):
    pass


ARG_MODELS: dict[str, type[BaseModel]] = {
    "get_scene_state": EmptyArgs,
    "ask_about_view": AskViewArgs,
    "search_memory": SearchMemoryArgs,
    "remember": RememberArgs,
    "list_recent_events": RecentEventsArgs,
    "set_zone": SetZoneArgs,
    "speak": SpeakArgs,
    "explain_scene": ExplainSceneArgs,
    "explain_behaviour": ExplainBehaviourArgs,
    "list_detections": ListDetectionsArgs,
    "focus_track": FocusTrackArgs,
    "show_panel": ShowPanelArgs,
    "analyse_media": AnalyseMediaArgs,
    "start_analysis": StartAnalysisArgs,
    "stop_analysis": StopAnalysisArgs,
    "toggle_narration": ToggleNarrationArgs,
    "open_everything": OpenEverythingArgs,
}

TOOL_DESCRIPTIONS = {
    "get_scene_state": "Get the current scene: people and objects visible now, zone counts, and whether the admin is present. Use for who is there or anyone at the door.",
    "ask_about_view": "Ask a detailed question about the current camera image, such as what is on the table or what someone is holding.",
    "search_memory": "Search stored memories and past events by meaning. Use for anything about the past: yesterday, last hour, an hour ago, previously, or whether you remember something.",
    "remember": "Store a fact the user wants remembered, such as where an object is or a note for later.",
    "list_recent_events": "List a short number of the newest perception events only. Do not use for time ranged history like yesterday or an hour ago.",
    "set_zone": "Create or update a named polygon zone for the camera. Admin only.",
    "speak": "Speak a message out loud immediately. Use only when the user asks you to say something.",
    "explain_scene": "Explain the current scene using recent frames and detector context, including what is present and what is happening.",
    "explain_behaviour": "Explain what people and animals are doing across recent frames, including motion, posture, and interactions.",
    "list_detections": "List tracked detections with label, confidence, and behaviour, optionally filtered by label.",
    "focus_track": "Focus the dashboard on one tracked object by track id.",
    "show_panel": "Open a dashboard panel such as events, report, memory, detections, or all.",
    "analyse_media": "Send an image or video path to the perception node for offline analysis and a scene report.",
    "start_analysis": "Start an offline analysis job on a media path or on the live view.",
    "stop_analysis": "Stop the current offline analysis job.",
    "toggle_narration": "Turn live spoken narration of events on or off.",
    "open_everything": "Open the full dashboard with live view, event timeline, and latest report.",
}


def tool_specs(*, include_speak: bool = True) -> list[dict[str, Any]]:
    """Return Ollama tool specifications generated from the argument models."""
    specs = []
    for name, model in ARG_MODELS.items():
        if not include_speak and name == "speak":
            continue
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

    def frames(self, count: int = 6, span_s: float = 6.0) -> list[FrameSample]:
        """Return recent frames for temporal vision."""
        response = self._client.get(
            "/frames",
            params={"count": count, "span_s": span_s},
            headers=self._headers,
        )
        response.raise_for_status()
        data = response.json()
        items = data.get("frames") if isinstance(data, dict) else data
        frames: list[FrameSample] = []
        for item in items or []:
            if isinstance(item, dict):
                frames.append(FrameSample.model_validate(item))
        return frames

    def submit_job(self, path: str, kind: str | None = None) -> dict[str, Any]:
        """Submit an offline media analysis job."""
        payload: dict[str, Any] = {"path": path}
        if kind is not None:
            payload["kind"] = kind
        response = self._client.post("/jobs", json=payload, headers=self._headers)
        response.raise_for_status()
        return response.json()

    def jobs(self) -> list[dict[str, Any]]:
        """Return all known offline analysis jobs."""
        response = self._client.get("/jobs", headers=self._headers)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, dict):
            return list(data.get("jobs", []))
        return list(data)

    def job(self, job_id: str) -> dict[str, Any]:
        """Return one offline analysis job status."""
        response = self._client.get(f"/jobs/{job_id}", headers=self._headers)
        response.raise_for_status()
        return response.json()

    def job_report(self, job_id: str) -> dict[str, Any]:
        """Return the scene report for one offline analysis job."""
        response = self._client.get(f"/jobs/{job_id}/report", headers=self._headers)
        response.raise_for_status()
        return response.json()

    def latest_report(self) -> dict[str, Any]:
        """Return the latest scene report from the perception node."""
        response = self._client.get("/reports/latest", headers=self._headers)
        response.raise_for_status()
        return response.json()

    def health(self) -> dict[str, Any]:
        """Return perception node health."""
        response = self._client.get("/health", headers=self._headers)
        response.raise_for_status()
        return response.json()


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
        actions: ActionBus | None = None,
        temporal_vision: Any | None = None,
        narration: bool = False,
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
        self.actions = actions
        self.temporal_vision = temporal_vision
        self.narration = bool(narration)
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
        "camera picture",
        "camera view",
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
        "who is in view",
        "who is visible",
        "who do you see",
        "what is in view",
        "who is there",
        "who's there",
        "is anyone",
        "is the admin",
        "admin present",
        "what is happening",
        "what is in front",
        "how many",
        "which zones",
        "zones contain",
        "zone contain",
        "in which zone",
    )
    REMEMBER_CUES = (
        "remember that",
        "please remember",
        "remember the",
        "keep in mind",
        "make a note",
        "note that",
    )
    BEHAVIOUR_CUES = (
        "doing",
        "behaviour",
        "behavior",
        "herd",
        "interaction",
        "interacting",
        "running",
        "walking",
        "moving",
        "chasing",
        "playing",
        "sitting",
        "standing",
        "lying",
    )

    @classmethod
    def _behaviour_intent(cls, text: str) -> bool:
        lowered = text.lower()
        return any(cue in lowered for cue in cls.BEHAVIOUR_CUES)

    @staticmethod
    def _ui_action_for(text: str) -> tuple[str, dict[str, Any]] | None:
        """Map a natural request to a dashboard UI tool call."""
        lowered = text.lower()
        match = re.search(r"track\s+(\d+)|focus\s+(?:on\s+)?(?:track\s+)?(\d+)", lowered)
        rules: list[tuple[tuple[str, ...], str, dict[str, Any]]] = [
            (("open everything", "everything at once", "open it all"), "open_everything", {}),
            (("stop analysis", "stop analysing", "stop analyzing"), "stop_analysis", {}),
            (("start analysis", "start analysing", "start analyzing"), "start_analysis", {}),
            (("analyse media", "analyze media", "analyse video", "analyze video", "analyse image", "analyze image"), "analyse_media", {}),
            (("narration", "narrate"), "toggle_narration", {}),
            (("focus track", "focus on track", "focus on the"), "focus_track", {}),
            (("show events", "event timeline", "show the events"), "show_panel", {"panel": "events"}),
            (("show report", "open report", "latest report", "show the report"), "show_panel", {"panel": "report"}),
            (("open panel", "show panel", "visualise", "visualize", "dashboard"), "show_panel", {"panel": "all"}),
        ]
        for cues, name, payload in rules:
            if any(cue in lowered for cue in cues):
                if name == "focus_track":
                    if not match:
                        return None
                    track_id = match.group(1) or match.group(2)
                    return name, {"track_id": int(track_id)}
                return name, dict(payload)
        return None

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

    @classmethod
    def _remember_intent(cls, text: str) -> bool:
        lowered = text.lower()
        if "do you remember" in lowered or "where did i" in lowered:
            return False
        return any(cue in lowered for cue in cls.REMEMBER_CUES)

    @staticmethod
    def _remember_text(text: str) -> str:
        """Extract the fact from a remember request."""
        cleaned = text.strip().rstrip(".")
        lowered = cleaned.lower()
        for marker in ("remember that", "please remember", "remember the", "keep in mind", "make a note that", "note that"):
            index = lowered.find(marker)
            if index >= 0:
                value = cleaned[index + len(marker) :].strip()
                if marker == "remember the" and value:
                    value = "the " + value
                if value:
                    return value
        return cleaned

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

    def _scene_context(self) -> str:
        """Build detector and report context for grounded vision answers."""
        parts: list[str] = []
        try:
            parts.append(self.perception.state_summary())
        except Exception:
            LOGGER.debug("scene state unavailable for context", exc_info=True)
        latest = getattr(self.perception, "latest_report", None)
        if callable(latest):
            try:
                report = latest()
                summary = report.get("summary") if isinstance(report, dict) else getattr(report, "summary", "")
                if summary:
                    parts.append(f"report: {summary}")
            except Exception:
                LOGGER.debug("latest report unavailable for context", exc_info=True)
        return "; ".join(part for part in parts if part) or "no perception context"

    def _explain(self, question: str, context: str, window_s: float | None = None) -> str:
        """Answer a scene or behaviour question with temporal vision or a single view."""
        if self.temporal_vision is not None:
            explain = getattr(self.temporal_vision, "explain", None)
            if callable(explain):
                try:
                    kwargs: dict[str, Any] = {"count": 6}
                    if window_s is not None:
                        kwargs["span_s"] = window_s
                    answer = explain(context, **kwargs)
                    text = str(getattr(answer, "text", answer)).strip()
                    if text:
                        return text
                except Exception:
                    LOGGER.exception("temporal vision failed")
        if self.vision is not None:
            try:
                answer = self.vision.ask(question)
                text = str(getattr(answer, "text", answer)).strip()
                if text:
                    return text
            except Exception:
                LOGGER.exception("vision failed")
        return f"Vision is not available right now. Detector state says: {context}. I cannot describe motion or interaction without the camera."

    def _list_detections(self, label: str | None) -> str:
        """Summarise tracks with label, confidence, and behaviour."""
        try:
            state = self.perception.state()
        except Exception as exc:
            return f"error: scene state unavailable ({exc})"
        tracks = state.get("tracks", []) if isinstance(state, dict) else getattr(state, "tracks", [])
        if label:
            wanted = label.lower()
            tracks = [track for track in tracks if wanted in str(track.get("label", "")).lower()]
        if not tracks:
            suffix = f" for {label}" if label else ""
            return f"no detections{suffix}"
        lines: list[str] = []
        for track in tracks:
            label_text = str(track.get("label", "object"))
            conf = float(track.get("conf", 0.0) or 0.0)
            line = f"track {track.get('track_id')}: {label_text} conf {conf:.2f}"
            if track.get("behaviour"):
                line += f" behaviour {track['behaviour']}"
            if track.get("zone"):
                line += f" zone {track['zone']}"
            lines.append(line)
        return "\n".join(lines)

    def _publish(self, action_type: str, payload: dict[str, Any] | None = None) -> str:
        """Publish one dashboard action if an action bus is attached."""
        if self.actions is None:
            return f"{action_type} requested but the dashboard is not connected"
        self.actions.publish(action_type, payload or {})
        return f"{action_type} sent"

    def _execute_ui(self, name: str, args: BaseModel) -> str:
        """Publish one UI action and return a short confirmation."""
        if name == "show_panel":
            panel = getattr(args, "panel", "all")
            self._publish("show_panel", {"panel": panel})
            return f"opened the {panel} panel"
        if name == "focus_track":
            track_id = int(getattr(args, "track_id", 0))
            self._publish("focus_track", {"track_id": track_id})
            return f"focused track {track_id}"
        if name == "analyse_media":
            path = getattr(args, "path", None)
            self._publish("analyse_media", {"path": path} if path else {})
            return "media analysis started"
        if name == "start_analysis":
            path = getattr(args, "path", None)
            self._publish("start_analysis", {"path": path} if path else {})
            return "analysis started"
        if name == "stop_analysis":
            self._publish("stop_analysis", {})
            return "analysis stopped"
        if name == "toggle_narration":
            enabled = getattr(args, "enabled", None)
            self.narration = (not self.narration) if enabled is None else bool(enabled)
            self._publish("toggle_narration", {"enabled": self.narration})
            return f"narration {'on' if self.narration else 'off'}"
        if name == "open_everything":
            self._publish("open_everything", {})
            return "opened the full dashboard"
        return "no result"

    UI_TOOLS = {
        "show_panel",
        "focus_track",
        "analyse_media",
        "start_analysis",
        "stop_analysis",
        "toggle_narration",
        "open_everything",
    }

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
            if call.name == "explain_scene":
                context = self._scene_context()
                question = args.question or "Explain the current scene, what is present, and what is happening."  # type: ignore[attr-defined]
                return self._explain(question, context)
            if call.name == "explain_behaviour":
                context = self._scene_context()
                window = args.window_s  # type: ignore[attr-defined]
                question = "Explain what the people and animals are doing, including motion, posture, and interactions."
                return self._explain(question, context, window_s=window)
            if call.name == "list_detections":
                return self._list_detections(args.label)  # type: ignore[attr-defined]
            if call.name in self.UI_TOOLS:
                return self._execute_ui(call.name, args)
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
        ui_call = self._ui_action_for(user_text)
        if ui_call is not None:
            name, payload = ui_call
            call = ToolCall(name=name, arguments=payload)
            try:
                result = self._execute(call, self._parse(call))
            except Exception:
                LOGGER.exception("ui guard failed")
                result = "error: ui action failed"
            if result and not result.startswith("error:"):
                return self._finish(result, [call], user_text, speak, 1)
        if self._behaviour_intent(user_text):
            call = ToolCall(name="explain_behaviour", arguments={"window_s": None})
            try:
                result = self._execute(call, self._parse(call))
            except Exception:
                LOGGER.exception("behaviour guard failed")
                result = "error: behaviour unavailable"
            if result and not result.startswith("error:"):
                return self._finish(result, [call], user_text, speak, 1)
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
        if self._remember_intent(user_text):
            call = ToolCall(name="remember", arguments={"text": self._remember_text(user_text)})
            try:
                result = self._execute(call, self._parse(call))
            except Exception:
                result = "error: memory is unavailable"
            if result and not result.startswith("error:"):
                return self._finish(result, [call], user_text, speak, 1)
        messages = build_messages(self.system, self.history, user_text)
        executed: list[ToolCall] = []
        malformed_retried = False
        iterations = 0
        for _ in range(self.max_calls + 3):
            iterations += 1
            remaining = self.max_calls - len(executed)
            specs = tool_specs(include_speak=self.speaker is not None) if remaining > 0 else None
            reply = self.manager.chat("task", messages, tools=specs)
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
                final = self.manager.chat("task", messages)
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
                final = self.manager.chat("task", messages)
                return self._finish(final.text, executed, user_text, speak, iterations)
        final = self.manager.chat("task", messages)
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
    actions: ActionBus | None = None,
    temporal_vision: Any | None = None,
    narration: bool = False,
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
        actions=actions,
        temporal_vision=temporal_vision,
        narration=narration,
    )
