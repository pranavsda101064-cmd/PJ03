"""Language model backend and single GPU model manager."""

from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Literal

import httpx

from common.config import LLMConfig
from common.interfaces import LLMBackend
from common.schemas import LLMReply, ToolCall

LOGGER = logging.getLogger(__name__)

ModelKind = Literal["text", "vision"]


def vram_snapshot() -> dict[str, int | None]:
    """Return used and total GPU memory in MB, or None values if unavailable."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"used_mb": None, "total_mb": None}
        first = proc.stdout.strip().splitlines()[0]
        used, total = (part.strip() for part in first.split(",")[:2])
        return {"used_mb": int(float(used)), "total_mb": int(float(total))}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"used_mb": None, "total_mb": None}


class OllamaBackend(LLMBackend):
    """Ollama HTTP backend with tools, images, and explicit unload."""

    def __init__(self, cfg: LLMConfig, client: httpx.Client | None = None) -> None:
        self.cfg = cfg
        self._client = client if client is not None else httpx.Client(base_url=cfg.host, timeout=cfg.timeout_s)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
    ) -> LLMReply:
        """Run one non-streaming chat completion."""
        target = model or self.cfg.text_model
        payload: dict[str, Any] = {
            "model": target,
            "messages": messages,
            "stream": False,
            "keep_alive": self.cfg.keep_alive,
            "options": {
                "num_predict": self.cfg.max_tokens,
                "temperature": self.cfg.temperature,
                "num_ctx": self.cfg.num_ctx,
            },
        }
        if tools:
            payload["tools"] = tools
        response = self._client.post("/api/chat", json=payload)
        response.raise_for_status()
        message = response.json().get("message", {})
        tool_calls: list[ToolCall] = []
        for call in message.get("tool_calls") or []:
            function = call.get("function", {}) if isinstance(call, dict) else {}
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {"raw": arguments}
            tool_calls.append(ToolCall(name=str(function.get("name", "")), arguments=arguments or {}))
        return LLMReply(text=str(message.get("content", "") or ""), tool_calls=tool_calls, model=target)

    def unload(self, model: str) -> None:
        """Ask Ollama to unload a model."""
        try:
            self._client.post("/api/chat", json={"model": model, "messages": [], "keep_alive": 0})
        except Exception:
            LOGGER.exception("failed to unload %s", model)

    def loaded(self) -> list[str]:
        """Return names of models currently resident in Ollama."""
        try:
            response = self._client.get("/api/ps")
            response.raise_for_status()
            return [item.get("name", "") for item in response.json().get("models", [])]
        except Exception:
            return []

    def available(self) -> bool:
        """Whether the Ollama server answers."""
        try:
            return self._client.get("/api/tags", timeout=1.0).status_code == 200
        except Exception:
            return False

    def close(self) -> None:
        self._client.close()


class ModelManager:
    """Keeps only one GPU model resident and swaps text and vision models."""

    def __init__(self, cfg: LLMConfig, backend: LLMBackend | None = None) -> None:
        self.cfg = cfg
        self.backend = backend if backend is not None else OllamaBackend(cfg)
        self._lock = threading.Lock()
        self._current: str | None = None
        self.switches: list[dict[str, Any]] = []

    def model_for(self, kind: ModelKind) -> str:
        """Return the configured model name for a kind."""
        return self.cfg.vision_model if kind == "vision" else self.cfg.text_model

    def acquire(self, kind: ModelKind) -> str:
        """Make the requested model the only resident GPU model."""
        target = self.model_for(kind)
        with self._lock:
            if self._current == target:
                return target
            before = vram_snapshot()
            started = time.perf_counter()
            unloaded = None
            if self._current is not None and self._current != target:
                unloaded = self._current
                self.backend.unload(self._current)
            unload_seconds = time.perf_counter() - started
            after = vram_snapshot()
            self._current = target
            self.switches.append(
                {
                    "target": target,
                    "unloaded": unloaded,
                    "unload_s": round(unload_seconds, 3),
                    "vram_before": before,
                    "vram_after": after,
                }
            )
            LOGGER.info(
                "acquire %s target=%s unloaded=%s unload_s=%.3f vram_before=%s vram_after=%s",
                kind,
                target,
                unloaded,
                unload_seconds,
                before,
                after,
            )
            return target

    def chat(
        self,
        kind: ModelKind,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMReply:
        """Acquire the right model, run one chat, and record VRAM."""
        target = self.acquire(kind)
        before = vram_snapshot()
        started = time.perf_counter()
        reply = self.backend.chat(messages, tools=tools, model=target)
        elapsed = time.perf_counter() - started
        after = vram_snapshot()
        budget_mb = int(self.cfg.vram_budget_gb * 1024)
        if after["used_mb"] is not None and after["used_mb"] > budget_mb:
            LOGGER.warning("VRAM used %s MB exceeds budget %s MB", after["used_mb"], budget_mb)
        LOGGER.info(
            "chat %s model=%s seconds=%.3f vram_before=%s vram_after=%s",
            kind,
            target,
            elapsed,
            before,
            after,
        )
        if self.cfg.keep_alive == 0:
            with self._lock:
                self._current = None
        return reply

    def unload_all(self) -> None:
        """Unload both configured models."""
        with self._lock:
            for model in {self.cfg.text_model, self.cfg.vision_model}:
                self.backend.unload(model)
            self._current = None

    def close(self) -> None:
        close = getattr(self.backend, "close", None)
        if close is not None:
            close()


def load_system_prompt(path: str | Path | None = None) -> str:
    """Load the system prompt from disk."""
    target = Path(path or "brain/prompts/system.md")
    if not target.is_file():
        return ""
    return target.read_text(encoding="utf-8").strip()


def build_messages(system: str, history: list[dict[str, Any]], user: str) -> list[dict[str, Any]]:
    """Compose a message list with a system prompt and history."""
    messages: list[dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.extend(history)
    messages.append({"role": "user", "content": user})
    return messages


def create_model_manager(cfg: LLMConfig) -> ModelManager:
    """Build a ModelManager with the configured backend."""
    return ModelManager(cfg)
