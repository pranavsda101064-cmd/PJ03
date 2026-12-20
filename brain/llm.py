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

ModelKind = Literal["text", "vision", "task", "deep"]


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
        options: dict[str, Any] | None = None,
        keep_alive: int | None = None,
    ) -> LLMReply:
        """Run one non-streaming chat completion, merging extra options."""
        target = model or self.cfg.text_model
        payload_options: dict[str, Any] = {
            "num_predict": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            "num_ctx": self.cfg.num_ctx,
        }
        if options:
            payload_options.update(options)
        payload: dict[str, Any] = {
            "model": target,
            "messages": messages,
            "stream": False,
            "keep_alive": self.cfg.keep_alive if keep_alive is None else keep_alive,
            "options": payload_options,
        }
        if tools:
            payload["tools"] = tools
        response = self._client.post("/api/chat", json=payload)
        if response.status_code >= 400:
            LOGGER.error("ollama chat failed status=%s body=%s", response.status_code, response.text[:500])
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


class LlamaCppBackend(LLMBackend):
    """OpenAI-compatible llama.cpp server backend with optional token streaming."""

    def __init__(self, cfg: LLMConfig, client: httpx.Client | None = None) -> None:
        self.cfg = cfg
        self._client = client if client is not None else httpx.Client(base_url=cfg.llama_cpp_host, timeout=cfg.timeout_s)

    @staticmethod
    def _tool_calls(message: dict[str, Any]) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for call in message.get("tool_calls") or []:
            function = call.get("function", {}) if isinstance(call, dict) else {}
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {"raw": arguments}
            calls.append(ToolCall(name=str(function.get("name", "")), arguments=arguments or {}))
        return calls

    def _payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        options: dict[str, Any] | None,
        stream: bool,
    ) -> dict[str, Any]:
        merged = dict(options or {})
        payload: dict[str, Any] = {
            "model": model or self.cfg.text_model,
            "messages": messages,
            "stream": stream,
            "max_tokens": int(merged.get("num_predict", self.cfg.max_tokens)),
            "temperature": float(merged.get("temperature", self.cfg.temperature)),
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        return payload

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: int | None = None,
    ) -> LLMReply:
        """Run one chat completion through the llama.cpp OpenAI API."""
        target = model or self.cfg.text_model
        payload = self._payload(messages, tools, target, options, stream=False)
        response = self._client.post("/v1/chat/completions", json=payload)
        if response.status_code >= 400:
            LOGGER.error("llama.cpp chat failed status=%s body=%s", response.status_code, response.text[:500])
        response.raise_for_status()
        data = response.json()
        message = (data.get("choices") or [{}])[0].get("message", {})
        return LLMReply(
            text=str(message.get("content", "") or ""),
            tool_calls=self._tool_calls(message),
            model=target,
        )

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        options: dict[str, Any] | None = None,
    ):
        """Yield text deltas from a streaming chat completion."""
        target = model or self.cfg.text_model
        payload = self._payload(messages, tools, target, options, stream=True)
        with self._client.stream("POST", "/v1/chat/completions", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                chunk = line[6:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    data = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                delta = (data.get("choices") or [{}])[0].get("delta", {})
                text = delta.get("content")
                if text:
                    yield str(text)

    def unload(self, model: str) -> None:
        """llama.cpp keeps the model loaded in its own process."""
        return None

    def loaded(self) -> list[str]:
        """Return model ids advertised by the llama.cpp server."""
        try:
            response = self._client.get("/v1/models")
            response.raise_for_status()
            return [item.get("id", "") for item in response.json().get("data", [])]
        except Exception:
            return []

    def available(self) -> bool:
        """Whether the llama.cpp server answers."""
        for path in ("/health", "/v1/models"):
            try:
                if self._client.get(path, timeout=1.0).status_code == 200:
                    return True
            except Exception:
                continue
        return False

    def close(self) -> None:
        self._client.close()


def build_backend(cfg: LLMConfig) -> LLMBackend:
    """Create the configured LLM backend without hardwiring Ollama."""
    if cfg.backend in {"llama.cpp", "llamacpp", "llama_cpp"}:
        return LlamaCppBackend(cfg)
    return OllamaBackend(cfg)


class ModelManager:
    """Keeps one GPU model resident and runs task models on CPU when configured.

    Text and vision models share the GPU and swap under a lock. A task model with
    num_gpu equal to zero runs on CPU, coexists with the resident GPU model, and
    never forces a GPU unload.
    """

    def __init__(self, cfg: LLMConfig, backend: LLMBackend | None = None) -> None:
        self.cfg = cfg
        self.backend = backend if backend is not None else build_backend(cfg)
        self._lock = threading.Lock()
        self._current_gpu: str | None = None
        self._current_cpu: str | None = None
        self.switches: list[dict[str, Any]] = []

    @property
    def _current(self) -> str | None:
        """Return the resident GPU model for backward compatibility."""
        return self._current_gpu

    @_current.setter
    def _current(self, value: str | None) -> None:
        self._current_gpu = value

    def model_for(self, kind: ModelKind) -> str:
        """Return the configured model name for a kind."""
        if kind == "vision":
            return self.cfg.vision_model
        if kind == "deep":
            return self.cfg.deep_vision_model
        if kind == "task":
            return self.cfg.task_model
        return self.cfg.text_model

    def _is_cpu_kind(self, kind: ModelKind) -> bool:
        """Whether this kind runs on CPU because its GPU layer count is zero."""
        return kind == "task" and self.cfg.task_num_gpu == 0

    def _coexists(self, kind: ModelKind) -> bool:
        """Whether a CPU task model may stay resident beside the vision model."""
        return self._is_cpu_kind(kind) and self.cfg.task_coexist_with_vision

    def _keep_alive_for(self, kind: ModelKind) -> int:
        """Return the keep_alive value for one model role."""
        if kind == "vision":
            return self.cfg.vision_keep_alive
        if kind == "deep":
            return self.cfg.deep_vision_keep_alive
        if kind == "task":
            return self.cfg.task_keep_alive
        return self.cfg.keep_alive

    def _options_for(self, kind: ModelKind) -> dict[str, Any]:
        """Build Ollama options for one model kind, omitting unset GPU counts."""
        options: dict[str, Any] = {"temperature": self.cfg.temperature}
        if kind == "vision":
            options["num_predict"] = self.cfg.vision_max_tokens
            options["num_ctx"] = self.cfg.vision_num_ctx
            options["temperature"] = self.cfg.vision_temperature
            num_gpu = self.cfg.vision_num_gpu
        elif kind == "deep":
            options["num_predict"] = self.cfg.deep_vision_max_tokens
            options["num_ctx"] = self.cfg.deep_vision_num_ctx
            options["temperature"] = self.cfg.vision_temperature
            num_gpu = self.cfg.deep_vision_num_gpu
        elif kind == "task":
            options["num_predict"] = self.cfg.task_max_tokens
            options["num_ctx"] = self.cfg.num_ctx
            num_gpu = self.cfg.task_num_gpu
        else:
            options["num_predict"] = self.cfg.max_tokens
            options["num_ctx"] = self.cfg.num_ctx
            num_gpu = self.cfg.text_num_gpu
        if num_gpu is not None:
            options["num_gpu"] = num_gpu
        return options

    def _unload_model(self, model: str, timeout_s: float = 3.0) -> None:
        """Unload a model and wait briefly for the backend to release it."""
        try:
            self.backend.unload(model)
        except Exception:
            LOGGER.warning("model unload failed model=%s", model, exc_info=True)
            return
        loaded = getattr(self.backend, "loaded", None)
        if not callable(loaded):
            return
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                names = loaded()
            except Exception:
                return
            if not any(name == model or name.split(":")[0] == model.split(":")[0] for name in names):
                return
            time.sleep(0.1)

    def acquire(self, kind: ModelKind) -> str:
        """Make the requested model resident without disturbing CPU task work."""
        target = self.model_for(kind)
        with self._lock:
            if self._is_cpu_kind(kind):
                if self._current_cpu == target:
                    return target
                before = vram_snapshot()
                started = time.perf_counter()
                unloaded = None
                if self._current_cpu is not None and self._current_cpu != target:
                    unloaded = self._current_cpu
                    self._unload_model(self._current_cpu)
                if not self.cfg.task_coexist_with_vision and self._current_gpu is not None:
                    unloaded = self._current_gpu
                    self._unload_model(self._current_gpu)
                    self._current_gpu = None
                self._current_cpu = target
                load_seconds = time.perf_counter() - started
                after = vram_snapshot()
                self.switches.append(
                    {
                        "target": target,
                        "cpu": True,
                        "unloaded": unloaded,
                        "load_s": round(load_seconds, 3),
                        "vram_before": before,
                        "vram_after": after,
                    }
                )
                LOGGER.info(
                    "acquire %s target=%s cpu=True unloaded=%s vram_before=%s vram_after=%s",
                    kind,
                    target,
                    unloaded,
                    before,
                    after,
                )
                return target
            if self._current_gpu == target:
                return target
            before = vram_snapshot()
            started = time.perf_counter()
            unloaded = None
            if not self.cfg.task_coexist_with_vision and self._current_cpu is not None:
                unloaded = self._current_cpu
                self._unload_model(self._current_cpu)
                self._current_cpu = None
            if self._current_gpu is not None and self._current_gpu != target:
                unloaded = self._current_gpu
                self._unload_model(self._current_gpu)
            unload_seconds = time.perf_counter() - started
            after = vram_snapshot()
            self._current_gpu = target
            self.switches.append(
                {
                    "target": target,
                    "cpu": False,
                    "unloaded": unloaded,
                    "unload_s": round(unload_seconds, 3),
                    "vram_before": before,
                    "vram_after": after,
                }
            )
            LOGGER.info(
                "acquire %s target=%s cpu=False unloaded=%s unload_s=%.3f vram_before=%s vram_after=%s",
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
        options: dict[str, Any] | None = None,
    ) -> LLMReply:
        """Acquire the right model, run one chat, and record VRAM."""
        target = self.acquire(kind)
        before = vram_snapshot()
        started = time.perf_counter()
        merged = self._options_for(kind)
        if options:
            merged.update(options)
        keep_alive = self._keep_alive_for(kind)
        reply = self.backend.chat(
            messages,
            tools=tools,
            model=target,
            options=merged,
            keep_alive=keep_alive,
        )
        elapsed = time.perf_counter() - started
        after = vram_snapshot()
        budget_mb = int(self.cfg.vram_budget_gb * 1024)
        if after["used_mb"] is not None and after["used_mb"] > budget_mb:
            LOGGER.warning("VRAM used %s MB exceeds budget %s MB", after["used_mb"], budget_mb)
        LOGGER.info(
            "chat %s model=%s cpu=%s seconds=%.3f vram_before=%s vram_after=%s",
            kind,
            target,
            self._is_cpu_kind(kind),
            elapsed,
            before,
            after,
        )
        if keep_alive == 0:
            with self._lock:
                if kind == "task":
                    self._current_cpu = None
                else:
                    self._current_gpu = None
        return reply

    def unload_all(self) -> None:
        """Unload all configured models and clear GPU and CPU residency."""
        with self._lock:
            for model in {
                self.cfg.text_model,
                self.cfg.vision_model,
                self.cfg.deep_vision_model,
                self.cfg.task_model,
            }:
                self._unload_model(model)
            self._current_gpu = None
            self._current_cpu = None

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
