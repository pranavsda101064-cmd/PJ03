"""Local AirLLM deep vision service for Qwen3-VL."""

from __future__ import annotations

import base64
import gc
import json
import struct
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

from brain.llm import vram_snapshot
from common.config import AirLLMConfig, load_airllm


class AirLLMEngine:
    """Lazy AirLLM Qwen3-VL engine with VRAM coordination."""

    def __init__(self, cfg: AirLLMConfig) -> None:
        self.cfg = cfg
        self._model: Any = None
        self._processor: Any = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @staticmethod
    def _shard_complete(path: Path) -> bool:
        """Validate the safetensors header and required payload length."""
        try:
            size = path.stat().st_size
            if size < 16:
                return False
            with path.open("rb") as handle:
                raw = handle.read(8)
                if len(raw) != 8:
                    return False
                header_size = struct.unpack("<Q", raw)[0]
                if header_size <= 0 or header_size > 100_000_000:
                    return False
                header = json.loads(handle.read(header_size).decode("utf-8"))
            ends = []
            for value in header.values():
                if not isinstance(value, dict):
                    continue
                offsets = value.get("data_offsets")
                if isinstance(offsets, list) and len(offsets) >= 2:
                    ends.append(int(offsets[1]))
            if not ends:
                return False
            return size >= 8 + header_size + max(ends)
        except Exception:
            return False

    @classmethod
    def _incomplete_shards(cls, model_path: Path) -> list[str]:
        """Return shard names whose payload is missing or shorter than declared."""
        index_path = model_path / "model.safetensors.index.json"
        if not index_path.is_file():
            return ["model.safetensors.index.json"]
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            shards = sorted(set(index.get("weight_map", {}).values()))
        except Exception:
            return ["model.safetensors.index.json"]
        if not shards:
            return ["model.safetensors.index.json"]
        return [shard for shard in shards if not cls._shard_complete(model_path / shard)]

    def weights_ready(self) -> bool:
        """Return True only when every safetensors shard is complete."""
        return not self._incomplete_shards(Path(self.cfg.model_path))

    def _unload_ollama(self) -> None:
        try:
            with httpx.Client(timeout=15.0) as client:
                models = client.get(self.cfg.ollama_host + "/api/ps").json().get("models", [])
                for model in models:
                    name = model.get("name") or model.get("model")
                    if name:
                        client.post(
                            self.cfg.ollama_host + "/api/chat",
                            json={"model": name, "messages": [], "keep_alive": 0},
                        )
        except Exception:
            pass

    def _unload_model(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    def _load(self) -> None:
        model_path = Path(self.cfg.model_path)
        if not model_path.is_dir():
            raise FileNotFoundError(f"model path not found: {model_path}")
        incomplete = self._incomplete_shards(model_path)
        if incomplete:
            raise FileNotFoundError(
                "AirLLM weights incomplete, finish the model download first: "
                + ", ".join(incomplete)
            )
        from brain.airllm_qwen3vl import AirLLMQwen3VL

        self._model = AirLLMQwen3VL(
            str(model_path),
            max_seq_len=self.cfg.max_seq_len,
            layer_shards_saving_path=self.cfg.shards_path,
            compression=self.cfg.compression,
            load_resident=True,
            clean_memory_per_layer=self.cfg.clean_memory_per_layer,
        )
        from transformers import AutoProcessor

        self._processor = AutoProcessor.from_pretrained(str(model_path))

    def analyze(self, image_bytes: bytes, question: str) -> dict[str, Any]:
        """Run one deep vision question, unloading Ollama first."""
        with self._lock:
            if self._model is None:
                incomplete = self._incomplete_shards(Path(self.cfg.model_path))
                if incomplete:
                    raise FileNotFoundError(
                        "AirLLM weights incomplete, finish the model download first: "
                        + ", ".join(incomplete)
                    )
            if self.cfg.unload_ollama:
                self._unload_ollama()
            load_seconds = 0.0
            if self._model is None:
                started = time.perf_counter()
                self._load()
                load_seconds = time.perf_counter() - started
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
            longest = max(image.size)
            if longest > self.cfg.max_image_side:
                scale = self.cfg.max_image_side / longest
                image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))))
            inputs_dir = Path(self.cfg.shards_path) / "inputs"
            inputs_dir.mkdir(parents=True, exist_ok=True)
            image_path = inputs_dir / f"input_{int(time.time() * 1000)}.jpg"
            image.save(image_path, quality=90)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(image_path)},
                        {"type": "text", "text": question},
                    ],
                }
            ]
            processor = self._processor
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            device = self._model.device
            inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
            prompt_tokens = int(inputs["input_ids"].shape[-1])
            peak = {"used_mb": 0}
            stop = threading.Event()

            def sample() -> None:
                while not stop.is_set():
                    used = vram_snapshot().get("used_mb")
                    if used:
                        peak["used_mb"] = max(peak["used_mb"], int(used))
                    time.sleep(0.5)

            sampler = threading.Thread(target=sample, daemon=True)
            sampler.start()
            started = time.perf_counter()
            try:
                output = self._model.generate(**inputs, max_new_tokens=self.cfg.max_new_tokens)
                generate_seconds = time.perf_counter() - started
            finally:
                stop.set()
                sampler.join(timeout=2.0)
                try:
                    image_path.unlink()
                except OSError:
                    pass
                if self.cfg.unload_after:
                    self._unload_model()
            new_tokens = output[0][inputs["input_ids"].shape[-1] :]
            text = processor.decode(new_tokens, skip_special_tokens=True).strip()
            return {
                "text": text,
                "load_seconds": round(load_seconds, 2),
                "generate_seconds": round(generate_seconds, 2),
                "new_tokens": int(len(new_tokens)),
                "prompt_tokens": prompt_tokens,
                "seconds_per_token": round(generate_seconds / max(len(new_tokens), 1), 2),
                "peak_vram_mb": peak["used_mb"] or None,
                "model": self.cfg.model,
            }


class AnalyzeBody(BaseModel):
    question: str
    image_base64: str


def create_app(engine: Any) -> FastAPI:
    """Build the AirLLM service API around an engine."""
    app = FastAPI(title="PJ03 AirLLM deep vision")

    @app.get("/health")
    def health() -> dict[str, Any]:
        ready = bool(getattr(engine, "weights_ready", lambda: False)())
        return {
            "status": "ok",
            "model_loaded": bool(getattr(engine, "loaded", False)),
            "weights_ready": ready,
        }

    @app.post("/analyze")
    def analyze(body: AnalyzeBody) -> dict[str, Any]:
        try:
            image = base64.b64decode(body.image_base64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="invalid image") from exc
        try:
            return engine.analyze(image, body.question)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"deep vision failed: {exc}") from exc

    return app


def main() -> int:
    """Run the AirLLM deep vision service."""
    cfg = load_airllm()
    engine = AirLLMEngine(cfg)
    app = create_app(engine)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
