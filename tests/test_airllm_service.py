"""Tests for the AirLLM deep vision service."""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path

from fastapi.testclient import TestClient

from brain.airllm_service import AirLLMEngine, create_app
from common.config import AirLLMConfig


class FakeEngine:
    loaded = False

    def analyze(self, image: bytes, question: str) -> dict:
        assert image == b"image-bytes"
        assert question
        return {
            "text": "A herd of elephants.",
            "load_seconds": 1.5,
            "generate_seconds": 2.5,
            "new_tokens": 6,
            "peak_vram_mb": 3000,
        }


def test_health_and_analyze():
    client = TestClient(create_app(FakeEngine()))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["model_loaded"] is False
    payload = {
        "question": "What is in the image?",
        "image_base64": base64.b64encode(b"image-bytes").decode("ascii"),
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 200
    assert response.json()["text"] == "A herd of elephants."


def test_invalid_image_is_rejected():
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/analyze", json={"question": "What?", "image_base64": "!!!!"})
    assert response.status_code == 400

def _write_shard(path: Path, payload: bytes, declared: int, truncate: bool = False) -> None:
    header = {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, declared]}}
    raw = json.dumps(header).encode("utf-8")
    body = struct.pack("<Q", len(raw)) + raw + payload
    if truncate:
        body = body[:-declared]
    path.write_bytes(body)


def test_shard_complete_uses_data_offsets(tmp_path: Path):
    shard = tmp_path / "model-00001-of-00001.safetensors"
    _write_shard(shard, b"\0" * 4, 4)
    assert AirLLMEngine._shard_complete(shard) is True
    _write_shard(shard, b"", 4, truncate=True)
    assert AirLLMEngine._shard_complete(shard) is False


def test_weights_ready_reports_incomplete_shard(tmp_path: Path):
    shard = tmp_path / "model-00001-of-00001.safetensors"
    _write_shard(shard, b"", 4, truncate=True)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": shard.name}}), encoding="utf-8"
    )
    engine = AirLLMEngine(AirLLMConfig(model_path=str(tmp_path)))
    assert engine.weights_ready() is False
    assert engine._incomplete_shards(tmp_path) == [shard.name]


def test_analyze_refuses_incomplete_weights(tmp_path: Path):
    shard = tmp_path / "model-00001-of-00001.safetensors"
    _write_shard(shard, b"", 4, truncate=True)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": shard.name}}), encoding="utf-8"
    )
    engine = AirLLMEngine(AirLLMConfig(model_path=str(tmp_path), unload_ollama=False))
    client = TestClient(create_app(engine))
    payload = {
        "question": "What is in the image?",
        "image_base64": base64.b64encode(b"image-bytes").decode("ascii"),
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 503
    assert "incomplete" in response.json()["detail"]
