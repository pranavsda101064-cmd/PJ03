"""Tests for the AirLLM deep vision service."""

from __future__ import annotations

import base64

from fastapi.testclient import TestClient

from brain.airllm_service import create_app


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
