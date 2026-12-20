"""Tests for the laptop voice node and its remote brain client."""

from __future__ import annotations

import io

import httpx
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from brain.hear import HearingResult
from brain.voice_node import create_voice_app
from common.schemas import Transcript


class FakeHearing:
    def __init__(self):
        self.paths = []

    def process_file(self, path):
        self.paths.append(str(path))
        return HearingResult(transcripts=[Transcript(text="who is at the door", start=0.0, end=1.0)])


class FakeSpeaker:
    def synthesize_wav(self, text):
        buffer = io.BytesIO()
        sf.write(buffer, np.zeros(1600, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
        return buffer.getvalue()


def wav_bytes():
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(1600, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def make_client():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        seen["body"] = request.content
        return httpx.Response(200, json={"reply": "the owner is here", "tools": ["get_scene_state"]})

    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport, base_url="http://brain")
    app = create_voice_app(
        FakeHearing(),
        FakeSpeaker(),
        brain_url="http://brain",
        token="voice-token",
        client=http,
    )
    return TestClient(app), {"Authorization": "Bearer voice-token"}, seen


def test_health_reports_brain():
    client, headers, _ = make_client()
    response = client.get("/health", headers=headers)
    assert response.status_code == 200
    assert response.json()["brain"] is True


def test_voice_transcribes_calls_brain_and_returns_audio():
    client, headers, seen = make_client()
    response = client.post(
        "/voice",
        files={"file": ("clip.wav", wav_bytes(), "audio/wav")},
        data={"speak": "true"},
        headers=headers,
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["transcript"] == "who is at the door"
    assert payload["reply"] == "the owner is here"
    assert payload["audio_base64"]
    assert b"who is at the door" in seen["body"]
