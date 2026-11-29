"""Tests for browser voice input and the UI action bus endpoint."""

from __future__ import annotations

import base64
import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from brain.agent import AgentReply
from brain.api import create_app
from brain.hear import HearingResult
from brain.ui_actions import ActionBus
from common.schemas import Transcript


class FakeAgent:
    def __init__(self):
        self.calls = []

    def handle(self, text, speak=True):
        self.calls.append((text, speak))
        return AgentReply(text="the answer", tools=["get_scene_state"], spoken=speak)

    def reset(self):
        return None


class FakeHearing:
    def __init__(self, transcripts=None):
        self.transcripts = transcripts or []
        self.paths = []

    def process_file(self, path):
        self.paths.append(str(path))
        if not self.transcripts:
            return HearingResult()
        return HearingResult(transcripts=[Transcript(text=item, start=0.0, end=1.0) for item in self.transcripts])


class FakeSpeaker:
    def __init__(self):
        self.texts = []

    def synthesize_wav(self, text):
        self.texts.append(text)
        buffer = io.BytesIO()
        sf.write(buffer, np.zeros(1600, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
        return buffer.getvalue()


def wav_bytes(seconds=0.1, rate=16000):
    """Build a tiny valid WAV clip for upload."""
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(seconds * rate), dtype=np.float32), rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def make_client(transcripts=None, hearing=True, speaker=True):
    actions = ActionBus()
    fake_hearing = FakeHearing(transcripts) if hearing else None
    fake_speaker = FakeSpeaker() if speaker else None
    app = create_app(
        FakeAgent(),
        hearing=fake_hearing,
        token="brain-token",
        actions=actions,
        speaker=fake_speaker,
    )
    return TestClient(app), {"Authorization": "Bearer brain-token"}, actions, fake_hearing, fake_speaker


def test_ui_pending_drains_actions():
    client, headers, actions, _, _ = make_client()
    actions.publish("open_view", {"source": "camera"})
    actions.publish("highlight_zone", {"name": "door"})
    first = client.get("/ui/pending", headers=headers)
    assert first.status_code == 200
    payload = first.json()["actions"]
    assert [item["type"] for item in payload] == ["open_view", "highlight_zone"]
    assert payload[0]["payload"] == {"source": "camera"}
    second = client.get("/ui/pending", headers=headers)
    assert second.json()["actions"] == []


def test_ui_pending_requires_token():
    client, _, _, _, _ = make_client()
    assert client.get("/ui/pending").status_code == 401


def test_voice_returns_transcript_reply_and_audio():
    client, headers, _, hearing, speaker = make_client(transcripts=["what is on my desk"])
    response = client.post(
        "/voice",
        files={"file": ("clip.wav", wav_bytes(), "audio/wav")},
        data={"speak": "true"},
        headers=headers,
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["transcript"] == "what is on my desk"
    assert payload["reply"] == "the answer"
    assert payload["tools"] == ["get_scene_state"]
    assert payload["audio_mime"] == "audio/wav"
    audio = base64.b64decode(payload["audio_base64"])
    assert audio.startswith(b"RIFF")
    samples, rate = sf.read(io.BytesIO(audio), dtype="float32")
    assert rate == 16000
    assert samples.size > 0
    assert speaker.texts == ["the answer"]
    assert hearing.paths


def test_voice_without_text_returns_empty():
    client, headers, _, _, speaker = make_client(transcripts=[])
    response = client.post(
        "/voice",
        files={"file": ("clip.wav", wav_bytes(), "audio/wav")},
        data={"speak": "true"},
        headers=headers,
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["transcript"] == ""
    assert payload["reply"] is None
    assert payload["audio_base64"] is None
    assert speaker.texts == []


def test_voice_speak_false_skips_audio():
    client, headers, _, _, speaker = make_client(transcripts=["hello"])
    response = client.post(
        "/voice",
        files={"file": ("clip.wav", wav_bytes(), "audio/wav")},
        data={"speak": "false"},
        headers=headers,
    )
    assert response.status_code == 200
    assert response.json()["reply"] == "the answer"
    assert response.json()["audio_base64"] is None
    assert speaker.texts == []


def test_voice_without_hearing_is_unavailable():
    client, headers, _, _, _ = make_client(hearing=False)
    response = client.post(
        "/voice",
        files={"file": ("clip.wav", wav_bytes(), "audio/wav")},
        headers=headers,
    )
    assert response.status_code == 503
