"""Tests for the brain HTTP API."""

from __future__ import annotations

from fastapi.testclient import TestClient

from brain.agent import AgentReply
from brain.api import create_app
from brain.hear import HearingResult
from common.schemas import MemoryHit, Transcript


class FakeAgent:
    def __init__(self):
        self.calls = []
        self.resets = 0

    def handle(self, text, speak=True):
        self.calls.append((text, speak))
        return AgentReply(text="hello", tools=["get_scene_state"], spoken=speak)

    def reset(self):
        self.resets += 1


class FakeBackend:
    def available(self):
        return True


class FakeManager:
    backend = FakeBackend()


class FakePerception:
    def __init__(self, reachable=True):
        self.reachable = reachable

    def state(self, timeout=None):
        if not self.reachable:
            raise RuntimeError("no eyes")
        return {"ts": 1.0, "admin_present": False, "tracks": []}


class FakeMemory:
    def count(self):
        return 3

    def search(self, query, k=5):
        return [MemoryHit(id="m1", text=f"hit for {query}", score=0.9, meta={"k": k})]


class FakeHearing:
    def listen(self, seconds):
        return HearingResult(transcripts=[Transcript(text="what time is it", start=0.0, end=1.0)])


def make_client(reachable=True, hearing=True):
    app = create_app(
        FakeAgent(),
        manager=FakeManager(),
        perception=FakePerception(reachable),
        memory=FakeMemory(),
        hearing=FakeHearing() if hearing else None,
        token="brain-token",
    )
    return TestClient(app), {"Authorization": "Bearer brain-token"}


def test_requires_token():
    client, _ = make_client()
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_health_reports_components():
    client, headers = make_client()
    payload = client.get("/health", headers=headers).json()
    assert payload["status"] == "ok"
    assert payload["ollama"] is True
    assert payload["jetson"] is True
    assert payload["no_eyes"] is False
    assert payload["memory_count"] == 3


def test_health_no_eyes_when_jetson_down():
    client, headers = make_client(reachable=False)
    payload = client.get("/health", headers=headers).json()
    assert payload["status"] == "ok"
    assert payload["jetson"] is False
    assert payload["no_eyes"] is True


def test_chat_endpoint():
    client, headers = make_client()
    response = client.post("/chat", json={"text": "hi", "speak": False}, headers=headers)
    assert response.status_code == 200
    payload = response.json()
    assert payload["reply"] == "hello"
    assert payload["tools"] == ["get_scene_state"]
    assert payload["spoken"] is False


def test_listen_endpoint():
    client, headers = make_client()
    response = client.post("/listen", json={"seconds": 1.0}, headers=headers)
    assert response.status_code == 200
    payload = response.json()
    assert payload["transcripts"][0]["text"] == "what time is it"
    assert payload["reply"] == "hello"


def test_listen_unavailable():
    client, headers = make_client(hearing=False)
    response = client.post("/listen", json={"seconds": 1.0}, headers=headers)
    assert response.status_code == 503


def test_memory_search_endpoint():
    client, headers = make_client()
    response = client.get("/memory/search?q=keys&k=3", headers=headers)
    assert response.status_code == 200
    payload = response.json()
    assert payload["hits"][0]["text"] == "hit for keys"
    assert payload["hits"][0]["meta"]["k"] == 3


def test_chat_reset_endpoint():
    client, headers = make_client()
    response = client.post("/chat/reset", headers=headers)
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
