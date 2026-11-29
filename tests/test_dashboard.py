"""Tests for the Streamlit dashboard helpers and app render."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import httpx
import numpy as np

from dashboard import app as dash

ROOT = Path(__file__).resolve().parent.parent


def test_load_benchmarks_real_file():
    data = dash.load_benchmarks()
    assert data is not None
    assert "perception" in data
    assert "brain" in data


def test_load_benchmarks_missing(tmp_path):
    assert dash.load_benchmarks(tmp_path / "missing.json") is None


def test_fetch_json_ok_and_error():
    def ok(request):
        return httpx.Response(200, json={"ok": True})

    client = httpx.Client(transport=httpx.MockTransport(ok))
    data, error = dash.fetch_json("http://test/health", client=client)
    assert data == {"ok": True}
    assert error is None

    def bad(request):
        return httpx.Response(500, json={"detail": "boom"})

    client = httpx.Client(transport=httpx.MockTransport(bad))
    data, error = dash.fetch_json("http://test/health", client=client)
    assert data is None
    assert error


def test_fetch_bytes():
    def handler(request):
        return httpx.Response(200, content=b"\xff\xd8image")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert dash.fetch_bytes("http://test/snapshot", client=client) == b"\xff\xd8image"


def test_search_memory_builds_query():
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json={"hits": [{"id": "1", "text": "keys in bag", "score": 0.9, "meta": {}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    hits, error = dash.search_memory("http://brain", "token", "my keys", 3, client=client)
    assert error is None
    assert hits[0]["text"] == "keys in bag"
    assert seen["path"] == "/memory/search"
    assert seen["params"] == {"q": "my keys", "k": "3"}


def test_format_event_rows_and_time():
    rows = dash.format_event_rows(
        [
            {
                "ts": 0.0,
                "type": "person_enter",
                "label": "person",
                "zone": "door",
                "track_id": 1,
                "evidence_path": "data/evidence/a.jpg",
            }
        ]
    )
    assert rows[0]["type"] == "person_enter"
    assert rows[0]["evidence"] == "a.jpg"
    assert dash.local_time(0.0)


def test_track_and_zone_rows():
    state = {
        "tracks": [{"track_id": 1, "label": "person", "conf": 0.91, "zone": "door", "age_frames": 5}],
        "zones": {"door": {"count": 1, "labels": ["person"]}},
    }
    assert dash.track_rows(state)[0]["id"] == 1
    assert dash.zone_rows(state)[0]["zone"] == "door"


def test_format_benchmark_metrics():
    metrics = dash.format_benchmark_metrics(dash.load_benchmarks())
    for key in ("detect_fps", "ttft_s", "stt_rtf", "vram_text_mb"):
        assert key in metrics
    assert metrics["detect_fps"] is not None


def test_save_upload_and_image_video(tmp_path):
    image = np.zeros((32, 48, 3), dtype=np.uint8)
    image[:, :] = (10, 20, 30)
    source = tmp_path / "pic.jpg"
    cv2.imwrite(str(source), image)
    saved = dash.save_upload("../evil.jpg", source.read_bytes(), tmp_path)
    assert saved.parent == tmp_path
    assert saved.name.endswith("evil.jpg")
    video = dash.image_to_video(saved)
    assert video.suffix == ".mp4"
    assert video.is_file()
    capture = cv2.VideoCapture(str(video))
    ok, frame = capture.read()
    capture.release()
    assert ok and frame is not None


def test_prepare_media_video_passthrough(tmp_path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video-bytes")
    output = dash.prepare_media("clip.mp4", source.read_bytes(), tmp_path)
    assert output.suffix == ".mp4"
    assert output.read_bytes() == b"video-bytes"


def test_set_source_helper():
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"source": {"type": "file"}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source, error = dash.set_source("http://perception", "token", {"type": "file", "path": "x"}, client=client)
    assert error is None
    assert source["type"] == "file"
    assert seen["path"] == "/source"
    assert seen["body"]["path"] == "x"


def test_post_chat_helper():
    def handler(request):
        payload = json.loads(request.content)
        assert payload["text"] == "hello"
        return httpx.Response(200, json={"reply": "hi", "tools": ["get_scene_state"], "spoken": False})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    reply, error = dash.post_chat("http://brain", "token", "hello", False, client=client)
    assert error is None
    assert reply["reply"] == "hi"
    assert reply["tools"] == ["get_scene_state"]


def test_app_renders_offline():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    assert len(app.title) >= 1


def test_static_command_center_assets():
    static = ROOT / "dashboard" / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    assert "PJ03" in html
    for panel in ("live", "analyze", "report", "events", "memory", "benchmarks"):
        assert 'data-panel="' + panel + '"' in html
    assert "open-everything" in html
    assert "voice-button" in html
    assert "deep-button" in html
    assert "chip-airllm" in html
    assert "analyze-media" in html
    assert "detection-tracks" in html
    assert "behaviour-timeline" in html
    script = (static / "app.js").read_text(encoding="utf-8")
    assert "/api/analyze" in script
    assert "/api/jobs/" in script
    assert "/api/ui/pending" in script
    assert "/api/voice" in script
    assert "MediaRecorder" in script
    styles = (static / "styles.css").read_text(encoding="utf-8")
    assert ".panel" in styles
    assert "show-all" in styles
