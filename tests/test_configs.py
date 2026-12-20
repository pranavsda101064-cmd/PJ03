"""Tests that the shipped YAML configs load and validate."""

from __future__ import annotations

from common.config import (
    CONFIG_DIR,
    load_airllm,
    load_brain,
    load_memory,
    load_network,
    load_perception,
)


def test_config_dir_contains_all_files():
    assert CONFIG_DIR.is_dir()
    for name in ("network.yaml", "perception.yaml", "brain.yaml", "memory.yaml"):
        assert (CONFIG_DIR / name).is_file()


def test_network_config():
    cfg = load_network()
    assert cfg.perception.port == 8001
    assert cfg.brain.port == 8002
    assert cfg.voice.port == 8003
    assert cfg.dashboard.port == 8501
    assert cfg.brain_url == "http://127.0.0.1:8002"
    assert cfg.voice_url == "http://127.0.0.1:8003"
    assert cfg.auth_token


def test_network_env_overrides(monkeypatch):
    monkeypatch.setenv("PJ03_JETSON_URL", "http://10.20.30.40:8001")
    monkeypatch.setenv("PJ03_BRAIN_URL", "http://10.20.30.40:8002")
    monkeypatch.setenv("PJ03_VOICE_URL", "http://10.20.30.40:8003")
    monkeypatch.setenv("PJ03_AUTH_TOKEN", "test-token")
    cfg = load_network()
    assert cfg.jetson_url == "http://10.20.30.40:8001"
    assert cfg.brain_url == "http://10.20.30.40:8002"
    assert cfg.voice_url == "http://10.20.30.40:8003"
    assert cfg.auth_token == "test-token"


def test_perception_config():
    cfg = load_perception()
    assert cfg.camera.target_fps == 15
    assert cfg.camera.type == "auto"
    assert cfg.camera.index == -1
    assert cfg.detector.mode == "custom"
    assert "person" in cfg.detector.classes
    assert cfg.detector.device == "cpu"
    assert cfg.classifier.enabled is True
    assert cfg.face.consecutive_matches == 3
    assert cfg.events.clip_seconds == 10
    assert cfg.pose.max_hz == 2
    assert "center" in cfg.zones

def test_jetson_profile():
    network = load_network(profile="jetson")
    assert network.perception.host == "0.0.0.0"
    per = load_perception(profile="jetson")
    assert per.camera.type == "file"
    assert per.camera.file == "data/evidence/jetson_sample.mp4"
    assert per.detector.device == "0"
    assert per.detector.imgsz == 640
    assert per.pose.yolo_device == "0"
    assert per.pose.max_hz == 2
    assert per.classifier.device == "0"


def test_brain_config():
    cfg = load_brain(profile="jetson")
    assert cfg.llm.backend == "ollama"
    assert cfg.llm.keep_alive == 120
    assert cfg.llm.vision_model == "qwen3-vl:4b-instruct"
    assert cfg.llm.deep_vision_model == "qwen3-vl:4b-instruct"
    assert cfg.llm.task_model == "qwen3:4b-instruct-2507-q4_K_M"
    assert cfg.llm.num_ctx == 4096
    assert cfg.tts.voice == "af_heart"
    assert cfg.stt.mode == "push_to_talk"
    assert cfg.audio.input_gain == 10.0
    assert cfg.agent.max_tool_calls == 3


def test_fast_profiles_select_4b_on_jetson_and_2b_on_laptop():
    jetson = load_brain(profile="jetson-fast")
    laptop = load_brain(profile="laptop-fast")
    assert jetson.llm.vision_model == "qwen3-vl:4b-instruct"
    assert jetson.llm.vision_num_gpu is None
    assert jetson.vision.max_side == 384
    assert laptop.llm.vision_model == "qwen3-vl:2b-instruct"
    assert laptop.vision.max_side == 320
    assert load_network(profile="laptop-fast").brain_url.endswith(":8002")


def test_memory_config():
    cfg = load_memory()
    assert cfg.embed.dim == 384
    assert cfg.index.type == "flat_ip"
    assert cfg.sqlite.path.endswith(".sqlite")


def test_airllm_config():
    cfg = load_airllm()
    assert cfg.port == 8010
    assert cfg.model == "Qwen/Qwen3-VL-8B-Instruct"
    assert cfg.unload_after is True
