"""Tests for the benchmark report writer and a reduced perception run."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench import benchmark

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


@pytest.fixture(autouse=True)
def reset_gpu_cache():
    benchmark._GPU_CACHE = None
    yield
    benchmark._GPU_CACHE = None
WEIGHTS = ROOT / "yolo11n.pt"
NEEDS = (
    (MODELS / "face_detection_yunet_2023mar.onnx").is_file()
    and (MODELS / "face_recognition_sface_2021dec.onnx").is_file()
    and (MODELS / "pose_landmarker_lite.task").is_file()
    and WEIGHTS.is_file()
)


def synthetic_data() -> dict:
    stage = {
        "frames": 1,
        "mean_ms": 12.0,
        "min_ms": 11.0,
        "max_ms": 13.0,
        "fps": 83.3,
        "cpu_percent": 20.0,
        "ram_used_mb": 1000.0,
        "gpu": {"available": True, "utilization_gpu": 40.0, "memory_used": 2000.0, "temperature_gpu": 50.0, "power_draw": 30.0},
    }
    return {
        "timestamp": "2026-01-01T00:00:00+00:00",
        "environment": {
            "os": {"platform": "test"},
            "cpu": {"processor": "test cpu", "physical_cores": 8, "logical_cores": 16},
            "memory": {"total_mb": 32000.0},
            "gpu": {"gpus": [{"name": "test gpu", "memory_total_mb": 4096, "driver": "1"}], "cuda_version": "12"},
        },
        "gpu": {"available": True},
        "power": {"nvpmodel": None, "battery": None},
        "perception": {
            "source": "test.jpg",
            "resolution": [100, 100],
            "detect": stage,
            "track": stage,
            "face": stage,
            "pose": stage,
            "end_to_end": stage,
            "unique_track_ids": 2,
        },
        "brain": {
            "text_model": "qwen2.5:3b",
            "vision_model": "moondream:latest",
            "llm": {"ttft_s": 1.0, "tokens_per_s": 20.0, "total_s": 2.0},
            "vram_text_mb": 2200,
            "vram_vision_mb": 1700,
            "swap_text_to_vision_s": 3.0,
            "swap_vision_to_text_s": 2.5,
            "stt": {"audio_s": 11.0, "mean_s": 3.0, "real_time_factor": 0.27, "text": "hello"},
            "tts": {"audio_s": 3.0, "mean_s": 4.5, "real_time_factor": 1.5},
            "memory": {"items": 50, "search_mean_ms": 2.0, "search_p95_ms": 3.0},
            "end_to_end": {"speech_end_to_audio_ready_s": 6.0, "stt_s": 3.0, "llm_ttft_s": 1.0, "note": "test"},
        },
        "notes": ["measured"],
    }


class FakeLivePipeline:
    def __init__(self, cfg, network):
        self.frames = 0
        self.cfg = cfg
        self.network = network

    def start(self):
        pass

    def stop(self):
        pass

    def health(self):
        self.frames += 10
        return {
            "fps": 10.0,
            "latency_ms": 20.0,
            "frames_processed": self.frames,
            "camera": {
                "fps": 12.0,
                "frame_age_s": 0.05,
                "reconnects": 0,
                "connected": True,
            },
        }


def test_camera_config_for_live_sources(tmp_path):
    base = benchmark.load_perception().camera
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"x")
    assert benchmark._camera_config_for_source(base, str(video)).type == "file"
    assert benchmark._camera_config_for_source(base, "rtsp://cam").type == "rtsp"
    assert benchmark._camera_config_for_source(base, "http://cam/mjpeg").type == "mjpeg"
    assert benchmark._camera_config_for_source(base, "2").index == 2
    with pytest.raises(ValueError):
        benchmark._camera_config_for_source(base, "not-a-source")


def test_live_perception_benchmark(monkeypatch):
    monkeypatch.setattr(benchmark, "PerceptionPipeline", FakeLivePipeline)
    monkeypatch.setattr(benchmark, "gpu_stats", lambda force=False: {"available": False})
    monkeypatch.setattr(benchmark, "power_state", lambda: {"nvpmodel": None})
    result = benchmark.benchmark_perception_live(None, 0.25, 0.0)
    assert result["frames_processed"] > 0
    assert result["processing_fps"] > 0
    assert result["camera_fps"]["mean"] == 12.0
    assert result["connected_ratio"] == 1.0
    assert result["source"]["type"] == "auto"


def test_main_live_mode_writes_report(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark, "PerceptionPipeline", FakeLivePipeline)
    monkeypatch.setattr(benchmark, "gpu_stats", lambda force=False: {"available": False})
    monkeypatch.setattr(benchmark, "power_state", lambda: {"nvpmodel": None})
    code = benchmark.main(
        [
            "--live",
            "--live-seconds",
            "0.2",
            "--live-warmup",
            "0",
            "--skip-brain",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    payload = json.loads((tmp_path / "benchmarks.json").read_text(encoding="utf-8"))
    assert payload["perception_live"]["frames_processed"] > 0
    assert "brain" not in payload


def test_gpu_stats_uses_tegrastats_when_nvidia_smi_missing(monkeypatch):
    monkeypatch.setattr(benchmark.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        benchmark.tegrastats,
        "sample",
        lambda: {"available": True, "power_w": 5.0, "gpu_util_percent": 40.0},
    )
    stats = benchmark.gpu_stats(force=True)
    assert stats["source"] == "tegrastats"
    assert stats["power_w"] == 5.0


def test_gpu_stats_falls_back_when_nvidia_smi_values_missing(monkeypatch):
    monkeypatch.setattr(benchmark.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(
        benchmark.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="N/A, N/A, N/A, N/A, N/A, N/A, N/A\n",
        ),
    )
    monkeypatch.setattr(
        benchmark.tegrastats,
        "sample",
        lambda: {"available": True, "power_w": 5.0, "gpu_util_percent": 40.0},
    )
    stats = benchmark.gpu_stats(force=True)
    assert stats["source"] == "tegrastats"
    assert stats["power_w"] == 5.0


def test_live_perception_samples_load_before_stop(monkeypatch):
    events: list[str] = []

    class Pipeline(FakeLivePipeline):
        def stop(self):
            events.append("stop")

    def fake_gpu(force=False):
        events.append("gpu")
        return {"available": False}

    def fake_power():
        events.append("power")
        return {"nvpmodel": None}

    monkeypatch.setattr(benchmark, "PerceptionPipeline", Pipeline)
    monkeypatch.setattr(benchmark, "gpu_stats", fake_gpu)
    monkeypatch.setattr(benchmark, "power_state", fake_power)
    result = benchmark.benchmark_perception_live(None, 0.1, 0.0)
    assert result["gpu"] == {"available": False}
    assert result["power"] == {"nvpmodel": None}
    assert events.index("gpu") < events.index("stop")
    assert events.index("power") < events.index("stop")


def test_live_perception_waits_for_first_frame(monkeypatch):
    calls = {"n": 0}

    class Pipeline(FakeLivePipeline):
        def health(self):
            calls["n"] += 1
            health = super().health()
            if calls["n"] <= 2:
                health["frames_processed"] = 0
            return health

    monkeypatch.setattr(benchmark, "PerceptionPipeline", Pipeline)
    monkeypatch.setattr(benchmark, "gpu_stats", lambda force=False: {"available": False})
    monkeypatch.setattr(benchmark, "power_state", lambda: {"nvpmodel": None})
    result = benchmark.benchmark_perception_live(
        None,
        0.1,
        0.0,
        first_frame_timeout_s=1.0,
    )
    assert calls["n"] >= 3
    assert result["frames_processed"] > 0


def test_power_state_includes_tegrastats(monkeypatch):
    monkeypatch.setattr(
        benchmark.tegrastats,
        "sample",
        lambda: {"available": True, "power_w": 4.5},
    )
    assert benchmark.power_state()["tegrastats"]["power_w"] == 4.5


def test_write_report_has_no_placeholders(tmp_path):
    json_path, md_path = benchmark.write_report(synthetic_data(), tmp_path)
    assert json_path.is_file() and md_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["perception"]["detect"]["fps"] == 83.3
    text = md_path.read_text(encoding="utf-8")
    assert "# PJ03 Benchmarks" in text
    assert "TODO" not in text
    assert "placeholder" not in text.lower()


def test_write_report_renders_live_perception(tmp_path):
    data = synthetic_data()
    data["perception_live"] = {
        "source": {"type": "file", "file": "sample.mp4"},
        "duration_s": 10.0,
        "warmup_s": 2.0,
        "frames_processed": 100,
        "processing_fps": 10.0,
        "camera_fps": {"mean": 12.0, "p95": 13.0, "max": 14.0},
        "latency_ms": {"mean": 20.0, "p95": 30.0, "max": 40.0},
        "frame_age_s": {"mean": 0.05, "p95": 0.1, "max": 0.2},
        "connected_ratio": 1.0,
        "estimated_dropped_frames": 20,
        "reconnects": 0,
    }
    _, md_path = benchmark.write_report(data, tmp_path)
    text = md_path.read_text(encoding="utf-8")
    assert "## Live perception" in text
    assert "Processing FPS" in text
    assert "12.0" in text


@pytest.mark.skipif(not NEEDS, reason="benchmark models or weights not present")
def test_reduced_perception_benchmark(tmp_path):
    code = benchmark.main(
        [
            "--frames",
            "1",
            "--repeats",
            "1",
            "--skip-brain",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    payload = json.loads((tmp_path / "benchmarks.json").read_text(encoding="utf-8"))
    assert "perception" in payload
    assert "brain" not in payload
    for stage in ("detect", "track", "face", "pose", "end_to_end"):
        stats = payload["perception"][stage]
        assert stats["mean_ms"] > 0
        assert stats["fps"] > 0
    assert isinstance(payload["perception"]["unique_track_ids"], int)
