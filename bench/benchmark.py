"""Measured benchmarks for perception and brain, writing docs/benchmarks.*."""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import httpx
import numpy as np
import psutil

from common import tegrastats
from common.config import CameraConfig, load_brain, load_memory, load_network, load_perception
from perception.detector import YoloDetector
from perception.events import EventEngine
from perception.face import AdminFaceMatcher
from perception.pipeline import PerceptionPipeline
from perception.pose import create_pose_estimator
from perception.recon import gather_info
from perception.tracker import UltralyticsByteTrack

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
DEFAULT_SOURCE = REPO_ROOT / "tests" / "data" / "messi5.jpg"
JFK = REPO_ROOT / "tests" / "data" / "jfk.wav"
LENA = REPO_ROOT / "tests" / "data" / "lena.jpg"


def _number(value: str) -> float | None:
    text = value.strip().replace("[", "").replace("]", "")
    if not text or text.upper() == "N/A":
        return None
    try:
        return float(text)
    except ValueError:
        return None


_GPU_CACHE: tuple[float, dict[str, Any]] | None = None
_GPU_CACHE_S = 1.0


def _thermal_stats() -> dict[str, Any]:
    """Return a tegrastats sample when nvidia-smi is unavailable."""
    sample = tegrastats.sample()
    if sample.get("available"):
        sample["source"] = "tegrastats"
    return sample


def gpu_stats(force: bool = False) -> dict[str, Any]:
    """Query GPU utilization, memory, temperature, clocks, and power."""
    global _GPU_CACHE
    now = time.perf_counter()
    if not force and _GPU_CACHE is not None and now - _GPU_CACHE[0] < _GPU_CACHE_S:
        return dict(_GPU_CACHE[1])
    exe = shutil.which("nvidia-smi")
    if not exe:
        result = _thermal_stats()
        _GPU_CACHE = (now, result)
        return dict(result)
    fields = [
        "utilization.gpu",
        "memory.used",
        "memory.total",
        "temperature.gpu",
        "power.draw",
        "clocks.current.graphics",
        "clocks.current.memory",
    ]
    proc = subprocess.run(
        [exe, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        result = _thermal_stats()
        _GPU_CACHE = (now, result)
        return dict(result)
    values = [part.strip() for part in proc.stdout.strip().splitlines()[0].split(",")]
    parsed = {field.replace(".", "_"): _number(value) for field, value in zip(fields, values)}
    result = {"available": True, **parsed}
    if all(value is None for value in parsed.values()):
        result = _thermal_stats()
    _GPU_CACHE = (now, result)
    return dict(result)


def power_state() -> dict[str, Any]:
    """Report power mode, battery, and tegrastats where available."""
    state: dict[str, Any] = {
        "nvpmodel": None,
        "battery": None,
        "tegrastats": tegrastats.sample(),
    }
    if shutil.which("nvpmodel"):
        proc = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=10)
        state["nvpmodel"] = proc.stdout.strip() or proc.stderr.strip()
    battery = psutil.sensors_battery()
    if battery is not None:
        state["battery"] = {"percent": battery.percent, "plugged": battery.power_plugged}
    return state


def measure(fn: Callable[[], Any], frames: int) -> dict[str, Any]:
    """Measure one callable over a number of frames."""
    times = []
    for _ in range(max(frames, 1)):
        started = time.perf_counter()
        fn()
        times.append((time.perf_counter() - started) * 1000.0)
    mean_ms = statistics.mean(times)
    return {
        "frames": max(frames, 1),
        "mean_ms": round(mean_ms, 2),
        "min_ms": round(min(times), 2),
        "max_ms": round(max(times), 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else None,
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_used_mb": round(psutil.virtual_memory().used / (1024 * 1024), 1),
        "gpu": gpu_stats(),
    }


def benchmark_perception(source: Path, frames: int) -> dict[str, Any]:
    """Measure detect, track, face, pose, and the combined perception step."""
    cfg = load_perception()
    if not source.is_file():
        raise FileNotFoundError(f"benchmark source not found: {source}")
    frame = cv2.imread(str(source))
    if frame is None:
        raise ValueError(f"cannot read benchmark source: {source}")
    cfg.face.check_every_n_frames = 1
    cfg.face.consecutive_matches = 1
    cfg.pose.max_hz = 1000.0
    detector = YoloDetector(cfg.detector)
    tracker = UltralyticsByteTrack(cfg.tracker, cfg.detector)
    face = AdminFaceMatcher(cfg.face)
    pose = create_pose_estimator(cfg.pose)
    height, width = frame.shape[:2]
    person_box = [0.0, 0.0, float(width - 1), float(height - 1)]

    detector.detect(frame)
    tracker.update([], frame)
    face.identify(frame, [(1, person_box)])
    pose.estimate(frame, [(1, person_box)])

    seen_ids: set[int] = set()

    def track_step() -> None:
        for track in tracker.update([], frame):
            seen_ids.add(track.track_id)

    evidence = Path(tempfile.mkdtemp(prefix="pj03_bench_"))
    events_cfg = cfg.events.model_copy(
        update={"save_clips": False, "debounce_frames": max(cfg.events.debounce_frames, 1), "evidence_dir": str(evidence)}
    )
    engine = EventEngine(events_cfg, cfg.zones)

    def combined() -> None:
        tracks = tracker.update([], frame)
        boxes = [(track.track_id, track.box) for track in tracks if track.label == "person"]
        faces = face.identify(frame, boxes) if boxes else []
        poses = pose.estimate(frame, boxes) if boxes else []
        engine.update(tracks, frame, faces, poses)

    result = {
        "source": str(source),
        "resolution": [width, height],
        "pose_backend": cfg.pose.backend,
        "detect": measure(lambda: detector.detect(frame), frames),
        "track": measure(track_step, frames),
        "face": measure(lambda: face.identify(frame, [(1, person_box)]), frames),
        "pose": measure(lambda: pose.estimate(frame, [(1, person_box)]), frames),
        "end_to_end": measure(combined, frames),
        "unique_track_ids": len(seen_ids),
        "power": power_state(),
    }
    shutil.rmtree(evidence, ignore_errors=True)
    return result


def _camera_config_for_source(base: CameraConfig, source: str) -> CameraConfig:
    """Turn a CLI source string into a camera config."""
    path = Path(source)
    if path.is_file():
        return base.model_copy(update={"type": "file", "file": str(path), "url": None})
    if source.startswith(("rtsp://", "rtsps://")):
        return base.model_copy(update={"type": "rtsp", "url": source, "file": None})
    if source.startswith(("http://", "https://")):
        return base.model_copy(update={"type": "mjpeg", "url": source, "file": None})
    try:
        index = int(source)
    except ValueError as exc:
        raise ValueError(f"live source is not a file, URL, or webcam index: {source}") from exc
    return base.model_copy(
        update={"type": "webcam", "index": index, "file": None, "url": None}
    )


def _summary(values: list[float]) -> dict[str, float | None]:
    """Return mean, p95, and max for a numeric list."""
    cleaned = [value for value in values if value is not None]
    if not cleaned:
        return {"mean": None, "p95": None, "max": None}
    ordered = sorted(cleaned)
    index = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
    return {
        "mean": round(statistics.mean(ordered), 3),
        "p95": round(ordered[index], 3),
        "max": round(ordered[-1], 3),
    }


def benchmark_perception_live(
    source: str | None = None,
    seconds: float = 10.0,
    warmup_s: float = 2.0,
    first_frame_timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Measure the running perception pipeline against a live or file source."""
    cfg = load_perception()
    if source:
        cfg.camera = _camera_config_for_source(cfg.camera, source)
    pipeline = PerceptionPipeline(cfg, None)
    samples: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        pipeline.start()
        time.sleep(max(0.0, warmup_s))
        first_frame_deadline = time.perf_counter() + max(0.0, first_frame_timeout_s)
        while time.perf_counter() < first_frame_deadline:
            if int(pipeline.health().get("frames_processed", 0)) > 0:
                break
            time.sleep(0.1)
        baseline = pipeline.health()
        frames_start = int(baseline.get("frames_processed", 0))
        measure_start = time.perf_counter()
        while time.perf_counter() - measure_start < max(seconds, 0.1):
            samples.append(pipeline.health())
            time.sleep(0.1)
        measure_s = time.perf_counter() - measure_start
        final = pipeline.health()
        live_gpu = gpu_stats(force=True)
        live_power = power_state()
    finally:
        pipeline.stop()

    frames = max(0, int(final.get("frames_processed", 0)) - frames_start)
    camera_values = [sample.get("camera", {}) for sample in samples]
    camera_fps = _summary([item.get("fps") for item in camera_values])
    latency = _summary([sample.get("latency_ms") for sample in samples])
    frame_age = _summary([item.get("frame_age_s") for item in camera_values])
    connected = [bool(item.get("connected", True)) for item in camera_values]
    final_camera = final.get("camera", {})
    baseline_camera = baseline.get("camera", {})
    reconnects = max(
        0,
        int(final_camera.get("reconnects", 0)) - int(baseline_camera.get("reconnects", 0)),
    )
    processing_fps = round(frames / measure_s, 2) if measure_s > 0 else None
    camera_mean = camera_fps["mean"] or 0.0
    estimated_drops = max(0, int(round((camera_mean - (processing_fps or 0.0)) * measure_s)))
    return {
        "source": cfg.camera.model_dump(),
        "duration_s": round(measure_s, 2),
        "warmup_s": round(warmup_s, 2),
        "first_frame_timeout_s": round(first_frame_timeout_s, 2),
        "frames_processed": frames,
        "processing_fps": processing_fps,
        "camera_fps": camera_fps,
        "latency_ms": latency,
        "frame_age_s": frame_age,
        "connected_ratio": round(sum(connected) / len(connected), 3) if connected else None,
        "estimated_dropped_frames": estimated_drops,
        "reconnects": reconnects,
        "gpu": live_gpu,
        "power": live_power,
        "elapsed_s": round(time.perf_counter() - started, 2),
    }


def _ollama_chat(host: str, model: str, prompt: str, max_tokens: int, keep_alive: int) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "keep_alive": keep_alive,
        "options": {"num_predict": max_tokens, "temperature": 0.0},
    }
    started = time.perf_counter()
    ttft = None
    parts: list[str] = []
    final: dict[str, Any] = {}
    with httpx.stream("POST", host.rstrip("/") + "/api/chat", json=payload, timeout=300.0) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            content = data.get("message", {}).get("content", "")
            if content and ttft is None:
                ttft = time.perf_counter() - started
            if content:
                parts.append(content)
            if data.get("done"):
                final = data
    total = time.perf_counter() - started
    tokens = final.get("eval_count")
    eval_ns = final.get("eval_duration")
    tokens_per_s = (tokens / (eval_ns / 1e9)) if tokens and eval_ns else None
    return {
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "total_s": round(total, 3),
        "tokens": tokens,
        "tokens_per_s": round(tokens_per_s, 2) if tokens_per_s else None,
        "text": "".join(parts).strip(),
    }


def _ollama_first_token(host: str, model: str, prompt: str, max_tokens: int, keep_alive: int) -> float | None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "keep_alive": keep_alive,
        "options": {"num_predict": max_tokens, "temperature": 0.0},
    }
    started = time.perf_counter()
    with httpx.stream("POST", host.rstrip("/") + "/api/chat", json=payload, timeout=300.0) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            if data.get("message", {}).get("content"):
                return time.perf_counter() - started
    return None


def _ollama_unload(host: str, model: str) -> None:
    try:
        httpx.post(host.rstrip("/") + "/api/chat", json={"model": model, "messages": [], "keep_alive": 0}, timeout=30.0)
    except Exception:
        pass


def _delta(current: dict[str, Any], baseline: dict[str, Any]) -> int | None:
    """Return a non-negative VRAM delta in MB, or None."""
    if current.get("used_mb") is None or baseline.get("used_mb") is None:
        return None
    difference = int(current["used_mb"] - baseline["used_mb"])
    return difference if difference >= 0 else None


def _encode_image(path: Path, max_side: int = 320) -> str:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > max_side:
        scale = max_side / longest
        image = cv2.resize(image, (int(width * scale), int(height * scale)))
    ok, buffer = cv2.imencode(".jpg", image)
    if not ok:
        raise ValueError("image encode failed")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def benchmark_brain(memory_items: int, repeats: int) -> dict[str, Any]:
    """Measure LLM latency, VRAM, swaps, STT, TTS, memory, and end to end."""
    from brain.hear import FasterWhisperSTT
    from brain.llm import ModelManager, vram_snapshot
    from brain.memory import FaissMemoryStore
    from brain.speak import KokoroEngine

    brain = load_brain()
    network = load_network()
    host = brain.llm.host
    text_model = brain.llm.text_model
    vision_model = brain.llm.vision_model
    result: dict[str, Any] = {"text_model": text_model, "vision_model": vision_model}

    try:
        ollama_ok = httpx.get(host.rstrip("/") + "/api/tags", timeout=2.0).status_code == 200
    except Exception:
        ollama_ok = False
    result["ollama_available"] = ollama_ok
    try:
        if ollama_ok:
            _ollama_chat(host, text_model, "Say hi.", 16, 300)
            runs = [
                _ollama_chat(host, text_model, "Name one color.", brain.llm.max_tokens, 300)
                for _ in range(max(repeats, 1))
            ]
            result["llm"] = {
                "ttft_s": round(statistics.mean(run["ttft_s"] for run in runs if run["ttft_s"] is not None), 3),
                "tokens_per_s": round(
                    statistics.mean(run["tokens_per_s"] for run in runs if run["tokens_per_s"] is not None), 2
                )
                if any(run["tokens_per_s"] for run in runs)
                else None,
                "total_s": round(statistics.mean(run["total_s"] for run in runs), 3),
            }

            _ollama_unload(host, text_model)
            _ollama_unload(host, vision_model)
            time.sleep(1.5)
            baseline = vram_snapshot()
            result["vram_baseline_mb"] = baseline["used_mb"]
            _ollama_chat(host, text_model, "Say ready.", 8, 300)
            time.sleep(1.0)
            text_vram = vram_snapshot()
            result["vram_text_used_mb"] = text_vram["used_mb"]
            result["vram_text_mb"] = _delta(text_vram, baseline)
            _ollama_unload(host, text_model)
            time.sleep(1.5)

            vision_baseline = vram_snapshot()
            image = _encode_image(LENA)
            response = httpx.post(
                host.rstrip("/") + "/api/chat",
                json={
                    "model": vision_model,
                    "messages": [{"role": "user", "content": "Describe this image briefly.", "images": [image]}],
                    "stream": False,
                    "keep_alive": 300,
                    "options": {"num_predict": 32, "temperature": 0.0},
                },
                timeout=300.0,
            )
            response.raise_for_status()
            time.sleep(1.0)
            vision_vram = vram_snapshot()
            result["vram_vision_used_mb"] = vision_vram["used_mb"]
            result["vram_vision_mb"] = _delta(vision_vram, vision_baseline)
            result["vision_answer"] = response.json().get("message", {}).get("content", "")[:160]
            _ollama_unload(host, vision_model)
            time.sleep(1.0)

            cfg = brain.llm
            cfg.keep_alive = 300
            cfg.max_tokens = 48
            cfg.temperature = 0.0
            manager = ModelManager(cfg)
            manager.chat("text", [{"role": "user", "content": "Say ready."}])
            started = time.perf_counter()
            manager.chat(
                "vision",
                [{"role": "user", "content": "Describe briefly.", "images": [_encode_image(LENA)]}],
            )
            forward = time.perf_counter() - started
            started = time.perf_counter()
            manager.chat("text", [{"role": "user", "content": "Say ready."}])
            backward = time.perf_counter() - started
            manager.unload_all()
            manager.close()
            result["swap_text_to_vision_s"] = round(forward, 3)
            result["swap_vision_to_text_s"] = round(backward, 3)
    except Exception as exc:
        result["llm_error"] = str(exc)

    if JFK.is_file():
        import soundfile as sf

        audio, sample_rate = sf.read(str(JFK), dtype="float32", always_2d=False)
        stt = FasterWhisperSTT(brain.stt)
        stt.transcribe(audio)
        stt_times = []
        text = ""
        for _ in range(max(repeats, 1)):
            started = time.perf_counter()
            transcript = stt.transcribe(audio)
            stt_times.append(time.perf_counter() - started)
            text = transcript.text
        audio_seconds = len(audio) / sample_rate
        mean_stt = statistics.mean(stt_times)
        result["stt"] = {
            "audio_s": round(audio_seconds, 2),
            "mean_s": round(mean_stt, 3),
            "real_time_factor": round(mean_stt / audio_seconds, 3),
            "text": text,
        }
        stt_s = mean_stt
    else:
        stt_s = None

    tts = KokoroEngine(brain.tts)
    tts.synthesize("Ready.")
    tts_times = []
    audio_seconds = 0.0
    for _ in range(max(repeats, 1)):
        started = time.perf_counter()
        samples, tts_rate = tts.synthesize("The quick brown fox jumps over the lazy dog.")
        tts_times.append(time.perf_counter() - started)
        audio_seconds = samples.size / tts_rate
    mean_tts = statistics.mean(tts_times)
    result["tts"] = {
        "audio_s": round(audio_seconds, 2),
        "mean_s": round(mean_tts, 3),
        "real_time_factor": round(mean_tts / audio_seconds, 3),
    }

    memory_dir = Path(tempfile.mkdtemp(prefix="pj03_mem_bench_"))
    try:
        memory_cfg = load_memory()
        memory_cfg.index.path = str(memory_dir / "bench.faiss")
        memory_cfg.sqlite.path = str(memory_dir / "bench.sqlite")
        memory_cfg.retention.days = 0
        memory_cfg.retention.max_items = 0
        store = FaissMemoryStore(memory_cfg)
        for index in range(memory_items):
            store.add(f"benchmark memory number {index} about keys, doors, and cups", {"type": "note"})
        store.search("where are the keys", k=3)
        search_times = []
        for _ in range(10):
            started = time.perf_counter()
            store.search("where are the keys", k=3)
            search_times.append((time.perf_counter() - started) * 1000.0)
        result["memory"] = {
            "items": memory_items,
            "search_mean_ms": round(statistics.mean(search_times), 2),
            "search_p95_ms": round(sorted(search_times)[max(int(len(search_times) * 0.95) - 1, 0)], 2),
        }
        store.close()
    finally:
        shutil.rmtree(memory_dir, ignore_errors=True)

    if ollama_ok and stt_s is not None and JFK.is_file():
        import soundfile as sf

        audio, sample_rate = sf.read(str(JFK), dtype="float32", always_2d=False)
        stt = FasterWhisperSTT(brain.stt)
        stt.transcribe(audio)
        _ollama_first_token(host, text_model, "Say ready.", 8, 60)
        tts.synthesize("Ready.")
        started = time.perf_counter()
        transcript = stt.transcribe(audio)
        ttft = _ollama_first_token(host, text_model, transcript.text or "hello", 24, 60)
        tts.synthesize("Okay.")
        result["end_to_end"] = {
            "speech_end_to_audio_ready_s": round(time.perf_counter() - started, 3),
            "stt_s": round(sample_rate and stt_s or 0.0, 3),
            "llm_ttft_s": round(ttft, 3) if ttft is not None else None,
            "note": "wall clock from speech end to first synthesized reply audio, Kokoro playback excluded",
        }
    return result


def _md_table(rows: dict[str, Any], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for key, value in rows.items():
        lines.append(f"| {key} | {value} |")
    return "\n".join(lines)


def render_markdown(data: dict[str, Any]) -> str:
    """Render the benchmark report as markdown."""
    lines = ["# PJ03 Benchmarks", "", f"Measured: {data.get('timestamp')}", ""]
    env = data.get("environment", {})
    gpu = env.get("gpu", {})
    lines += ["## Environment", "", _md_table(
        {
            "OS": env.get("os", {}).get("platform"),
            "CPU": env.get("cpu", {}).get("processor"),
            "Cores": f"{env.get('cpu', {}).get('physical_cores')} physical / {env.get('cpu', {}).get('logical_cores')} logical",
            "RAM MB": env.get("memory", {}).get("total_mb"),
            "GPU": ", ".join(item.get("name", "") for item in gpu.get("gpus", [])),
            "VRAM total MB": gpu.get("gpus", [{}])[0].get("memory_total_mb") if gpu.get("gpus") else None,
            "Driver": gpu.get("gpus", [{}])[0].get("driver") if gpu.get("gpus") else None,
            "CUDA": gpu.get("cuda_version"),
        },
        ["Field", "Value"],
    ), ""]
    power = data.get("power", {})
    gpu_now = data.get("gpu", {})
    lines += ["## Power and clocks", ""]
    lines.append(f"- nvpmodel: {power.get('nvpmodel')}")
    lines.append(f"- battery: {power.get('battery')}")
    tegra = power.get("tegrastats", {})
    if tegra.get("available"):
        lines.append(
            f"- tegrastats: RAM {tegra.get('ram_used_mb')}/{tegra.get('ram_total_mb')} MB, "
            f"GPU util {tegra.get('gpu_util_percent')} percent, "
            f"CPU {tegra.get('cpu_temp_c')} C, GPU {tegra.get('gpu_temp_c')} C, "
            f"power {tegra.get('power_w')} W"
        )
    lines.append(
        f"- GPU clocks: graphics {gpu_now.get('clocks_current_graphics')} MHz, "
        f"memory {gpu_now.get('clocks_current_memory')} MHz"
    )
    lines.append(
        f"- GPU now: util {gpu_now.get('utilization_gpu')} percent, VRAM {gpu_now.get('memory_used')} MB, "
        f"temp {gpu_now.get('temperature_gpu')} C, power {gpu_now.get('power_draw')} W"
    )
    lines += [""]

    perception = data.get("perception")
    if perception:
        lines += ["## Perception", "", f"Source: {perception.get('source')} at {perception.get('resolution')}", f"Pose backend: {perception.get('pose_backend')}", ""]
        rows = {}
        for stage in ("detect", "track", "face", "pose", "end_to_end"):
            stats = perception.get(stage, {})
            rows[stage] = (
                f"{stats.get('fps')} FPS, {stats.get('mean_ms')} ms mean "
                f"(min {stats.get('min_ms')}, max {stats.get('max_ms')})"
            )
        rows["unique_track_ids"] = perception.get("unique_track_ids")
        lines += [_md_table(rows, ["Stage", "Result"]), ""]
        for stage in ("detect", "track", "face", "pose", "end_to_end"):
            stats = perception.get(stage, {})
            gpu_stats_stage = stats.get("gpu", {})
            lines.append(
                f"- {stage}: CPU {stats.get('cpu_percent')} percent, RAM {stats.get('ram_used_mb')} MB, "
                f"GPU util {gpu_stats_stage.get('utilization_gpu')} percent, "
                f"VRAM used {gpu_stats_stage.get('memory_used')} MB, "
                f"temp {gpu_stats_stage.get('temperature_gpu')} C, "
                f"power {gpu_stats_stage.get('power_draw')} W"
            )
        lines += [""]

    live = data.get("perception_live")
    if live:
        camera = live.get("camera_fps", {})
        latency = live.get("latency_ms", {})
        age = live.get("frame_age_s", {})
        lines += [
            "## Live perception",
            "",
            f"Source: {live.get('source')}",
            f"Duration: {live.get('duration_s')} s after {live.get('warmup_s')} s warmup",
            "",
            _md_table(
                {
                    "Frames processed": live.get("frames_processed"),
                    "Processing FPS": live.get("processing_fps"),
                    "Camera FPS mean": camera.get("mean"),
                    "Camera FPS p95": camera.get("p95"),
                    "Latency ms mean": latency.get("mean"),
                    "Latency ms p95": latency.get("p95"),
                    "Frame age s mean": age.get("mean"),
                    "Frame age s p95": age.get("p95"),
                    "Connected ratio": live.get("connected_ratio"),
                    "Estimated dropped frames": live.get("estimated_dropped_frames"),
                    "Reconnects": live.get("reconnects"),
                },
                ["Metric", "Value"],
            ),
            "",
        ]

    brain = data.get("brain")
    if brain:
        lines += ["## Brain", "", f"Text model: {brain.get('text_model')}, vision model: {brain.get('vision_model')}", ""]
        llm = brain.get("llm", {})
        if llm:
            lines += ["### LLM", "", _md_table(
                {
                    "TTFT s": llm.get("ttft_s"),
                    "Tokens per second": llm.get("tokens_per_s"),
                    "Total s": llm.get("total_s"),
                    "VRAM baseline MB": brain.get("vram_baseline_mb"),
                    "VRAM text MB": brain.get("vram_text_mb"),
                    "VRAM text used MB": brain.get("vram_text_used_mb"),
                    "VRAM vision MB": brain.get("vram_vision_mb"),
                    "VRAM vision used MB": brain.get("vram_vision_used_mb"),
                    "Swap text to vision s": brain.get("swap_text_to_vision_s"),
                    "Swap vision to text s": brain.get("swap_vision_to_text_s"),
                },
                ["Metric", "Value"],
            ), ""]
        stt = brain.get("stt", {})
        if stt:
            lines += ["### STT", "", _md_table(
                {
                    "Audio s": stt.get("audio_s"),
                    "Mean s": stt.get("mean_s"),
                    "Real time factor": stt.get("real_time_factor"),
                },
                ["Metric", "Value"],
            ), "", f"Transcript: {stt.get('text')}", ""]
        tts = brain.get("tts", {})
        if tts:
            lines += ["### TTS", "", _md_table(
                {
                    "Audio s": tts.get("audio_s"),
                    "Mean s": tts.get("mean_s"),
                    "Real time factor": tts.get("real_time_factor"),
                },
                ["Metric", "Value"],
            ), ""]
        memory = brain.get("memory", {})
        if memory:
            lines += ["### Memory", "", _md_table(
                {
                    "Items": memory.get("items"),
                    "Search mean ms": memory.get("search_mean_ms"),
                    "Search p95 ms": memory.get("search_p95_ms"),
                },
                ["Metric", "Value"],
            ), ""]
        e2e = brain.get("end_to_end", {})
        if e2e:
            lines += ["### End to end", "", _md_table(
                {
                    "Speech end to audio ready s": e2e.get("speech_end_to_audio_ready_s"),
                    "STT s": e2e.get("stt_s"),
                    "LLM TTFT s": e2e.get("llm_ttft_s"),
                },
                ["Metric", "Value"],
            ), "", f"Note: {e2e.get('note')}", ""]
        if brain.get("llm_error"):
            lines += ["LLM error: " + str(brain.get("llm_error")), ""]

    lines += ["## Notes", ""]
    for note in data.get("notes", []):
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def write_report(data: dict[str, Any], output_dir: Path = DOCS_DIR) -> tuple[Path, Path]:
    """Write benchmarks.json and benchmarks.md."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmarks.json"
    md_path = output_dir / "benchmarks.md"
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(data), encoding="utf-8")
    return json_path, md_path


def _vram_snapshot_safe() -> dict[str, Any]:
    """Return a VRAM snapshot without importing brain modules when skipped."""
    try:
        from brain.llm import vram_snapshot

        return vram_snapshot()
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def main(argv: list[str] | None = None) -> int:
    """Run benchmarks and write the report."""
    parser = argparse.ArgumentParser(description="PJ03 benchmarks")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--memory-items", type=int, default=50)
    parser.add_argument("--output-dir", default=str(DOCS_DIR))
    parser.add_argument("--skip-perception", action="store_true")
    parser.add_argument("--skip-brain", action="store_true")
    parser.add_argument("--live", action="store_true", help="Benchmark the running camera pipeline")
    parser.add_argument("--live-source", default=None, help="File, RTSP/MJPEG URL, or webcam index")
    parser.add_argument("--live-seconds", type=float, default=10.0)
    parser.add_argument("--live-warmup", type=float, default=2.0)
    parser.add_argument("--live-first-frame-timeout", type=float, default=30.0)
    args = parser.parse_args(argv)

    data: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "environment": gather_info(),
        "gpu": gpu_stats(),
        "power": power_state(),
        "vram": {"available": False, "reason": "brain skipped"} if args.skip_brain else _vram_snapshot_safe(),
        "notes": [
            "Numbers are measured on this machine only.",
            "Perception stages run on a repeated single still image, so tracking continuity is synthetic.",
            "Pose uses the configured backend, yolo by default, to avoid MediaPipe telemetry.",
            "Perception end_to_end checks the face every frame for measurement; production throttles face and pose, so live FPS is higher.",
            "VRAM deltas are measured after unloading models and waiting for release; baseline and used values are in benchmarks.json.",
            "STT, TTS, and end to end share the CPU with each other in one run, so latencies include some contention.",
            "End to end brain time is wall clock from speech end to first synthesized reply audio; loudspeaker playback is excluded.",
            "Live perception uses the configured camera source and the full production pipeline, including tracking, face, pose, events, and annotation.",
            "Live perception waits for the first processed frame, up to the configured timeout, before starting the measurement.",
            "Estimated dropped frames compare measured camera FPS with measured processing FPS over the same window.",
        ],
    }
    if args.live:
        data["perception_live"] = benchmark_perception_live(
            args.live_source,
            args.live_seconds,
            args.live_warmup,
            args.live_first_frame_timeout,
        )
        data["gpu"] = data["perception_live"].get("gpu", data["gpu"])
        data["power"] = data["perception_live"].get("power", data["power"])
    elif not args.skip_perception:
        data["perception"] = benchmark_perception(Path(args.source), args.frames)
    if not args.skip_brain:
        data["brain"] = benchmark_brain(args.memory_items, args.repeats)
    json_path, md_path = write_report(data, Path(args.output_dir))
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
