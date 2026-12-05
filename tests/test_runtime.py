"""Tests for platform detection and profile selection."""

from __future__ import annotations

import sys
import types

import common.runtime as runtime
from common.config import load_network, load_perception


def test_selected_profile_auto_uses_detected_platform(monkeypatch):
    info = runtime.RuntimeInfo(
        machine="aarch64",
        system="Linux",
        python="3.10.12",
        is_jetson=True,
        jetpack="L4T 36.3",
    )
    monkeypatch.setattr(runtime, "detect_runtime", lambda: info)
    assert runtime.selected_profile("auto") == "jetson"


def test_jetson_profile_overrides_perception_and_network():
    perception = load_perception(profile="jetson")
    network = load_network(profile="jetson")
    assert perception.camera.type == "file"
    assert perception.camera.file.endswith("jetson_sample.mp4")
    assert perception.camera.index == -1
    assert perception.detector.device == "0"
    assert perception.pose.yolo_device == "0"
    assert perception.classifier.device == "0"
    assert network.perception.host == "0.0.0.0"


def test_cuda_falls_back_to_torch(monkeypatch):
    monkeypatch.setattr(runtime.Path, "is_file", lambda self: False)
    monkeypatch.setattr(runtime, "_command_version", lambda _: None)
    fake = types.SimpleNamespace(version=types.SimpleNamespace(cuda="13.2"))
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert runtime._cuda() == "13.2"


def test_laptop_profile_keeps_cpu_and_loopback():
    perception = load_perception(profile="laptop")
    network = load_network(profile="laptop")
    assert perception.detector.device == "cpu"
    assert perception.pose.yolo_device == "cpu"
    assert network.perception.host == "127.0.0.1"

def test_resolve_role_auto_laptop_without_jetson(monkeypatch):
    from orchestrator import run as orchestrator_run
    from common.config import load_network

    info = runtime.RuntimeInfo(
        machine="AMD64",
        system="Windows",
        python="3.13.14",
        is_jetson=False,
    )
    monkeypatch.setattr(orchestrator_run, "detect_runtime", lambda: info)
    monkeypatch.setattr(orchestrator_run, "_reachable_jetson", lambda network: None)
    assert orchestrator_run.resolve_role("auto", load_network()) == "laptop"


def test_resolve_role_auto_jetson(monkeypatch):
    from orchestrator import run as orchestrator_run
    from common.config import load_network

    info = runtime.RuntimeInfo(
        machine="aarch64",
        system="Linux",
        python="3.10.12",
        is_jetson=True,
    )
    monkeypatch.setenv("PJ03_PROFILE", "auto")
    monkeypatch.setattr(orchestrator_run, "detect_runtime", lambda: info)
    assert orchestrator_run.resolve_role("auto", load_network()) == "jetson"

