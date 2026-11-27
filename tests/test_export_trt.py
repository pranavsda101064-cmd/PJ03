"""Tests for TensorRT export helpers."""

from __future__ import annotations

from pathlib import Path

from perception import export_trt


class FakeModel:
    def __init__(self):
        self.kwargs = None

    def export(self, **kwargs):
        self.kwargs = kwargs
        return Path("yolo11n.engine")


def test_export_uses_engine_format():
    model = FakeModel()
    out = export_trt.export_tensorrt("y.pt", imgsz=320, half=True, device=0, model=model)
    assert out.endswith("yolo11n.engine")
    assert model.kwargs == {"format": "engine", "imgsz": 320, "half": True, "device": 0}


def test_is_jetson_false_on_windows():
    assert export_trt.is_jetson() is False
