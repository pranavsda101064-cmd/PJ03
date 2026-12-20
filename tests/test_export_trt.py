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


def test_default_specs_cover_detector_pose_classifier_world_and_yoloe():
    names = {spec.name for spec in export_trt.default_specs()}
    assert {"detector", "pose", "classifier", "world", "yoloe"} <= names


def test_export_all_skips_missing_optional_and_exports_available():
    calls = []

    def exporter(weights, imgsz, half, device):
        calls.append((weights, imgsz, half, device))
        return f"{weights}.engine"

    specs = [
        export_trt.ExportSpec("detector", "models/detector_v2_best.pt", 640, optional=False),
        export_trt.ExportSpec("classifier", "models/classifier_animals92.pt", 224, optional=True),
        export_trt.ExportSpec("world", "yolov8s-worldv2.pt", 640, optional=True),
    ]
    results = export_trt.export_all(
        specs,
        half=True,
        device=0,
        export=exporter,
        exists=lambda value: value != "yolov8s-worldv2.pt",
    )
    assert [item["ok"] for item in results] == [True, True, False]
    assert calls[0][0] == "models/detector_v2_best.pt"
    assert calls[1][1] == 224
