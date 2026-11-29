"""Detect the host platform and prepare the PJ03 runtime profile."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common.runtime import detect_runtime, summary

ROOT = Path(__file__).resolve().parent.parent


def webcam_indices(maximum: int = 8) -> list[int]:
    """Probe common webcam indices without keeping a device open."""
    try:
        import cv2
    except Exception:
        return []
    found: list[int] = []
    for index in range(max(1, maximum)):
        try:
            cap = cv2.VideoCapture(index)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None and getattr(frame, "size", 0) > 0:
                    found.append(index)
            cap.release()
        except Exception:
            continue
    return found


def check_models() -> dict[str, bool]:
    """Report the runtime assets present on this machine."""
    paths = [
        "models/detector_v2_best.pt",
        "models/classifier_animals92.pt",
        "models/face_detection_yunet_2023mar.onnx",
        "models/face_recognition_sface_2021dec.onnx",
        "yolo11n-pose.pt",
    ]
    return {path: (ROOT / path).is_file() for path in paths}


def export_engines() -> int:
    """Build TensorRT engines for the models that have weights on disk."""
    from perception.export_trt import export_tensorrt, is_jetson

    if not is_jetson():
        print("TensorRT export requires a Jetson. Skipping.")
        return 0
    targets = [
        ("models/detector_v2_best.pt", 640),
        ("yolo11n-pose.pt", 640),
        ("models/classifier_animals92.pt", 224),
    ]
    for weights, imgsz in targets:
        if not (ROOT / weights).is_file():
            print(f"missing weights: {weights}")
            continue
        print(f"exporting {weights} at {imgsz}")
        print(export_tensorrt(str(ROOT / weights), imgsz=imgsz, half=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Print the detected runtime and readiness checks."""
    parser = argparse.ArgumentParser(description="PJ03 platform bootstrap")
    parser.add_argument("--export-engines", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    info = detect_runtime()
    payload = summary(info)
    payload["python_ok"] = sys.version_info >= (3, 10)
    payload["webcams"] = webcam_indices()
    payload["models"] = check_models()
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"machine: {info.machine}")
        print(f"profile: {info.profile}")
        print(f"python: {info.python} ({'ok' if payload['python_ok'] else 'needs 3.10+'})")
        print(f"jetson: {info.is_jetson}")
        print(f"jetpack: {info.jetpack}")
        print(f"cuda: {info.cuda}")
        print(f"tensorrt: {info.tensorrt}")
        print(f"webcams: {payload['webcams'] or 'none detected'}")
        print("models:")
        for path, present in payload["models"].items():
            print(f"  {'ok' if present else 'missing'} {path}")
        print(f"run: python -m orchestrator.run --role auto")
    if args.export_engines:
        return export_engines()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
