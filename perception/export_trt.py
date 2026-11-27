"""Export a YOLO model to TensorRT FP16 for the Jetson."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def is_jetson() -> bool:
    """Detect whether this process is running on a Jetson board."""
    return Path("/etc/nv_tegra_release").is_file() or Path("/proc/device-tree/model").is_file()


def export_tensorrt(
    weights: str,
    imgsz: int = 640,
    half: bool = True,
    device: int = 0,
    model: Any | None = None,
) -> str:
    """Export weights to a TensorRT engine and return the output path."""
    if model is None:
        from ultralytics import YOLO

        model = YOLO(weights)
    result = model.export(format="engine", imgsz=imgsz, half=half, device=device)
    return str(result)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for TensorRT export."""
    parser = argparse.ArgumentParser(description="Export YOLO to TensorRT FP16")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--no-half", action="store_true")
    args = parser.parse_args(argv)
    if not is_jetson():
        print("warning: not running on Jetson; TensorRT export may be unavailable")
    output = export_tensorrt(
        args.weights,
        imgsz=args.imgsz,
        half=not args.no_half,
        device=args.device,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
