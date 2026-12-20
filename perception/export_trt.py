"""Export the configured YOLO models to TensorRT FP16 for the Jetson."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from common.config import load_perception


@dataclass(frozen=True)
class ExportSpec:
    """One named YOLO export target."""

    name: str
    weights: str
    imgsz: int
    optional: bool = True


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


def default_specs() -> list[ExportSpec]:
    """Build every YOLO export target from the perception configuration."""
    cfg = load_perception()
    specs = [
        ExportSpec("detector", cfg.detector.weights, cfg.detector.imgsz, optional=False),
        ExportSpec("pose", cfg.pose.yolo_weights, cfg.pose.yolo_imgsz, optional=True),
        ExportSpec("classifier", cfg.classifier.weights, cfg.classifier.imgsz, optional=True),
        ExportSpec("world", cfg.detector.world_weights, cfg.detector.imgsz, optional=True),
        ExportSpec("yoloe", cfg.detector.yoloe_weights, cfg.detector.imgsz, optional=True),
        ExportSpec("base", "yolo11n.pt", cfg.detector.imgsz, optional=True),
    ]
    unique: list[ExportSpec] = []
    seen: set[str] = set()
    for spec in specs:
        key = str(Path(spec.weights))
        if key in seen:
            continue
        seen.add(key)
        unique.append(spec)
    return unique


def export_all(
    specs: list[ExportSpec] | None = None,
    half: bool = True,
    device: int = 0,
    strict: bool = False,
    export: Callable[..., str] | None = None,
    exists: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    """Export every available YOLO target and return one result per spec."""
    entries = specs if specs is not None else default_specs()
    exporter = export if export is not None else export_tensorrt
    checker = exists if exists is not None else lambda value: Path(value).is_file()
    results: list[dict[str, Any]] = []
    for spec in entries:
        item: dict[str, Any] = {
            "name": spec.name,
            "weights": spec.weights,
            "imgsz": spec.imgsz,
            "ok": False,
            "engine": None,
            "error": None,
        }
        if not checker(spec.weights):
            item["error"] = "weights not found"
            if not spec.optional and strict:
                results.append(item)
                break
            results.append(item)
            continue
        try:
            item["engine"] = exporter(spec.weights, imgsz=spec.imgsz, half=half, device=device)
            item["ok"] = True
        except Exception as exc:
            item["error"] = str(exc)
            if strict:
                results.append(item)
                break
        results.append(item)
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for TensorRT export."""
    parser = argparse.ArgumentParser(description="Export YOLO models to TensorRT FP16")
    parser.add_argument("--weights", help="export one weights file instead of the full set")
    parser.add_argument("--all", action="store_true", help="export every configured YOLO model")
    parser.add_argument("--list", action="store_true", help="list the configured export targets")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--no-half", action="store_true")
    parser.add_argument("--strict", action="store_true", help="stop and fail when an export fails")
    args = parser.parse_args(argv)

    specs = default_specs()
    if args.list:
        for spec in specs:
            print(f"{spec.name}: {spec.weights} imgsz={spec.imgsz} optional={spec.optional}")
        return 0

    if not is_jetson():
        print("warning: not running on Jetson; TensorRT export may be unavailable")

    if args.weights:
        output = export_tensorrt(
            args.weights,
            imgsz=args.imgsz,
            half=not args.no_half,
            device=args.device,
        )
        print(output)
        return 0

    selected = specs if args.all or len(specs) > 1 else specs[:1]
    results = export_all(
        selected,
        half=not args.no_half,
        device=args.device,
        strict=args.strict,
    )
    failed = 0
    for item in results:
        if item["ok"]:
            print(f"ok {item['name']} -> {item['engine']}")
        elif item["error"] == "weights not found" and not args.strict:
            print(f"skip {item['name']}: {item['weights']} not found")
        else:
            failed += 1
            print(f"fail {item['name']}: {item['error']}")
    return 1 if failed or (args.strict and any(not item["ok"] for item in results)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
