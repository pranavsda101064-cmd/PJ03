"""Verify the Jetson perception environment before running the stack."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from common import tegrastats
from common.config import load_network, load_perception

REPO_ROOT = Path(__file__).resolve().parent.parent


def check_python(version_info: tuple[int, ...] | None = None) -> dict[str, Any]:
    """Check that the interpreter is in the supported range."""
    version = tuple(version_info or sys.version_info[:3])
    ok = (3, 10) <= version < (3, 14)
    return {
        "ok": ok,
        "version": ".".join(str(part) for part in version),
        "expected": ">=3.10,<3.14",
    }


def check_torch(run_matmul: bool = True) -> dict[str, Any]:
    """Import torch, report CUDA details, and run a real matmul."""
    try:
        import torch
    except Exception as exc:
        return {"ok": False, "installed": False, "error": str(exc)}
    info: dict[str, Any] = {
        "ok": False,
        "installed": True,
        "version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device": None,
        "capability": None,
        "matmul": None,
    }
    if not torch.cuda.is_available():
        info["error"] = "CUDA is not available"
        return info
    info["device"] = torch.cuda.get_device_name(0)
    info["capability"] = list(torch.cuda.get_device_capability(0))
    if run_matmul:
        try:
            left = torch.randn(512, 512, device="cuda")
            product = left @ left
            torch.cuda.synchronize()
            info["matmul"] = float(product.abs().sum()) > 0
        except Exception as exc:
            info["error"] = f"matmul failed: {exc}"
            return info
    info["ok"] = bool(info["matmul"] or not run_matmul)
    return info


def check_tensorrt() -> dict[str, Any]:
    """Report TensorRT Python binding availability."""
    try:
        import tensorrt
    except Exception as exc:
        return {"ok": False, "installed": False, "error": str(exc)}
    return {
        "ok": True,
        "installed": True,
        "version": getattr(tensorrt, "__version__", None),
    }


def check_opencv() -> dict[str, Any]:
    """Report OpenCV version and YuNet support."""
    try:
        import cv2
    except Exception as exc:
        return {"ok": False, "installed": False, "error": str(exc)}
    has_face = hasattr(cv2, "FaceDetectorYN_create") or hasattr(cv2, "FaceDetectorYN")
    return {
        "ok": has_face,
        "installed": True,
        "version": cv2.__version__,
        "face_detector": has_face,
    }


def check_models(paths: dict[str, str]) -> dict[str, Any]:
    """Check configured model and source files and report missing paths."""
    resolved: dict[str, Any] = {}
    for name, raw in paths.items():
        path = Path(raw)
        if not path.is_absolute():
            path = REPO_ROOT / path
        resolved[name] = {"path": str(path), "exists": path.is_file()}
    missing = [name for name, value in resolved.items() if not value["exists"]]
    return {"ok": not missing, "files": resolved, "missing": missing}


def check_runtime() -> dict[str, Any]:
    """Report external tools and the current power sample."""
    sample = tegrastats.sample()
    return {
        "ok": shutil.which("ffmpeg") is not None,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "tegrastats": shutil.which("tegrastats") is not None,
        "nvpmodel": shutil.which("nvpmodel") is not None,
        "power": sample,
    }


def check_network() -> dict[str, Any]:
    """Report the configured Jetson endpoint without exposing the token."""
    network = load_network()
    token = network.auth_token or ""
    return {
        "ok": bool(network.jetson_url),
        "jetson_url": network.jetson_url,
        "token_configured": bool(token and token != "change-me"),
    }


def model_paths() -> dict[str, str]:
    """Return model and sample paths from the active perception config."""
    cfg = load_perception()
    paths = {
        "detector": cfg.detector.weights,
        "classifier": cfg.classifier.weights,
        "pose": cfg.pose.yolo_weights,
        "yunet": cfg.face.yunet_model,
        "sface": cfg.face.sface_model,
    }
    if cfg.camera.type == "file" and cfg.camera.file:
        paths["camera_source"] = cfg.camera.file
    return paths


def gather_checks(run_matmul: bool = True) -> dict[str, Any]:
    """Run all environment checks and return one report."""
    checks = {
        "python": check_python(),
        "torch": check_torch(run_matmul=run_matmul),
        "tensorrt": check_tensorrt(),
        "opencv": check_opencv(),
        "models": check_models(model_paths()),
        "runtime": check_runtime(),
        "network": check_network(),
    }
    return {
        "ok": all(item.get("ok") for item in checks.values()),
        "checks": checks,
    }


def _print_report(report: dict[str, Any]) -> None:
    """Print a compact text report."""
    for name, result in report["checks"].items():
        status = "ok" if result.get("ok") else "FAIL"
        detail = result.get("error") or result.get("version") or result.get("missing") or ""
        print(f"{name}: {status} {detail}".rstrip())
    print(f"overall: {'ok' if report['ok'] else 'FAIL'}")


def main(argv: list[str] | None = None) -> int:
    """Run checks, optionally write JSON, and return a process code."""
    parser = argparse.ArgumentParser(description="Verify the Jetson environment")
    parser.add_argument("--json", action="store_true", help="Print the full JSON report")
    parser.add_argument("--output", default=None, help="Write the JSON report to this path")
    parser.add_argument("--no-matmul", action="store_true", help="Skip the CUDA matmul test")
    args = parser.parse_args(argv)

    report = gather_checks(run_matmul=not args.no_matmul)
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
