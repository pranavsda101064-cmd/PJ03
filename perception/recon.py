"""Hardware and software reconnaissance for the perception node."""

from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

from common import tegrastats

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "docs" / "recon.json"


def _run(cmd: list[str], timeout: float = 10.0) -> str | None:
    """Run a command and return stdout if it succeeds."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _which(name: str) -> str | None:
    """Return the resolved path of an executable if present."""
    return shutil.which(name)


def _to_float(value: str) -> float | None:
    """Parse a float, returning None on failure."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _os_info() -> dict[str, Any]:
    """Collect operating system details."""
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
    }


def _cpu_info() -> dict[str, Any]:
    """Collect CPU details."""
    freq = psutil.cpu_freq()
    return {
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "freq_mhz": round(freq.current, 1) if freq else None,
    }


def _memory_info() -> dict[str, Any]:
    """Collect system RAM details in MB."""
    mem = psutil.virtual_memory()
    return {
        "total_mb": round(mem.total / (1024 * 1024), 1),
        "available_mb": round(mem.available / (1024 * 1024), 1),
        "percent_used": mem.percent,
    }


def _disk_info(path: Path = REPO_ROOT) -> dict[str, Any]:
    """Collect free disk space for the repository drive."""
    usage = shutil.disk_usage(path)
    return {
        "path": str(path),
        "total_gb": round(usage.total / (1024**3), 2),
        "free_gb": round(usage.free / (1024**3), 2),
        "used_gb": round(usage.used / (1024**3), 2),
    }


def _nvidia_info() -> dict[str, Any]:
    """Collect GPU details and CUDA version from nvidia-smi."""
    info: dict[str, Any] = {
        "nvidia_smi": _which("nvidia-smi") is not None,
        "cuda_version": None,
        "gpus": [],
    }
    if not info["nvidia_smi"]:
        return info
    query = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if query:
        for line in query.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 4:
                info["gpus"].append(
                    {
                        "name": parts[0],
                        "memory_total_mb": _to_float(parts[1]),
                        "memory_free_mb": _to_float(parts[2]),
                        "driver": parts[3],
                    }
                )
    header = _run(["nvidia-smi"])
    if header:
        match = re.search(r"CUDA Version:\s*([0-9.]+)", header)
        if match:
            info["cuda_version"] = match.group(1)
    return info


def _torch_info() -> dict[str, Any]:
    """Report torch and CUDA availability when torch is installed."""
    try:
        import torch
    except Exception:
        return {"installed": False, "cuda_available": None, "torch_cuda": None, "device_count": 0}
    return {
        "installed": True,
        "version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda": getattr(torch.version, "cuda", None),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }


def _tensorrt_info() -> dict[str, Any]:
    """Report TensorRT availability when the package is installed."""
    try:
        import tensorrt
    except Exception:
        return {"installed": False, "version": None}
    return {"installed": True, "version": getattr(tensorrt, "__version__", None)}


def _power_info() -> dict[str, Any]:
    """Collect Jetson power mode and tegrastats sample when available."""
    info: dict[str, Any] = {
        "tegrastats": tegrastats.sample(),
        "nvpmodel": _run(["nvpmodel", "-q"]) if _which("nvpmodel") else None,
        "battery": None,
    }
    battery = psutil.sensors_battery()
    if battery is not None:
        info["battery"] = {"percent": battery.percent, "plugged": battery.power_plugged}
    return info


def _jetson_info() -> dict[str, Any]:
    """Report JetPack details and power mode on a Jetson board."""
    tegra = Path("/etc/nv_tegra_release")
    info: dict[str, Any] = {
        "nvidia_smi": _which("nvidia-smi") is not None,
        "tegrastats": _which("tegrastats") is not None,
        "nvpmodel": _which("nvpmodel") is not None,
        "jetpack": None,
        "power_mode": None,
    }
    if tegra.is_file():
        info["jetpack"] = tegra.read_text(encoding="utf-8", errors="replace").strip()
    if info["nvpmodel"]:
        info["power_mode"] = _run(["nvpmodel", "-q"])
    return info


def gather_info() -> dict[str, Any]:
    """Collect all reconnaissance fields into one JSON serializable dict."""
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "os": _os_info(),
        "cpu": _cpu_info(),
        "memory": _memory_info(),
        "disk": _disk_info(),
        "gpu": _nvidia_info(),
        "power": _power_info(),
        "torch": _torch_info(),
        "tensorrt": _tensorrt_info(),
        "jetson": _jetson_info(),
        "tools": {
            "nvidia_smi": _which("nvidia-smi") is not None,
            "tegrastats": _which("tegrastats") is not None,
            "nvpmodel": _which("nvpmodel") is not None,
            "ffmpeg": _which("ffmpeg") is not None,
        },
        "ollama": _which("ollama") is not None,
    }


def write_recon(path: str | Path = DEFAULT_OUT) -> Path:
    """Collect reconnaissance data and write it as JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(gather_info(), indent=2), encoding="utf-8")
    return target


def main() -> int:
    """Write docs/recon.json and print the result."""
    target = write_recon()
    print(target.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
