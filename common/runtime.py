"""Runtime and platform detection for laptop and Jetson deployments."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RuntimeInfo:
    """Detected platform details used to select a config profile."""

    machine: str
    system: str
    python: str
    is_jetson: bool
    jetpack: str | None = None
    cuda: str | None = None
    tensorrt: str | None = None
    tools: dict[str, bool] = field(default_factory=dict)

    @property
    def profile(self) -> str:
        """Return the default config profile for this machine."""
        return "jetson" if self.is_jetson else "laptop"


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _command_version(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=8)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    output = (result.stdout or result.stderr).strip()
    return output.splitlines()[0] if output else None


def is_jetson() -> bool:
    """Return True when running on an NVIDIA Jetson board."""
    if Path("/etc/nv_tegra_release").is_file():
        return True
    model = _read("/proc/device-tree/model") or ""
    return "nvidia" in model.lower() or "jetson" in model.lower()


def _jetpack() -> str | None:
    return _read("/etc/nv_tegra_release")


def _cuda() -> str | None:
    version_file = Path("/usr/local/cuda/version.json")
    if version_file.is_file():
        text = _read(str(version_file)) or ""
        try:
            import json

            return str(json.loads(text).get("cuda", {}).get("version") or "") or None
        except Exception:
            pass
    line = _command_version(["nvcc", "--version"])
    if line and "release" in line.lower():
        return line
    try:
        import torch

        version = getattr(torch.version, "cuda", None)
        if version:
            return str(version)
    except Exception:
        pass
    return None


def _tensorrt() -> str | None:
    try:
        import importlib.util

        if importlib.util.find_spec("tensorrt") is None:
            return None
        import tensorrt

        return str(getattr(tensorrt, "__version__", "installed"))
    except Exception:
        return None


def detect_runtime() -> RuntimeInfo:
    """Collect platform and accelerator details."""
    jetson = is_jetson()
    tools = {
        "nvpmodel": shutil.which("nvpmodel") is not None,
        "tegrastats": shutil.which("tegrastats") is not None,
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "gst_launch": shutil.which("gst-launch-1.0") is not None,
    }
    return RuntimeInfo(
        machine=platform.machine(),
        system=platform.system(),
        python=sys.version.split()[0],
        is_jetson=jetson,
        jetpack=_jetpack() if jetson else None,
        cuda=_cuda() if jetson else None,
        tensorrt=_tensorrt() if jetson else None,
        tools=tools,
    )


def selected_profile(explicit: str | None = None) -> str:
    """Return the active profile, honoring PJ03_PROFILE=auto."""
    value = (explicit or os.environ.get("PJ03_PROFILE") or "auto").strip().lower()
    if value in {"", "auto"}:
        return detect_runtime().profile
    return value


def summary(info: RuntimeInfo | None = None) -> dict[str, Any]:
    """Return a JSON-friendly runtime summary."""
    item = info or detect_runtime()
    return {
        "machine": item.machine,
        "system": item.system,
        "python": item.python,
        "is_jetson": item.is_jetson,
        "jetpack": item.jetpack,
        "cuda": item.cuda,
        "tensorrt": item.tensorrt,
        "profile": item.profile,
        "tools": item.tools,
    }
