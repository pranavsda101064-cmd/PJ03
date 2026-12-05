"""Parse NVIDIA Jetson tegrastats samples for benchmarks and recon."""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Any

_NUMBER = r"([0-9]+(?:\.[0-9]+)?)"


def _float(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text)
    if match is None:
        return None
    try:
        return float(match.group(1))
    except (TypeError, ValueError):
        return None


def parse_sample(line: str) -> dict[str, Any]:
    """Parse one tegrastats line into numeric fields."""
    result: dict[str, Any] = {"available": True, "raw": line.strip()}
    ram = re.search(rf"RAM\s+{_NUMBER}/{_NUMBER}MB", line)
    if ram:
        used = float(ram.group(1))
        total = float(ram.group(2))
        result["ram_used_mb"] = round(used, 1)
        result["ram_total_mb"] = round(total, 1)
        result["ram_percent"] = round((used / total) * 100.0, 1) if total > 0 else None
    swap = re.search(rf"SWAP\s+{_NUMBER}/{_NUMBER}MB", line)
    if swap:
        result["swap_used_mb"] = round(float(swap.group(1)), 1)
        result["swap_total_mb"] = round(float(swap.group(2)), 1)
    gpu_util = _float(r"GR3D_FREQ\s+" + _NUMBER + r"%", line)
    if gpu_util is not None:
        result["gpu_util_percent"] = gpu_util
    emc = _float(r"EMC_FREQ\s+" + _NUMBER + r"%", line)
    if emc is not None:
        result["emc_freq_percent"] = emc
    for key, pattern in (
        ("gpu_temp_c", r"(?i)GPU@"),
        ("cpu_temp_c", r"(?i)CPU@"),
        ("soc_temp_c", r"(?i)SOC0@"),
        ("soc1_temp_c", r"(?i)SOC1@"),
        ("tj_temp_c", r"(?i)tj@"),
    ):
        value = _float(pattern + _NUMBER + r"C", line)
        if value is not None:
            result[key] = value
    power = _float(r"VDD_IN\s+" + _NUMBER + r"mW", line)
    if power is not None:
        result["power_mw"] = round(power, 1)
        result["power_w"] = round(power / 1000.0, 3)
    return result


def sample(timeout_s: float = 2.0) -> dict[str, Any]:
    """Read the first tegrastats line, or report that it is unavailable."""
    exe = shutil.which("tegrastats")
    if exe is None:
        return {"available": False, "error": "tegrastats not found"}
    try:
        process = subprocess.Popen(
            [exe, "--interval", "1000"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
    except OSError as exc:
        return {"available": False, "error": str(exc)}
    try:
        line = process.stdout.readline() if process.stdout is not None else ""
    finally:
        process.terminate()
        try:
            process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=timeout_s)
    if not line.strip():
        return {"available": False, "error": "no tegrastats output"}
    return parse_sample(line)
