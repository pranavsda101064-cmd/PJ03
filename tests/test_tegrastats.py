"""Tests for the Jetson tegrastats parser."""

from __future__ import annotations

from common import tegrastats

SAMPLE = (
    "RAM 2548/7620MB (lfb 5x4MB) SWAP 0/3810MB (cached 0MB) "
    "CPU [12%@1728,8%@1728,4%@1728,3%@1728,2%@1728,1%@1728] "
    "EMC_FREQ 0% GR3D_FREQ 45% "
    "CPU@56.5C SOC0@54.5C GPU@55.5C tj@56.5C "
    "VDD_IN 5120mW/5120mW VDD_CPU_GPU_CV 1200mW/1200mW"
)


def test_parse_sample_reads_known_fields():
    result = tegrastats.parse_sample(SAMPLE)
    assert result["available"] is True
    assert result["ram_used_mb"] == 2548.0
    assert result["ram_total_mb"] == 7620.0
    assert result["ram_percent"] == 33.4
    assert result["gpu_util_percent"] == 45.0
    assert result["gpu_temp_c"] == 55.5
    assert result["cpu_temp_c"] == 56.5
    assert result["soc_temp_c"] == 54.5
    assert result["tj_temp_c"] == 56.5
    assert result["power_mw"] == 5120.0
    assert result["power_w"] == 5.12
    assert result["raw"] == SAMPLE


LOWERCASE = (
    "RAM 1000/8000MB GR3D_FREQ 25% "
    "cpu@55.0C gpu@60.0C soc0@50.0C tj@58.0C "
    "VDD_IN 3500mW/3500mW"
)


def test_parse_lowercase_temperatures():
    result = tegrastats.parse_sample(LOWERCASE)
    assert result["cpu_temp_c"] == 55.0
    assert result["gpu_temp_c"] == 60.0
    assert result["soc_temp_c"] == 50.0
    assert result["tj_temp_c"] == 58.0
    assert result["power_w"] == 3.5


def test_parse_sample_handles_missing_fields():
    result = tegrastats.parse_sample("RAM 100/200MB")
    assert result["ram_used_mb"] == 100.0
    assert result["ram_total_mb"] == 200.0
    assert "gpu_util_percent" not in result
    assert "power_mw" not in result


def test_sample_reports_missing_tool(monkeypatch):
    monkeypatch.setattr(tegrastats.shutil, "which", lambda _: None)
    result = tegrastats.sample()
    assert result["available"] is False
    assert "not found" in result["error"]
