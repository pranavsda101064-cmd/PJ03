"""Tests for the reconnaissance module."""

from __future__ import annotations

import json

from perception import recon


def test_gather_info_has_expected_sections():
    info = recon.gather_info()
    for key in ("timestamp", "python", "os", "cpu", "memory", "disk", "gpu", "power", "tools"):
        assert key in info
    assert "gpus" in info["gpu"]
    assert "tegrastats" in info["power"]
    assert "physical_cores" in info["cpu"]


def test_power_info_uses_tegrastats(monkeypatch):
    monkeypatch.setattr(
        recon.tegrastats,
        "sample",
        lambda: {"available": True, "power_w": 5.0},
    )
    info = recon.gather_info()
    assert info["power"]["tegrastats"]["power_w"] == 5.0


def test_gather_info_is_json_serializable():
    info = recon.gather_info()
    payload = json.dumps(info)
    assert json.loads(payload)["timestamp"] == info["timestamp"]


def test_write_recon(tmp_path):
    target = recon.write_recon(tmp_path / "recon.json")
    assert target.is_file()
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["os"]["system"]
    assert data["disk"]["free_gb"] >= 0
