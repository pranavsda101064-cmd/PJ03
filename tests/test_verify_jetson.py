"""Tests for the Jetson environment verification script."""

from __future__ import annotations

import json

from scripts import verify_jetson as verify


def test_check_python_accepts_supported_versions():
    assert verify.check_python((3, 10, 0))["ok"] is True
    assert verify.check_python((3, 12, 3))["ok"] is True
    assert verify.check_python((3, 13, 9))["ok"] is True


def test_check_python_rejects_old_and_new_versions():
    assert verify.check_python((3, 9, 0))["ok"] is False
    assert verify.check_python((3, 14, 0))["ok"] is False


def test_check_models_reports_missing(tmp_path):
    present = tmp_path / "present.pt"
    present.write_bytes(b"x")
    report = verify.check_models({"present": str(present), "missing": str(tmp_path / "missing.pt")})
    assert report["ok"] is False
    assert report["files"]["present"]["exists"] is True
    assert report["missing"] == ["missing"]


def test_main_writes_json_report(monkeypatch, tmp_path):
    report = {"ok": True, "checks": {"python": {"ok": True, "version": "3.12.3"}}}
    monkeypatch.setattr(verify, "gather_checks", lambda run_matmul=True: report)
    target = tmp_path / "verify.json"
    code = verify.main(["--json", "--output", str(target)])
    assert code == 0
    assert json.loads(target.read_text(encoding="utf-8"))["ok"] is True


def test_main_returns_failure_for_bad_report(monkeypatch):
    report = {"ok": False, "checks": {"torch": {"ok": False, "error": "no cuda"}}}
    monkeypatch.setattr(verify, "gather_checks", lambda run_matmul=True: report)
    assert verify.main(["--no-matmul"]) == 1
