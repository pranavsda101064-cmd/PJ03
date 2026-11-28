"""Offline enforcement tests."""

from __future__ import annotations

import os

from common.config import load_brain


def test_brain_package_enforces_offline_env():
    import brain  # noqa: F401

    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    assert os.environ.get("HF_HUB_DISABLE_TELEMETRY") == "1"


def test_audio_input_gain_default():
    assert load_brain().audio.input_gain == 10.0


def test_perception_enforces_yolo_offline():
    import perception  # noqa: F401

    assert os.environ.get("YOLO_OFFLINE") == "1"
