"""Tests for WhatsApp alert formatting/logging, train speed, and cross-camera identity."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common.railway_config import RailwayConfig
from common.schemas import Track
from common.whatsapp import WhatsAppNotifier, format_alert_message
from perception.identity import SpatialIdentity, format_display_id
from perception.rail import RailwayEngine


def test_whatsapp_dry_run_and_cooldown(tmp_path: Path) -> None:
    cfg_path = tmp_path / "whatsapp.yaml"
    log_path = tmp_path / "alerts.jsonl"
    cfg_path.write_text(
        f"whatsapp:\n  enabled: false\n  provider: dry_run\n  cooldown_s: 30\n  log_path: {log_path.as_posix()}\n",
        encoding="utf-8",
    )
    notifier = WhatsAppNotifier(cfg_path)
    assert notifier.should_notify("elephant_on_track", "E001") is True
    assert notifier.should_notify("elephant_on_track", "E001") is False
    msg = format_alert_message(
        "elephant_on_track",
        {"elephant_id": "E001", "elephants": 2, "elephants_on_track": 1, "train_state": "incoming", "train_speed_kmh": 72.5},
        zone="track_zone",
    )
    assert "E001" in msg
    assert "72.5 km/h" in msg
    rec = notifier.send(msg, event_type="elephant_on_track", detail={"elephant_id": "E001"})
    assert rec["status"] == "logged_dry_run"
    assert len(notifier.history(10)) == 1


def test_train_speed_estimation() -> None:
    cfg = RailwayConfig(
        track_zone=[[0.1, 0.4], [0.9, 0.4], [0.9, 0.8], [0.1, 0.8]],
        danger_zone=[[0.05, 0.3], [0.95, 0.3], [0.95, 0.9], [0.05, 0.9]],
        approach_zone=[[0.0, 0.1], [1.0, 0.1], [1.0, 0.95], [0.0, 0.95]],
    )
    engine = RailwayEngine(cfg)
    t1 = Track(track_id=10, label="train", conf=0.9, box=[100.0, 200.0, 260.0, 360.0])
    out1, _ = engine.update([t1], ts=1.0, frame_shape=(480, 640, 3))
    t2 = Track(track_id=10, label="train", conf=0.9, box=[220.0, 200.0, 380.0, 360.0])
    out2, _ = engine.update([t2], ts=1.5, frame_shape=(480, 640, 3))
    assert out1[0].label == "train"
    assert out2[0].speed > 10.0
    assert engine.train_speed_kmh > 10.0
    assert "km/h" in (out2[0].behaviour or "")


def test_format_display_id_and_overlap_suppression() -> None:
    assert format_display_id("E001") == "ID 1"
    assert format_display_id("E010") == "ID 10"
    ident = SpatialIdentity(labels={"elephant"})
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    t1 = Track(track_id=1, label="elephant", conf=0.92, box=[20.0, 20.0, 120.0, 140.0])
    t2 = Track(track_id=2, label="elephant", conf=0.61, box=[25.0, 24.0, 118.0, 138.0])
    out = ident.assign([t1, t2], ts=1.0, frame_shape=frame.shape, frame=frame, camera_id="cam1")
    assert len(out) == 1
    assert out[0].elephant_id == "E001"
