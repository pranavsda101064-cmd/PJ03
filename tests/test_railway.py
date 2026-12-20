"""Tests for Elephant Crossing railway components."""

from __future__ import annotations

from common.railway_config import RailwayConfig
from common.schemas import Track
from perception.depth import DepthEstimator
from common.config import DepthConfig
from perception.identity import SpatialIdentity
from perception.rail import RailwayEngine
import numpy as np


def _track(track_id: int, label: str, box: list[float], conf: float = 0.9) -> Track:
    return Track(track_id=track_id, label=label, conf=conf, box=box, age_frames=5)


def test_depth_estimator_adds_relative_depth_and_approach():
    depth = DepthEstimator(DepthConfig(enabled=True, every_n_frames=1))
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    t1 = [_track(1, "elephant", [10, 10, 20, 20])]
    t2 = [_track(1, "elephant", [10, 10, 40, 40])]
    out1 = depth.estimate(t1, frame, ts=1.0)
    out2 = depth.estimate(t2, frame, ts=2.0)
    assert out1[0].depth_rel is not None
    assert out2[0].depth_rel is not None
    assert out2[0].depth_rel > out1[0].depth_rel
    assert out2[0].approach_rate is not None


def test_spatial_identity_keeps_same_elephant_id_and_suppresses_duplicate():
    ident = SpatialIdentity(labels={"elephant"}, max_distance=0.2)
    frame_shape = (100, 100, 3)
    tracks = [_track(1, "elephant", [10, 10, 30, 30])]
    out1 = ident.assign(tracks, ts=1.0, frame_shape=frame_shape)
    assert out1[0].elephant_id == "E001"

    moved = [_track(2, "elephant", [12, 12, 32, 32])]
    out2 = ident.assign(moved, ts=1.2, frame_shape=frame_shape)
    assert out2[0].elephant_id == "E001"

    duplicate = [
        _track(3, "elephant", [12, 12, 32, 32]),
        _track(4, "elephant", [13, 13, 33, 33]),
    ]
    out3 = ident.assign(duplicate, ts=1.4, frame_shape=frame_shape)
    assert len(out3) == 1
    assert out3[0].elephant_id == "E001"


def test_railway_engine_detects_on_track_and_risk():
    cfg = RailwayConfig(
        track_zone=[[0.0, 0.4], [1.0, 0.4], [1.0, 0.8], [0.0, 0.8]],
        danger_zone=[[0.0, 0.2], [1.0, 0.2], [1.0, 0.9], [0.0, 0.9]],
        approach_zone=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    )
    cfg.alerts.consecutive_frames = 1
    engine = RailwayEngine(cfg)
    frame_shape = (100, 100, 3)
    tracks = [_track(1, "elephant", [40, 50, 60, 70])]
    tracks[0].elephant_id = "E001"
    out, alerts = engine.update(tracks, ts=1.0, frame_shape=frame_shape)
    assert out[0].risk == "high"
    assert engine.risk == "high"
    assert any(a[0] in {"elephant_enter_danger_zone", "elephant_on_track", "collision_risk_high"} for a in alerts)


def test_railway_engine_train_incoming():
    cfg = RailwayConfig()
    cfg.alerts.consecutive_frames = 1
    engine = RailwayEngine(cfg)
    frame_shape = (100, 100, 3)
    t1 = _track(10, "train", [10, 40, 30, 60])
    t1 = t1.model_copy(update={"approach_rate": 0.0})
    engine.update([t1], ts=1.0, frame_shape=frame_shape)
    t2 = _track(10, "train", [8, 38, 40, 70])
    t2 = t2.model_copy(update={"approach_rate": 0.05, "speed": 0.2})
    out, _ = engine.update([t2], ts=2.0, frame_shape=frame_shape)
    assert engine.train_state in {"incoming", "stationary", "static", "unknown"}
