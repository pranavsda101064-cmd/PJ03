"""Railway-specific config for Elephant Crossing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from common.config import load_yaml


class RailwayAlertsConfig(BaseModel):
    min_conf: float = 0.35
    consecutive_frames: int = 3
    cooldown_s: float = 10.0
    risk_high_when: list[str] = Field(default_factory=lambda: ["elephant_on_track", "train_approaching"])


class RailwayCalibrationConfig(BaseModel):
    enabled: bool = False
    pixels_per_meter: float | None = None
    homography: list[list[float]] | None = None


class RailwayConfig(BaseModel):
    name: str = "Elephant Crossing"
    track_zone: list[list[float]] = Field(default_factory=list)
    danger_zone: list[list[float]] = Field(default_factory=list)
    approach_zone: list[list[float]] = Field(default_factory=list)
    train_axis: list[list[float]] = Field(default_factory=list)
    calibration: RailwayCalibrationConfig = Field(default_factory=RailwayCalibrationConfig)
    alerts: RailwayAlertsConfig = Field(default_factory=RailwayAlertsConfig)
    classes: dict[str, str] = Field(default_factory=lambda: {"elephant": "elephant", "train": "train", "person": "person"})


class RailwayFile(BaseModel):
    railway: RailwayConfig = Field(default_factory=RailwayConfig)


def load_railway(path: str | Path = "configs/railway.yaml") -> RailwayConfig:
    data = load_yaml(path)
    return RailwayFile.model_validate(data).railway
