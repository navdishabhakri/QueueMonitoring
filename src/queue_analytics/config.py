"""Configuration management: typed defaults + YAML overrides + validation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class KinematicsConfig:
    smooth_window: int = 5          # frames, centred moving average on foot point
    speed_lag_frames: int = 5       # speed = displacement over this many rows
    max_lag_ratio: float = 3.0      # ignore speeds computed across gaps > ratio*lag


@dataclass
class BehaviourConfig:
    slow_speed_bh_s: float = 0.25   # "stationary" if speed < this (body-heights / s)
    min_wait_s: float = 3.0         # must be slow this long in the queue zone to count as waiting
    break_s: float = 1.2            # a fast burst shorter than this does not break a wait
    exit_grace_s: float = 1.0       # must be outside all zones this long to have "left"
    service_min_s: float = 1.0      # must be slow in the service zone this long to count as served
    lost_timeout_s: float = 2.0     # track unseen this long => visit is closed as "lost"


@dataclass
class ZonesConfig:
    # Pixel polygons [[x, y], ...]. Replace with your camera's real regions.
    queue_polygon: list = field(
        default_factory=lambda: [[250, 350], [900, 350], [900, 600], [250, 600]])
    service_polygon: list = field(
        default_factory=lambda: [[900, 350], [1100, 350], [1100, 600], [900, 600]])


@dataclass
class LaneConfig(ZonesConfig):
    lane_id: str = ""
    label: str = ""
    counter_core_polygon: list = field(default_factory=list)


@dataclass
class PersonEvidenceConfig:
    min_confidence: float = 0.0
    min_duration_s: float = 0.0
    min_box_height_px: float = 0.0
    min_height_width_ratio: float = 0.0


@dataclass
class AnalyticsConfig:
    fps: float = 25.0
    kinematics: KinematicsConfig = field(default_factory=KinematicsConfig)
    behaviour: BehaviourConfig = field(default_factory=BehaviourConfig)
    zones: ZonesConfig = field(default_factory=ZonesConfig)
    lanes: list[LaneConfig] = field(default_factory=list)
    person_evidence: PersonEvidenceConfig = field(default_factory=PersonEvidenceConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> "AnalyticsConfig":
        if self.fps <= 0:
            raise ValueError("fps must be > 0")
        if self.kinematics.smooth_window < 1 or self.kinematics.speed_lag_frames < 1:
            raise ValueError("smooth_window and speed_lag_frames must be >= 1")
        for name in ("queue_polygon", "service_polygon"):
            poly = getattr(self.zones, name)
            if len(poly) < 3 or any(len(p) != 2 for p in poly):
                raise ValueError(f"zones.{name} needs >= 3 [x, y] vertices")
        b = self.behaviour
        for key, val in asdict(b).items():
            if val < 0:
                raise ValueError(f"behaviour.{key} must be >= 0")
        ids = [lane.lane_id for lane in self.lanes]
        if len(ids) != len(set(ids)) or any(not lane_id for lane_id in ids):
            raise ValueError("Each lane needs a unique nonempty lane_id")
        for lane in self.lanes:
            for name in ("queue_polygon", "service_polygon", "counter_core_polygon"):
                poly = getattr(lane, name)
                if len(poly) < 3 or any(len(point) != 2 for point in poly):
                    raise ValueError(f"lanes.{lane.lane_id}.{name} needs >= 3 [x, y] vertices")
        if not 0 <= self.person_evidence.min_confidence <= 1 or self.person_evidence.min_duration_s < 0:
            raise ValueError("Person evidence needs confidence in [0,1] and nonnegative duration")
        if self.person_evidence.min_box_height_px < 0 or self.person_evidence.min_height_width_ratio < 0:
            raise ValueError("Person evidence size and aspect thresholds must be nonnegative")
        return self


def merge_into(target: Any, updates: dict) -> Any:
    """Recursively apply a dict of overrides onto a dataclass; unknown keys raise."""
    for key, value in updates.items():
        if not hasattr(target, key):
            raise KeyError(f"Unknown config key: {key!r}")
        current = getattr(target, key)
        if key == "lanes" and isinstance(target, AnalyticsConfig):
            if not isinstance(value, list):
                raise ValueError("lanes must be a list")
            setattr(target, key, [merge_into(LaneConfig(), lane) for lane in value])
        elif is_dataclass(current) and isinstance(value, dict):
            merge_into(current, value)
        else:
            setattr(target, key, value)
    return target


def load_config(path: Optional[str | Path] = None,
                overrides: Optional[dict] = None) -> AnalyticsConfig:
    """Defaults < YAML file < explicit overrides."""
    cfg = AnalyticsConfig()
    if path is not None:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        merge_into(cfg, data)
    if overrides:
        merge_into(cfg, overrides)
    return cfg.validate()
