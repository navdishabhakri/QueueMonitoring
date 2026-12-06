"""Per-track movement features: smoothed foot point, speed, heading (Phase 8)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .config import KinematicsConfig


def compute_kinematics(tracks: pd.DataFrame, fps: float, cfg: KinematicsConfig,
                       service_point: Optional[tuple[float, float]] = None) -> pd.DataFrame:
    """Add foot point, smoothed foot point, speed and heading columns.

    * foot point = bottom-centre of the box (where the person touches the floor).
    * speed_px_s : pixels per second, displacement over `speed_lag_frames` rows.
    * speed_bh_s : speed in *body heights* per second (speed_px_s / box height). Dividing by
      the box height makes one threshold work for people near and far from the camera.
    * heading_deg: direction of motion, image coordinates (y points down).
    * toward_cos : cosine between motion direction and the direction to the service point
      (+1 = walking straight at the counter, -1 = walking away).

    Smoothing is a *centred* window, i.e. offline analysis. For a live system use a
    trailing window instead (adds latency, same logic).
    """
    df = tracks.sort_values(["track_id", "frame"]).reset_index(drop=True).copy()
    df["foot_x"] = df["x"] + df["w"] / 2.0
    df["foot_y"] = df["y"] + df["h"]

    grp = df.groupby("track_id", sort=False)
    for col, name in (("foot_x", "sx"), ("foot_y", "sy"), ("h", "sh")):
        df[name] = grp[col].transform(
            lambda s: s.rolling(cfg.smooth_window, center=True, min_periods=1).mean())

    grp = df.groupby("track_id", sort=False)
    k = cfg.speed_lag_frames
    px, py = grp["sx"].shift(k), grp["sy"].shift(k)
    dframes = df["frame"] - grp["frame"].shift(k)
    dx, dy = df["sx"] - px, df["sy"] - py
    dist = np.hypot(dx, dy)

    speed = dist / (dframes / fps)
    speed[dframes > cfg.max_lag_ratio * k] = np.nan  # lag spans a detection gap
    df["speed_px_s"] = speed
    df["speed_bh_s"] = speed / df["sh"]
    df["heading_deg"] = np.degrees(np.arctan2(dy, dx))

    if service_point is not None:
        vx, vy = service_point[0] - px, service_point[1] - py
        denom = dist * np.hypot(vx, vy)
        with np.errstate(divide="ignore", invalid="ignore"):
            df["toward_cos"] = np.where(denom > 1e-9, (dx * vx + dy * vy) / denom, np.nan)
    else:
        df["toward_cos"] = np.nan
    return df
