import numpy as np
import pandas as pd

from queue_analytics.config import KinematicsConfig
from queue_analytics.kinematics import compute_kinematics


def _track(vx_px_per_frame, n=50, h=200.0, fps=25):
    frames = np.arange(1, n + 1)
    x = 100 + vx_px_per_frame * frames
    return pd.DataFrame({"frame": frames, "track_id": 1, "x": x - 40, "y": 300 - h + 0.0,
                         "w": 80.0, "h": h, "conf": 1.0})


def test_speed_in_pixels_and_body_heights():
    df = compute_kinematics(_track(6.4), 25, KinematicsConfig(), (1000, 300))
    row = df.iloc[30]
    assert abs(row.speed_px_s - 160) < 1.0           # 6.4 px/frame * 25 fps
    assert abs(row.speed_bh_s - 0.8) < 0.01          # 160 / 200


def test_stationary_speed_is_zero():
    df = compute_kinematics(_track(0.0), 25, KinematicsConfig(), (1000, 300))
    assert df.iloc[30].speed_bh_s < 1e-6


def test_direction_towards_service_point():
    right = compute_kinematics(_track(5.0), 25, KinematicsConfig(), (2000, 300)).iloc[30]
    left = compute_kinematics(_track(-5.0), 25, KinematicsConfig(), (2000, 300)).iloc[30]
    assert right.toward_cos > 0.99 and left.toward_cos < -0.99


def test_gap_masks_speed():
    t = _track(5.0)
    t = t[(t.frame < 20) | (t.frame > 40)]            # 20-frame gap
    df = compute_kinematics(t, 25, KinematicsConfig(speed_lag_frames=5), None)
    after_gap = df[df.frame == 41].iloc[0]
    assert np.isnan(after_gap.speed_bh_s)
