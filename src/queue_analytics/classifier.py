"""Rule-based frame-level motion classification (Phase 8).

Turns continuous kinematics into discrete labels the state machine can reason about:
  * slow flag      : stationary / shuffling (waiting-like) vs walking (passing-like)
  * motion label   : stationary, approaching, receding, lateral
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .config import BehaviourConfig

STATIONARY, APPROACHING, RECEDING, LATERAL, UNKNOWN = (
    "stationary", "approaching", "receding", "lateral", "unknown")


def slow_flag(speed_bh_s: float, cfg: BehaviourConfig) -> Optional[bool]:
    """True = waiting-like, False = walking, None = speed not available."""
    if speed_bh_s is None or np.isnan(speed_bh_s):
        return None
    return bool(speed_bh_s < cfg.slow_speed_bh_s)


def add_motion_labels(df: pd.DataFrame, cfg: BehaviourConfig,
                      cos_threshold: float = 0.5) -> pd.DataFrame:
    """Vectorised motion label + slow flag columns ('slow' uses object dtype: True/False/None)."""
    out = df.copy()
    spd, cos = out["speed_bh_s"], out["toward_cos"]
    known = spd.notna()
    stationary = known & (spd < cfg.slow_speed_bh_s)
    moving = known & ~stationary
    out["motion"] = np.select(
        [~known, stationary, moving & (cos > cos_threshold), moving & (cos < -cos_threshold)],
        [UNKNOWN, STATIONARY, APPROACHING, RECEDING], default=LATERAL)
    slow = np.empty(len(out), dtype=object)
    slow[:] = None
    slow[stationary.to_numpy()] = True
    slow[moving.to_numpy()] = False
    out["slow"] = slow
    return out
