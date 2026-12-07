"""Queue analytics engine: tracks -> customer records, queue length, waiting times."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .classifier import add_motion_labels
from .config import AnalyticsConfig
from .kinematics import compute_kinematics
from .io import validate_tracks
from .state_machine import CustomerRecord, CustomerStateMachine, State
from .zones import Zones

RECORD_COLUMNS = [f for f in CustomerRecord.__dataclass_fields__]


@dataclass
class AnalysisResult:
    records: pd.DataFrame          # one row per customer visit
    features: pd.DataFrame         # per-frame kinematics + zone membership
    queue_timeline: pd.DataFrame   # frame, time_s, queue_length, in_queue_zone
    summary: dict
    config: AnalyticsConfig
    lane_timelines: Optional[pd.DataFrame] = None


def _process_track(grp: pd.DataFrame, cfg: AnalyticsConfig, last_frame: int) -> list[CustomerRecord]:
    fps, lost_f = cfg.fps, int(round(cfg.behaviour.lost_timeout_s * cfg.fps))
    tid = int(grp["track_id"].iloc[0])
    frames = grp["frame"].to_numpy()
    in_q, in_s = grp["in_queue"].to_numpy(), grp["in_service"].to_numpy()
    slow = grp["slow"].to_numpy()

    records: list[CustomerRecord] = []
    visit = 0
    sm = CustomerStateMachine(tid, visit, fps, cfg.behaviour)
    prev: Optional[int] = None
    served_outside_since: Optional[int] = None
    served_left = False
    exit_grace = int(round(cfg.behaviour.exit_grace_s * fps))
    for i, f in enumerate(frames):
        if prev is not None and f - prev > lost_f:        # long detection gap => close visit
            rec = sm.finalize(end_of_data=False)
            records += [rec] if rec else []
            visit += 1
            sm = CustomerStateMachine(tid, visit, fps, cfg.behaviour)
            served_outside_since, served_left = None, False
        inside = bool(in_q[i] or in_s[i])
        if sm.state is State.SERVED:
            if not inside:
                if served_outside_since is None:
                    served_outside_since = int(f)
                if f - served_outside_since >= exit_grace:
                    served_left = True
            elif not served_left:
                served_outside_since = None
        # Abandoned/passersby have already been seen leaving. A served customer
        # must first leave both zones; remaining at the counter is one visit.
        reentered = inside and (sm.state in (State.PASSERBY, State.ABANDONED)
                                or (sm.state is State.SERVED and served_left))
        if reentered:
            visit += 1
            sm = CustomerStateMachine(tid, visit, fps, cfg.behaviour)
            served_outside_since, served_left = None, False
        sm.update(int(f), bool(in_q[i]), bool(in_s[i]), slow[i])
        rec = sm.take_record()
        if rec:
            records.append(rec)
        prev = int(f)
    # A brief missed detection at the clip boundary is censored, not a lost visit.
    rec = sm.finalize(end_of_data=(prev is not None and last_frame - prev <= lost_f))
    if rec:
        records.append(rec)
    return records


def queue_length_timeline(records: pd.DataFrame, features: pd.DataFrame, fps: float) -> pd.DataFrame:
    f0, f1 = int(features["frame"].min()), int(features["frame"].max())
    diff = np.zeros(f1 - f0 + 2, dtype=int)
    if len(records):
        w = records.dropna(subset=["wait_start_frame", "wait_end_frame"])
        # Direct service has a zero-duration wait; it must not create a queue peak.
        w = w[w["wait_end_frame"] > w["wait_start_frame"]]
        for s, e in zip(w["wait_start_frame"].astype(int), w["wait_end_frame"].astype(int)):
            diff[s - f0] += 1
            diff[e - f0 + 1] -= 1
    frames = np.arange(f0, f1 + 1)
    in_zone = features.groupby("frame")["in_queue"].sum().reindex(frames, fill_value=0)
    return pd.DataFrame({"frame": frames, "time_s": (frames - f0) / fps,
                         "queue_length": np.cumsum(diff)[:-1],
                         "in_queue_zone": in_zone.to_numpy()})


def summarise(records: pd.DataFrame, timeline: pd.DataFrame, n_tracks: int) -> dict:
    count = lambda o: int((records["outcome"] == o).sum()) if len(records) else 0  # noqa: E731
    served = records[records["outcome"] == "served"] if len(records) else records
    aband = records[records["outcome"] == "abandoned"] if len(records) else records
    n_s, n_a = count("served"), count("abandoned")
    nanf = lambda x: None if pd.isna(x) else float(x)  # noqa: E731
    return {
        "n_tracks": n_tracks, "n_visits": int(len(records)),
        "n_served": n_s, "n_abandoned": n_a, "n_passerby": count("passerby"),
        "n_in_queue": count("in_queue"), "n_lost": count("lost"),
        "n_unresolved": count("unresolved"),
        "mean_wait_served_s": nanf(served["wait_time_s"].mean()) if n_s else None,
        "median_wait_served_s": nanf(served["wait_time_s"].median()) if n_s else None,
        "max_wait_s": nanf(records["wait_time_s"].max()) if len(records) else None,
        "mean_wait_abandoned_s": nanf(aband["wait_time_s"].mean()) if n_a else None,
        "abandonment_rate": (n_a / (n_s + n_a)) if (n_s + n_a) else None,
        "max_queue_length": int(timeline["queue_length"].max()),
        "mean_queue_length": float(timeline["queue_length"].mean()),
        "duration_s": float(timeline["time_s"].max()),
    }


def analyze_tracks(tracks: pd.DataFrame, cfg: Optional[AnalyticsConfig] = None,
                   end_frame: Optional[int] = None) -> AnalysisResult:
    """Run the full Phase 8 pipeline on MOT-format tracks."""
    cfg = (cfg or AnalyticsConfig()).validate()
    tracks = validate_tracks(tracks)
    if cfg.lanes:
        from .lanes import analyze_lanes
        return analyze_lanes(tracks, cfg, end_frame)
    zones = Zones.from_config(cfg.zones)

    feats = compute_kinematics(tracks, cfg.fps, cfg.kinematics, zones.service_point)
    feats = add_motion_labels(feats, cfg.behaviour)
    in_q, in_s = zones.membership(feats[["sx", "sy"]].to_numpy())
    feats["in_queue"], feats["in_service"] = in_q, in_s

    last_frame = int(feats["frame"].max())
    if end_frame is not None:
        if end_frame < last_frame:
            raise ValueError("end_frame cannot precede the final track observation")
        last_frame = int(end_frame)
    records: list[CustomerRecord] = []
    for _, grp in feats.groupby("track_id", sort=True):
        records += _process_track(grp, cfg, last_frame)

    rec_df = pd.DataFrame([r.to_dict() for r in records], columns=RECORD_COLUMNS)
    timeline = queue_length_timeline(rec_df, feats, cfg.fps)
    summary = summarise(rec_df, timeline, feats["track_id"].nunique())
    return AnalysisResult(rec_df, feats, timeline, summary, cfg)
