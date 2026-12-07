"""Independent checkout lanes with buffered counter entry and temporal confirmation."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .analytics import AnalysisResult, RECORD_COLUMNS, _process_track, queue_length_timeline, summarise
from .classifier import add_motion_labels
from .config import AnalyticsConfig, LaneConfig, ZonesConfig
from .kinematics import compute_kinematics
from .zones import points_in_polygon


def supported_person_tracks(features: pd.DataFrame, cfg: AnalyticsConfig) -> np.ndarray:
    """Require sustained high scores before admitting a track to lane statistics.

    After admission, low-score continuation remains useful during occlusion.
    A long lost-track gap requires fresh evidence. This is a confidence filter,
    not proof that a detector prediction is a person.
    """
    evidence = cfg.person_evidence
    if (evidence.min_confidence == 0 and evidence.min_duration_s == 0
            and evidence.min_box_height_px == 0 and evidence.min_height_width_ratio == 0):
        return np.ones(len(features), bool)
    supported = np.zeros(len(features), bool)
    frames, scores = features.frame.to_numpy(), features.conf.to_numpy()
    suitable_shape = np.ones(len(features), bool)
    if evidence.min_box_height_px:
        suitable_shape &= features.h.to_numpy() >= evidence.min_box_height_px
    if evidence.min_height_width_ratio:
        suitable_shape &= features.h.to_numpy() >= features.w.to_numpy()*evidence.min_height_width_ratio
    required = max(1, int(np.ceil(evidence.min_duration_s * cfg.fps)))
    lost_gap = max(1, round(cfg.behaviour.lost_timeout_s * cfg.fps))
    for _, indexes in features.groupby("track_id", sort=False).indices.items():
        previous, consecutive, admitted = None, 0, False
        for index in indexes:
            frame = int(frames[index])
            if previous is not None:
                if frame - previous > 1:
                    consecutive = 0
                if frame - previous > lost_gap:
                    admitted = False
            sufficient = scores[index] >= evidence.min_confidence and suitable_shape[index]
            consecutive = consecutive+1 if sufficient else 0
            admitted = admitted or consecutive >= required
            supported[index] = admitted
            previous = frame
    return supported


def counter_presence(group: pd.DataFrame, core: np.ndarray, outer: np.ndarray,
                     eligible: np.ndarray, cfg: AnalyticsConfig) -> np.ndarray:
    """Enter after continuous stationary evidence in the core; exit via the outer region.

    Border points never start confirmation. Once confirmed, the wider region and
    exit grace absorb positional jitter. Long gaps reset evidence rather than
    counting unseen time as stationary presence.
    """
    confirmed = np.zeros(len(group), dtype=bool)
    dwell = max(1, round(cfg.behaviour.service_min_s * cfg.fps))
    grace = max(1, round(cfg.behaviour.exit_grace_s * cfg.fps))
    evidence_gap = max(1, round(.25 * cfg.fps))
    lost_gap = max(1, round(cfg.behaviour.lost_timeout_s * cfg.fps))
    frames, slow_flags = group.frame.to_numpy(), group.slow.to_numpy()
    for _, indexes in group.groupby("track_id", sort=False).indices.items():
        pending, outside, previous, present = None, None, None, False
        for index in indexes:
            frame = int(frames[index])
            slow = slow_flags[index]
            if previous is not None:
                if frame - previous > evidence_gap:
                    pending = None
                if frame - previous > lost_gap:
                    present, outside = False, None
            if present:
                if outer[index] and eligible[index]:
                    outside = None
                else:
                    outside = frame if outside is None else outside
                    if frame - outside >= grace:
                        present, pending, outside = False, None, None
            if not present:
                if eligible[index] and core[index] and slow is not None and not pd.isna(slow) and bool(slow):
                    pending = frame if pending is None else pending
                    if frame - pending >= dwell:
                        present, outside = True, None
                else:
                    pending = None
            confirmed[index] = present and eligible[index]
            previous = frame
    return confirmed


def _assign_lanes(features: pd.DataFrame, lanes: list[LaneConfig], masks: list,
                  cfg: AnalyticsConfig) -> np.ndarray:
    """Assign one lane at a time; retain it briefly across boundary jitter."""
    assigned = np.full(len(features), "", dtype=object)
    grace = max(1, round(cfg.behaviour.exit_grace_s * cfg.fps))
    frames = features.frame.to_numpy()
    for _, indexes in features.groupby("track_id", sort=False).indices.items():
        previous, last_inside = None, None
        for index in indexes:
            frame = int(frames[index])
            candidates = [i for i, (queue, outer, _) in enumerate(masks)
                          if features.person_supported.iloc[index] and (queue[index] or outer[index])]
            if candidates:
                chosen = previous if previous in candidates else candidates[0]
                previous, last_inside = chosen, frame
                assigned[index] = lanes[chosen].lane_id
            elif features.person_supported.iloc[index] and previous is not None and frame - last_inside <= grace:
                assigned[index] = lanes[previous].lane_id
            else:
                previous = None
    return assigned


def analyze_lanes(tracks: pd.DataFrame, cfg: AnalyticsConfig,
                  end_frame: int | None = None) -> AnalysisResult:
    features = add_motion_labels(compute_kinematics(tracks, cfg.fps, cfg.kinematics), cfg.behaviour)
    features["person_supported"] = supported_person_tracks(features, cfg)
    last = int(features.frame.max())
    if end_frame is not None:
        if end_frame < last:
            raise ValueError("end_frame cannot precede the final track observation")
        last = int(end_frame)
    points = features[["sx", "sy"]].to_numpy()
    masks = [(points_in_polygon(points, lane.queue_polygon),
              points_in_polygon(points, lane.service_polygon),
              points_in_polygon(points, lane.counter_core_polygon)) for lane in cfg.lanes]
    features["lane_id"] = _assign_lanes(features, cfg.lanes, masks, cfg)
    features["zone_state"] = "OUTSIDE"
    features["in_queue"], features["in_service"] = False, False
    features["near_counter"] = False
    all_records, timelines, summaries = [], [], {}
    for lane, (queue, outer, core) in zip(cfg.lanes, masks):
        eligible = features.lane_id.to_numpy() == lane.lane_id
        confirmed = counter_presence(features, core, outer, eligible, cfg)
        near = eligible & outer & ~confirmed
        # Keep near-counter observations in the waiting visit until counter entry
        # is confirmed, rather than treating the buffer as an abandonment.
        in_queue = eligible & (queue | outer) & ~confirmed
        lane_features = features.copy()
        lane_features["in_queue"], lane_features["in_service"] = in_queue, confirmed
        # The counter gate already enforces service_min_s. The visit state machine
        # receives only confirmed presence and must not apply the dwell twice.
        lane_cfg = replace(cfg, lanes=[], behaviour=replace(cfg.behaviour, service_min_s=0),
                           zones=ZonesConfig(lane.queue_polygon, lane.service_polygon))
        records = []
        for _, group in lane_features.groupby("track_id", sort=False):
            records.extend(_process_track(group, lane_cfg, last))
        record_df = pd.DataFrame([record.to_dict() for record in records], columns=RECORD_COLUMNS)
        timeline = queue_length_timeline(record_df, lane_features, cfg.fps)
        timeline = timeline.set_index("frame").reindex(range(1, last+1), fill_value=0).reset_index()
        timeline["time_s"] = (timeline.frame-1)/cfg.fps
        summaries[lane.lane_id] = summarise(record_df, timeline, int(features.loc[eligible, "track_id"].nunique()))
        record_df["lane_id"] = lane.lane_id
        timeline["lane_id"] = lane.lane_id
        all_records.extend(record_df.to_dict("records"))
        timelines.append(timeline)
        features.loc[eligible & queue, "zone_state"] = "QUEUE"
        features.loc[near, "zone_state"] = "NEAR COUNTER"
        features.loc[confirmed, "zone_state"] = "AT COUNTER"
        features.loc[eligible, "in_queue"] = in_queue[eligible]
        features.loc[eligible, "in_service"] = confirmed[eligible]
        features.loc[eligible, "near_counter"] = near[eligible]
    records = pd.DataFrame(all_records, columns=RECORD_COLUMNS+["lane_id"])
    per_lane = pd.concat(timelines, ignore_index=True)
    timeline = per_lane.groupby(["frame", "time_s"], as_index=False)[["queue_length", "in_queue_zone"]].sum()
    summary = summarise(records, timeline, int(features.track_id.nunique()))
    summary["lanes"] = summaries
    # Preserve lane timelines without duplicating track observations in the renderer.
    return AnalysisResult(records, features, timeline, summary, cfg, lane_timelines=per_lane)
