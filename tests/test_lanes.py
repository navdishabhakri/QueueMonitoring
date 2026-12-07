"""Regressions for counter-border mistakes, confirmation, and independent lanes."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from queue_analytics.analytics import analyze_tracks
from queue_analytics.config import AnalyticsConfig, LaneConfig, load_config
from queue_analytics.io import MOT_COLUMNS
from queue_analytics.lanes import counter_presence, supported_person_tracks
from queue_analytics.video import VideoInfo, _validate_zones


def configuration():
    cfg = AnalyticsConfig(fps=10)
    cfg.kinematics.smooth_window = cfg.kinematics.speed_lag_frames = 1
    cfg.behaviour.min_wait_s = .5
    cfg.behaviour.service_min_s = 2
    cfg.behaviour.exit_grace_s = .5
    cfg.behaviour.lost_timeout_s = 1
    cfg.lanes = [LaneConfig(lane_id="left", label="Lane 2",
                            queue_polygon=[[10, 10], [120, 10], [120, 100], [10, 100]],
                            service_polygon=[[10, 100], [120, 100], [120, 220], [10, 220]],
                            counter_core_polygon=[[25, 125], [105, 125], [105, 190], [25, 190]]),
                 LaneConfig(lane_id="right", label="Right lane",
                            queue_polygon=[[180, 10], [300, 10], [300, 100], [180, 100]],
                            service_polygon=[[180, 100], [300, 100], [300, 220], [180, 220]],
                            counter_core_polygon=[[195, 125], [285, 125], [285, 190], [195, 190]])]
    return cfg


def test_border_person_stays_near_counter_while_other_lane_confirms_customer():
    cfg = configuration()
    rows = [(frame, tid, x-10, y-40, 20, 40, .9)
            for frame in range(1, 61) for tid, x, y in [(1, 60, 110), (2, 240, 160), (3, 150, 160)]]
    result = analyze_tracks(pd.DataFrame(rows, columns=MOT_COLUMNS), cfg)
    border = result.features[result.features.track_id == 1]
    right = result.features[result.features.track_id == 2]
    staff_side = result.features[result.features.track_id == 3]
    assert set(border.zone_state) == {"NEAR COUNTER"}
    assert not border.in_service.any()
    assert not right[right.frame <= 20].in_service.any()
    assert right[right.frame >= 25].in_service.all()
    assert set(staff_side.lane_id) == {""}
    served = result.records[result.records.outcome == "served"]
    assert served.track_id.tolist() == [2] and served.lane_id.tolist() == ["right"]
    assert result.summary["lanes"]["left"]["n_served"] == 0
    assert result.summary["lanes"]["right"]["n_served"] == 1
    assert not result.features.duplicated(["frame", "track_id"]).any()


def test_crossing_core_boundary_briefly_never_confirms_counter():
    cfg = configuration()
    rows = [(frame, 1, 50, (124.9 if frame % 2 else 125.1)-40, 20, 40, .9)
            for frame in range(1, 101)]
    result = analyze_tracks(pd.DataFrame(rows, columns=MOT_COLUMNS), cfg)
    assert not result.features.in_service.any()
    assert result.summary["n_served"] == 0


def test_confirmed_counter_uses_outer_region_and_exit_grace():
    cfg = configuration()
    group = pd.DataFrame({"frame": range(1, 41), "track_id": 1, "slow": True})
    core = np.array([True]*25 + [False]*15)
    outer = np.array([True]*30 + [False]*10)
    confirmed = counter_presence(group, core, outer, np.ones(40, bool), cfg)
    assert not confirmed[:20].any()
    assert confirmed[20:35].all()
    assert not confirmed[35:].any()


def test_unobserved_gap_does_not_count_toward_counter_confirmation():
    cfg = configuration()
    group = pd.DataFrame({"frame": [1, 2, 3, 40, 41, 42], "track_id": 1, "slow": True})
    yes = np.ones(len(group), bool)
    assert not counter_presence(group, yes, yes, yes, cfg).any()


def test_overlapping_lane_regions_never_double_count_one_person():
    cfg = configuration()
    cfg.lanes[1] = replace(cfg.lanes[0], lane_id="right", label="Right lane")
    rows = [(frame, 1, 50, 120, 20, 40, .9) for frame in range(1, 51)]
    result = analyze_tracks(pd.DataFrame(rows, columns=MOT_COLUMNS), cfg)
    assert result.summary["n_served"] == 1
    assert set(result.features.lane_id) == {"left"}


def test_lane_config_roundtrip_and_core_validation():
    cfg = load_config(overrides=configuration().to_dict())
    assert cfg.lanes[1].label == "Right lane"
    _validate_zones(cfg, VideoInfo(320, 240, 10, 50))
    cfg.lanes[1].counter_core_polygon = [[1, 1], [10, 1], [10, 10], [1, 10]]
    with pytest.raises(ValueError, match="core must lie inside"):
        _validate_zones(cfg, VideoInfo(320, 240, 10, 50))


def test_low_confidence_static_false_detection_cannot_enter_lane_counts():
    cfg = configuration()
    cfg.person_evidence.min_confidence = .85
    cfg.person_evidence.min_duration_s = .2
    rows = [(frame, tid, x-10, 120, 20, 40, confidence)
            for frame in range(1, 61) for tid, x, confidence in [(1, 60, .7), (2, 240, .95)]]
    result = analyze_tracks(pd.DataFrame(rows, columns=MOT_COLUMNS), cfg)
    assert not result.features[result.features.track_id == 1].person_supported.any()
    assert set(result.records.track_id) == {2}
    assert result.summary["n_served"] == 1


def test_high_confidence_admission_allows_occluded_low_score_continuation():
    cfg = configuration()
    cfg.person_evidence.min_confidence = .85
    cfg.person_evidence.min_duration_s = .3
    features = pd.DataFrame({"frame": [1, 2, 3, 4, 5, 50], "track_id": 1,
                             "conf": [.95, .95, .95, .2, .2, .2]})
    assert supported_person_tracks(features, cfg).tolist() == [False, False, True, True, True, False]


def test_lane_overlay_shows_near_counter_and_independent_right_lane(tmp_path, monkeypatch):
    import cv2
    from queue_analytics.render import render_video

    cfg = configuration()
    rows = [(frame, tid, x-10, y-40, 20, 40, .9)
            for frame in range(1, 31) for tid, x, y in [(1, 60, 110), (2, 240, 160)]]
    result = analyze_tracks(pd.DataFrame(rows, columns=MOT_COLUMNS), cfg)
    labels = []
    original_text = cv2.putText

    def capture_text(image, value, *args, **kwargs):
        labels.append(value)
        return original_text(image, value, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", capture_text)
    path = tmp_path / "two_lanes.mp4"
    info = render_video(result, path, frame_size=(320, 240), start_frame=30, end_frame=30)
    assert "ID 1 | Lane 2" in labels and "NEAR COUNTER  2.8s" in labels
    assert "ID 2 | Right lane" in labels and "AT COUNTER" in labels
    assert info["frames"] == 1 and path.stat().st_size > 1000


def test_occluded_person_scores_can_qualify_while_short_wide_bags_do_not():
    cfg = configuration()
    cfg.person_evidence.min_confidence = .7
    cfg.person_evidence.min_duration_s = .2
    cfg.person_evidence.min_box_height_px = 120
    cfg.person_evidence.min_height_width_ratio = 1.25
    rows = [(frame, tid, 0, 0, width, height, confidence)
            for frame in range(1, 8)
            for tid, width, height, confidence in [(1, 100, 180, .75), (2, 120, 95, .95)]]
    tracks = pd.DataFrame(rows, columns=MOT_COLUMNS).sort_values(["track_id", "frame"]).reset_index(drop=True)
    supported = supported_person_tracks(tracks, cfg)
    assert supported[tracks.track_id.to_numpy() == 1].tolist() == [False]+[True]*6
    assert not supported[tracks.track_id.to_numpy() == 2].any()
