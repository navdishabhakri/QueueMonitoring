"""Tests for the annotated-video logic. The video smoke test is skipped if OpenCV is missing."""
import tempfile
from pathlib import Path

from queue_analytics import AnalyticsConfig, analyze_tracks
from queue_analytics.render import COLORS, build_events, frame_status, render_video
from queue_analytics.simulation import ScenarioConfig, simulate

FPS = 25.0


def _served(ws=100, we=200, ss=230, entry=80, exit_=260):
    return [dict(outcome="served", entry_frame=entry, exit_frame=exit_, wait_start_frame=ws,
                 wait_end_frame=we, service_start_frame=ss, wait_time_s=(we - ws) / FPS)]


def test_untracked_before_entry_is_plain_tracked():
    assert frame_status(_served(), 10, FPS) == ("TRACKED", None)
    assert frame_status([], 10, FPS) == ("TRACKED", None)


def test_served_customer_goes_through_all_states():
    v = _served()
    assert frame_status(v, 90, FPS)[0] == "IN ZONE"
    st, timer = frame_status(v, 150, FPS)
    assert st == "WAITING" and abs(timer - 2.0) < 1e-9          # 50 frames since wait_start
    assert frame_status(v, 215, FPS)[0] == "TO COUNTER"
    assert frame_status(v, 240, FPS)[0] == "SERVED"


def test_abandoned_and_passerby_labels():
    ab = [dict(outcome="abandoned", entry_frame=10, exit_frame=300, wait_start_frame=50,
               wait_end_frame=200, service_start_frame=None, wait_time_s=6.0)]
    assert frame_status(ab, 100, FPS)[0] == "WAITING"
    assert frame_status(ab, 250, FPS)[0] == "LEAVING"
    assert frame_status(ab, 400, FPS)[0] == "ABANDONED"
    pa = [dict(outcome="passerby", entry_frame=10, exit_frame=60, wait_start_frame=None,
               wait_end_frame=None, service_start_frame=None, wait_time_s=float("nan"))]
    assert frame_status(pa, 30, FPS)[0] == "IN ZONE" and frame_status(pa, 90, FPS)[0] == "PASSERBY"


def test_every_state_has_a_colour_and_every_row_gets_a_label():
    sim = simulate(ScenarioConfig(seed=3, duration_s=90, n_customers=8))
    res = analyze_tracks(sim.tracks, AnalyticsConfig())
    visits = {}
    for r in res.records.sort_values("entry_frame").to_dict("records"):
        visits.setdefault(int(r["track_id"]), []).append(r)
    for row in sim.tracks.itertuples():          # every tracked ID in every frame is labelled
        state, _ = frame_status(visits.get(int(row.track_id), []), int(row.frame), FPS)
        assert state in COLORS
    assert len(build_events(res.records, FPS)) >= len(res.records)


def test_video_is_written_and_readable():
    try:
        import cv2
    except ImportError:
        return
    sim = simulate(ScenarioConfig(seed=1, duration_s=60, n_customers=5))
    res = analyze_tracks(sim.tracks, AnalyticsConfig())
    f0 = int(sim.tracks["frame"].min())
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "demo.mp4"
        info = render_video(res, out, start_frame=f0, end_frame=f0 + 49, scale=0.5)
        assert info["frames"] == 50 and out.stat().st_size > 1000
        cap = cv2.VideoCapture(str(out))
        ok, img = cap.read()
        assert ok and img.shape[0] == info["size"][1] and img.shape[1] == info["size"][0]
        cap.release()
