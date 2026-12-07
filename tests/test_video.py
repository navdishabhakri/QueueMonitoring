"""Recorded-video integration, cache invalidation, and popup controls."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from queue_analytics.config import AnalyticsConfig
from queue_analytics.io import MOT_COLUMNS
from queue_analytics import video


def test_video_pipeline_uses_source_fps_preserves_frames_and_invalidates_cache(tmp_path, monkeypatch):
    source = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(80):
        writer.write(np.full((240, 320, 3), 80, np.uint8))
    writer.release()
    cfg = AnalyticsConfig(fps=99)
    cfg.zones.queue_polygon = [[20, 60], [180, 60], [180, 200], [20, 200]]
    cfg.zones.service_polygon = [[180, 60], [300, 60], [300, 200], [180, 200]]
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg.to_dict()))
    weights, tracker = tmp_path / "weights.pt", tmp_path / "tracker.yaml"
    weights.write_bytes(b"test detector")
    tracker.write_text("test association settings")
    calls = []

    def fake_tracker(*args):
        calls.append(args)
        rows = [(f, 1, (80 if f < 51 else 220)-20, 50, 40, 100, .9) for f in range(1, 81)]
        return pd.DataFrame(rows, columns=MOT_COLUMNS), 80, 1.0

    monkeypatch.setattr(video, "_track_video", fake_tracker)
    monkeypatch.setattr(video, "version", lambda _: "test-version")
    out = tmp_path / "out"
    annotated, summary = video.process_video(source, config, out, weights, tracker)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["analytics"]["fps"] == 10
    assert summary["n_served"] == 1
    info = video.video_info(annotated)
    assert info.frames == 80 and info.fps == 10
    assert info.width == 320 + 340
    assert (out / "customer_records.csv").is_file()
    video.process_video(source, config, out, weights, tracker)
    assert len(calls) == 1
    tracker.write_text("different association settings")
    video.process_video(source, config, out, weights, tracker)
    assert len(calls) == 2


def test_popup_can_pause_replay_and_close_without_gui(monkeypatch):
    class Capture:
        def __init__(self):
            self.reads, self.rewinds, self.released = 0, 0, False

        def read(self):
            self.reads += 1
            return True, np.zeros((240, 320, 3), np.uint8)

        def isOpened(self):
            return True

        def set(self, *_):
            self.rewinds += 1

        def release(self):
            self.released = True

    cap = Capture()
    keys = iter([ord(" "), ord(" "), ord("r"), ord("q")])
    displayed = []
    monkeypatch.setattr(video, "video_info", lambda _: video.VideoInfo(320, 240, 10, 80))
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: cap)
    monkeypatch.setattr(cv2, "namedWindow", lambda *_: None)
    monkeypatch.setattr(cv2, "resizeWindow", lambda *_: None)
    monkeypatch.setattr(cv2, "imshow", lambda _, frame: displayed.append(frame))
    monkeypatch.setattr(cv2, "waitKey", lambda _: next(keys))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *_: None)
    video.play_video(Path("test.mp4"))
    assert cap.released and cap.rewinds == 1
    assert cap.reads == 3 and len(displayed) == 4


def test_playlist_advances_automatically_and_navigation_closes_all_captures(monkeypatch):
    opened = []

    class Capture:
        def __init__(self, path):
            self.path, self.reads, self.released = path, 0, False
            opened.append(self)

        def isOpened(self):
            return True

        def read(self):
            self.reads += 1
            return (True, np.zeros((240, 320, 3), np.uint8)) if self.reads <= 2 else (False, None)

        def release(self):
            self.released = True

    keys = iter([-1, -1, ord("p"), ord("n"), ord("q")])
    monkeypatch.setattr(video, "video_info", lambda _: video.VideoInfo(320, 240, 15, 2))
    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    for name in ("namedWindow", "resizeWindow", "imshow", "destroyWindow"):
        monkeypatch.setattr(cv2, name, lambda *_: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(cv2, "waitKey", lambda _: next(keys))
    video.play_playlist([Path("one.mp4"), Path("two.mp4")])
    assert [cap.path for cap in opened] == ["one.mp4", "two.mp4", "one.mp4", "two.mp4"]
    assert all(cap.released for cap in opened)


def test_playlist_loops_after_final_clip(monkeypatch):
    opened = []

    class Capture:
        def __init__(self, path):
            self.reads, self.released = 0, False
            opened.append((path, self))

        def isOpened(self):
            return True

        def read(self):
            self.reads += 1
            return (True, np.zeros((240, 320, 3), np.uint8)) if self.reads == 1 else (False, None)

        def release(self):
            self.released = True

    keys = iter([-1, -1, ord("q")])
    monkeypatch.setattr(video, "video_info", lambda _: video.VideoInfo(320, 240, 15, 1))
    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    for name in ("namedWindow", "resizeWindow", "imshow", "destroyWindow"):
        monkeypatch.setattr(cv2, name, lambda *_: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(cv2, "waitKey", lambda _: next(keys))
    video.play_playlist([Path("one.mp4"), Path("two.mp4")], loop=True)
    assert [path for path, _ in opened] == ["one.mp4", "two.mp4", "one.mp4"]
    assert all(cap.released for _, cap in opened)


def test_saved_retail_demo_plays_one_verified_video_without_loading_weights(tmp_path, monkeypatch):
    from queue_analytics import demo

    annotated = tmp_path / "annotated.mp4"
    annotated.write_bytes(b"saved analysed video")
    (tmp_path / "demo.json").write_text(json.dumps({
        "annotated_sha256": video.file_sha256(annotated), "weights_file": "best.pt"}))
    calls = []
    monkeypatch.setattr(demo, "play_playlist", lambda *args, **kwargs: calls.append((args, kwargs)))
    demo.play_saved_demo(tmp_path, loop=True)
    assert calls[0][0][0] == [annotated]
    assert calls[0][1]["loop"] is True
