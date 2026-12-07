"""Recorded video -> person tracks -> queue analytics -> annotated popup playback."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time
import urllib.request
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd

from .analytics import analyze_tracks
from .config import AnalyticsConfig, load_config
from .io import MOT_COLUMNS, validate_tracks
from .render import render_video
from .zones import polygon_area

ROOT = Path(__file__).resolve().parents[2]
DEMO_VIDEO = ROOT / "datasets/demo/retail_extended.mp4"
DEMO_CONFIG = ROOT / "configs/retail_demo.yaml"
DEMO_WEIGHTS = ROOT / "best.pt"
BASELINE_WEIGHTS = ROOT / "yolov8n.pt"
DEMO_SOURCE = {
    "title": "cr.mp4 - extended retail checkout CCTV",
    "uploader": "Srijan-Singh-2503 / queue-monitoring-system",
    "source_page": "https://github.com/Srijan-Singh-2503/queue-monitoring-system/blob/1f6daafdd8eb8adfe60dc7d256c3247d298f9879/sample_videos/cr.mp4",
    "download_url": "https://raw.githubusercontent.com/Srijan-Singh-2503/queue-monitoring-system/1f6daafdd8eb8adfe60dc7d256c3247d298f9879/sample_videos/cr.mp4",
    "sha256": "15a7373d2669f3edb00215ca27379f18f17f9e338452a90158a819d18a20af02",
    "license_note": "Third-party CCTV footage; no separate footage licence is stated. Preserve source attribution.",
}
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
WEIGHTS_SHA256 = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path, expected_hash: str) -> None:
    if destination.exists():
        if file_sha256(destination) != expected_hash:
            raise ValueError(f"{destination} differs from the demo asset. Use --video/--weights for custom files.")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{uuid4().hex}.part")
    print(f"Downloading {destination.name} ...", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "QueueMonitoring-demo"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        if file_sha256(temporary) != expected_hash:
            raise ValueError(f"Download verification failed for {destination.name}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_demo_assets(video: Path, weights: Path) -> None:
    """Download only the default, pinned assets; never replace a custom input."""
    if video.resolve() == DEMO_VIDEO.resolve():
        _download(DEMO_SOURCE["download_url"], video, DEMO_SOURCE["sha256"])
        (video.parent / "source.json").write_text(json.dumps(DEMO_SOURCE, indent=2), encoding="utf-8")
    elif not video.is_file():
        raise FileNotFoundError(f"Video does not exist: {video}")
    if weights.resolve() == BASELINE_WEIGHTS.resolve():
        _download(WEIGHTS_URL, weights, WEIGHTS_SHA256)
    elif not weights.is_file():
        raise FileNotFoundError(f"Detector weights do not exist: {weights}")


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int


def video_info(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        info = VideoInfo(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                         float(cap.get(cv2.CAP_PROP_FPS)),
                         int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if not math.isfinite(info.fps) or min(info.width, info.height, info.fps, info.frames) <= 0:
            raise ValueError("The recorded video must have valid dimensions, frame count, and FPS.")
        return info
    finally:
        cap.release()


def _validate_zones(cfg: AnalyticsConfig, info: VideoInfo) -> None:
    regions = cfg.lanes or [cfg.zones]
    for region in regions:
        names = ["queue_polygon", "service_polygon"]
        if cfg.lanes:
            names.append("counter_core_polygon")
        for name in names:
            poly = np.asarray(getattr(region, name), dtype=float)
            if (not np.isfinite(poly).all() or polygon_area(poly) <= 0
                    or (poly < 0).any() or (poly[:, 0] > info.width).any()
                    or (poly[:, 1] > info.height).any()):
                raise ValueError(f"{name} must be a nonzero-area polygon inside the {info.width}x{info.height} video.")
        if cfg.lanes:
            outer = np.asarray(region.service_polygon, dtype=np.float32)
            if any(cv2.pointPolygonTest(outer, tuple(map(float, point)), False) < 0
                   for point in region.counter_core_polygon):
                raise ValueError(f"Lane {region.lane_id}: counter core must lie inside the wider counter region.")


def _track_video(video: Path, weights: Path, tracker_config: Path, info: VideoInfo,
                 imgsz: int, confidence: float, device: str, max_frames: int | None,
                 nms_iou: float):
    # Reuse the project's detector and tracker adapters, including low-score association.
    from queue_monitoring.tracking import DetectionConfig, Detector, NumpyDetections, create_tracker

    detector = Detector(DetectionConfig(str(weights), imgsz, confidence, nms_iou=nms_iou, device=device))
    tracker = create_tracker(tracker_config, int(round(info.fps)))
    cap = cv2.VideoCapture(str(video))
    rows, processed = [], 0
    limit = min(info.frames, max_frames) if max_frames is not None else info.frames
    started = time.perf_counter()
    try:
        while processed < limit:
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Video decode stopped at frame {processed}, before expected frame {limit}.")
            processed += 1
            result = detector.predict(frame)
            boxes = result.boxes.data.cpu().numpy().astype(np.float32)
            tracked = tracker.update(NumpyDetections(boxes), frame)
            for row in tracked:
                x1, y1, x2, y2 = map(float, row[:4])
                rows.append((processed, int(row[4]), x1, y1, x2-x1, y2-y1, float(row[5])))
            if processed == 1 or processed % 30 == 0 or processed == limit:
                print(f"  Detecting and tracking: {processed}/{limit} frames", flush=True)
    finally:
        cap.release()
    if not rows:
        raise ValueError("No people were tracked. Check the video and detector settings.")
    return validate_tracks(pd.DataFrame(rows, columns=MOT_COLUMNS)), processed, time.perf_counter()-started


def process_video(video: Path, config: Path, out: Path, weights: Path,
                  tracker_config: Path, imgsz: int = 1280, confidence: float = .01,
                  device: str = "cpu", max_frames: int | None = None,
                  force: bool = False, nms_iou: float = .5,
                  panel_title: str | None = None) -> tuple[Path, dict]:
    """Analyse recorded footage and save a video plus reproducible tabular outputs.

    Playback is retrospective: queue states use the existing offline analytics.
    Cached tracks are reused only when their file hash and full input signature match.
    """
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")
    if imgsz < 32 or not 0 < confidence < 1 or not 0 < nms_iou <= 1:
        raise ValueError("Invalid detector image size or confidence")
    info = video_info(video)
    cfg = load_config(config)
    cfg.fps = info.fps  # Always use the source video's clock, not a demo default.
    _validate_zones(cfg, info)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / ".cache/ultralytics"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache_dir))
    signature = {
        "schema": 1, "video_sha256": file_sha256(video), "weights_sha256": file_sha256(weights),
        "tracker_sha256": file_sha256(tracker_config), "imgsz": imgsz,
        "confidence": confidence, "nms_iou": nms_iou, "device": device, "max_frames": max_frames,
        "video_info": asdict(info),
        "versions": {p: version(p) for p in ("ultralytics", "torch", "numpy", "opencv-python")},
    }
    tracks_path, cache_path = out / "tracks.csv", out / "tracking_cache.json"
    try:
        cached = json.loads(cache_path.read_text()) if cache_path.is_file() and not force else {}
    except (ValueError, OSError):
        cached = {}
    if (not force and cached.get("signature") == signature and tracks_path.is_file()
            and cached.get("tracks_sha256") == file_sha256(tracks_path)):
        tracks = validate_tracks(pd.read_csv(tracks_path))
        processed = cached["processed_frames"]
        compute_seconds = cached["tracking_compute_seconds"]
        print("Using verified cached person tracks.", flush=True)
    else:
        tracks, processed, compute_seconds = _track_video(
            video, weights, tracker_config, info, imgsz, confidence, device, max_frames, nms_iou)
        tracks.to_csv(tracks_path, index=False, float_format="%.6f")
        cached = {"signature": signature, "processed_frames": processed,
                  "tracking_compute_seconds": compute_seconds, "tracks_sha256": file_sha256(tracks_path)}
        cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
    print("Calculating queue visits and observed waiting times ...", flush=True)
    result = analyze_tracks(tracks, cfg, end_frame=processed)
    result.records.to_csv(out / "customer_records.csv", index=False)
    result.queue_timeline.to_csv(out / "queue_timeline.csv", index=False)
    if result.lane_timelines is not None:
        result.lane_timelines.to_csv(out / "lane_timelines.csv", index=False)
        result.features[["frame", "track_id", "lane_id", "zone_state", "sx", "sy",
                         "in_queue", "in_service"]].to_csv(out / "zone_observations.csv", index=False)
    (out / "summary.json").write_text(json.dumps(result.summary, indent=2), encoding="utf-8")
    annotated = out / "annotated.mp4"
    render_info = render_video(result, annotated, source=video, start_frame=1, end_frame=processed,
                               progress=True, estimated_service=True,
                               panel_title=panel_title or "RETAIL CHECKOUT",
                               model_label="FINE-TUNED best.pt" if weights.resolve() == (ROOT / "best.pt").resolve() else weights.name)
    manifest = {"input": str(video.resolve()), "tracking": cached, "analytics": cfg.to_dict(),
                "render": render_info, "analysis_mode": "offline recorded video",
                "weights_file": weights.name,
                "limitations": ["Waits cover only observations inside the clip.",
                                "Service is inferred from time at the counter; no transaction data is used.",
                                "Camera regions must be redrawn for a different view.",
                                "Occlusion, detector false positives, and changing track IDs can affect counts."]}
    if video.resolve() == DEMO_VIDEO.resolve():
        manifest["video_source"] = DEMO_SOURCE
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved annotated video: {annotated}", flush=True)
    return annotated, result.summary


def play_playlist(paths: list[Path], titles: list[str] | None = None,
                  loop: bool = False, auto_close_s: float | None = None) -> None:
    """Play clips in one window, advancing at EOF and holding the last frame.

    Space pauses, N/P change clips, R replays, and Q/Esc closes the whole demo.
    Each clip retains its own FPS. auto_close_s is for desktop smoke checks.
    """
    if not paths or (titles is not None and len(titles) != len(paths)):
        raise ValueError("Provide at least one video and one title per video.")
    titles = titles if titles is not None else [p.stem for p in paths]
    infos = [video_info(path) for path in paths]
    cap = None
    title = "QueueMonitoring - analysed video"
    index = 0
    info = infos[index]
    paused, ended, current = False, False, None
    started = time.monotonic()

    def open_clip(new_index):
        nonlocal cap, index, info, paused, ended, current
        if cap is not None:
            cap.release()
        index, info = new_index, infos[new_index]
        cap = cv2.VideoCapture(str(paths[index]))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {paths[index]}")
        paused, ended, current = False, False, None
        scale = min(1.0, 1440 / info.width, 850 / info.height)
        cv2.resizeWindow(title, int(info.width*scale), int(info.height*scale))

    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        open_clip(0)
        while True:
            tick = time.monotonic()
            if not paused and not ended:
                ok, frame = cap.read()
                if ok:
                    current = frame
                elif index + 1 < len(paths) or loop:
                    open_clip((index + 1) % len(paths))
                    continue
                else:
                    ended = True
            if current is None:
                raise ValueError(f"No playable frames in {paths[index]}")
            display = current.copy()
            cv2.rectangle(display, (0, info.height-56), (info.width, info.height), (24, 24, 24), -1)
            status = "FINISHED" if ended else "PAUSED" if paused else "PLAYING"
            cv2.putText(display, f"{index+1}/{len(paths)}  {titles[index]}",
                        (12, info.height-34), cv2.FONT_HERSHEY_SIMPLEX, .56, (100, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(display, f"{status} | Space: pause | N/P: next/previous | R: replay | Q/Esc: close",
                        (12, info.height-10), cv2.FONT_HERSHEY_SIMPLEX, .53, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.imshow(title, display)
            delay = max(1, int((1/info.fps - (time.monotonic()-tick))*1000)) if not paused and not ended else 40
            key = cv2.waitKey(delay) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key == ord(" ") and not ended:
                paused = not paused
            if key in (ord("r"), ord("R")):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                paused = ended = False
            if key in (ord("n"), ord("N")) and (index + 1 < len(paths) or loop):
                open_clip((index + 1) % len(paths))
            if key in (ord("p"), ord("P")):
                open_clip((index - 1) % len(paths) if loop else max(0, index - 1))
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if auto_close_s is not None and time.monotonic()-started >= auto_close_s:
                break
    except cv2.error as exc:
        raise RuntimeError("The popup needs desktop OpenCV. Run with --no-window on a headless machine.") from exc
    finally:
        if cap is not None:
            cap.release()
        try:
            cv2.destroyWindow(title)
        except cv2.error:
            pass


def play_video(path: Path, auto_close_s: float | None = None) -> None:
    """Play one video, holding its final frame until replay or close."""
    play_playlist([path], auto_close_s=auto_close_s)


def cmd_video(args) -> None:
    video, weights = Path(args.video).resolve(), Path(args.weights).resolve()
    ensure_demo_assets(video, weights)
    annotated, summary = process_video(video, Path(args.config), Path(args.out), weights,
                                       Path(args.tracker), args.imgsz, args.conf, args.device,
                                       args.max_frames, args.force, args.nms_iou)
    print(json.dumps(summary, indent=2))
    if not args.no_window:
        print("Opening video. Space: pause; R: replay; Q/Esc: close.", flush=True)
        play_video(annotated)
