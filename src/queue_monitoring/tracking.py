"""Shared detector cache and independent, sequential ByteTrack/BoT-SORT runs."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np
import yaml

from .data import Sequence, Track
from .recovery import RecoveryConfig, TrajectoryRecovery


@dataclass(frozen=True)
class ImageCondition:
    name: str = "clean"
    brightness: float = 1.0
    blur_kernel: int = 0

    def __post_init__(self):
        if not 0 < self.brightness <= 1:
            raise ValueError("brightness must be in (0, 1]")
        if self.blur_kernel < 0 or (self.blur_kernel and self.blur_kernel % 2 == 0):
            raise ValueError("blur_kernel must be zero or a positive odd integer")

    def apply(self, image: np.ndarray) -> np.ndarray:
        if self.brightness != 1:
            image = np.clip(image.astype(np.float32)*self.brightness, 0, 255).astype(np.uint8)
        if self.blur_kernel:
            image = cv2.GaussianBlur(image, (self.blur_kernel, self.blur_kernel), 0)
        return image


@dataclass(frozen=True)
class DetectionConfig:
    weights: str = "yolov8n.pt"
    imgsz: int = 1280
    confidence: float = 0.01
    nms_iou: float = 0.7
    device: str = "cpu"

    def __post_init__(self):
        if self.imgsz < 32 or not 0 < self.confidence < 1 or not 0 < self.nms_iou <= 1:
            raise ValueError("Invalid detector configuration")


@dataclass(frozen=True)
class DetectionGap:
    duration: int = 0
    first_frame: int = 31
    period: int = 120

    def __post_init__(self):
        if self.duration < 0 or self.first_frame < 2 or self.period <= self.duration:
            raise ValueError("Gaps require duration >= 0, first_frame >= 2, and period > duration")

    def contains(self, frame: int) -> bool:
        return self.duration > 0 and frame >= self.first_frame and (frame-self.first_frame) % self.period < self.duration

    def intervals(self, length: int) -> list[tuple[int, int]]:
        if not self.duration:
            return []
        # A complete gap and a post-gap frame must exist for recovery measurement.
        return [(start, start+self.duration-1) for start in range(self.first_frame, length, self.period)
                if start+self.duration <= length]


class NumpyDetections:
    """The subset of Ultralytics Boxes consumed by both tracker implementations."""
    def __init__(self, data):
        self.data = np.asarray(data, dtype=np.float32).reshape(-1, 6)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return NumpyDetections(self.data[index])

    @property
    def conf(self):
        return self.data[:, 4]

    @property
    def cls(self):
        return self.data[:, 5]

    @property
    def xyxy(self):
        return self.data[:, :4]

    @property
    def xywh(self):
        boxes = self.data[:, :4].copy()
        boxes[:, 2:] -= boxes[:, :2]
        boxes[:, :2] += boxes[:, 2:]/2
        return boxes


@dataclass
class DetectionCache:
    frames: list[np.ndarray]
    seconds: np.ndarray
    metadata: dict


def read_image(sequence: Sequence, frame: int, condition: ImageCondition) -> np.ndarray:
    path = sequence.image_path(frame)
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Unable to read consecutive frame: {path}")
    if image.shape[:2] != (sequence.height, sequence.width):
        raise ValueError(f"Image dimensions do not match seqinfo.ini: {path}")
    return condition.apply(image)


class Detector:
    def __init__(self, config: DetectionConfig):
        from ultralytics import YOLO
        self.config = config
        self.model = YOLO(config.weights)
        weights = Path(self.model.ckpt_path)
        # Weight contents, rather than a mutable filename, identify the detector.
        self.weights_sha256 = hashlib.sha256(weights.read_bytes()).hexdigest()
        self.warmed_up = False

    def predict(self, image):
        return self.model.predict(image, classes=[0], conf=self.config.confidence,
                                  iou=self.config.nms_iou, imgsz=self.config.imgsz,
                                  device=self.config.device, verbose=False)[0]

    def collect(self, sequence: Sequence, condition: ImageCondition, cache_dir: Path) -> DetectionCache:
        source = hashlib.sha256()
        for frame in range(1, sequence.length+1):
            path = sequence.image_path(frame)
            stat = path.stat()
            source.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        metadata = {"schema": 1, "sequence": sequence.name, "path": str(sequence.path),
                    "frames": sequence.length, "source_stat_sha256": source.hexdigest(),
                    "weights_sha256": self.weights_sha256, "detector": asdict(self.config),
                    "condition": asdict(condition),
                    "versions": {p: version(p) for p in ("ultralytics", "torch", "torchvision", "opencv-python", "numpy")}}
        key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:24]
        path = cache_dir / f"{sequence.name}_{key}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as cached:
                if json.loads(str(cached["metadata"])) != metadata:
                    raise ValueError(f"Cache metadata mismatch: {path}")
                rows, seconds = cached["rows"], cached["seconds"]
            if len(seconds) != sequence.length:
                raise ValueError(f"Incomplete detection cache: {path}")
            return DetectionCache([rows[rows[:, 0] == f, 1:] for f in range(1, sequence.length+1)], seconds, metadata)
        rows, seconds, frames = [], [], []
        for frame in range(1, sequence.length+1):
            image = read_image(sequence, frame, condition)
            if not self.warmed_up:
                self.predict(image)  # Exclude model initialization from inference timing.
                self.warmed_up = True
            started = time.perf_counter()
            result = self.predict(image)
            detections = result.boxes.data.cpu().numpy().astype(np.float32)
            seconds.append(time.perf_counter()-started)
            frames.append(detections)
            rows.extend([[frame, *d] for d in detections])
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Atomic replacement prevents an interrupted write from becoming a cache hit.
        temporary = path.with_name(f"{path.stem}.{uuid4().hex}.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, rows=np.array(rows, dtype=float).reshape(-1, 7),
                                seconds=np.array(seconds), metadata=json.dumps(metadata, sort_keys=True))
        temporary.replace(path)
        return DetectionCache(frames, np.array(seconds), metadata)


def create_tracker(path: Path, fps: int):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.bot_sort import BOTSORT
    with path.open() as handle:
        config = yaml.safe_load(handle)
    tracker_type = config.get("tracker_type")
    if tracker_type not in ("bytetrack", "botsort"):
        raise ValueError(f"Unsupported tracker: {tracker_type}")
    if config.get("with_reid", False):
        raise ValueError("These cached-box experiments require with_reid=false")
    tracker = {"bytetrack": BYTETracker, "botsort": BOTSORT}[tracker_type](
        SimpleNamespace(**config), frame_rate=fps)
    tracker.reset()
    return tracker


@dataclass
class TrackingRun:
    tracks: list[Track]
    timing: dict


def run_tracker(sequence: Sequence, detections: DetectionCache, tracker_path: Path,
                condition: ImageCondition = ImageCondition(), gap: DetectionGap = DetectionGap(),
                recovery: RecoveryConfig | None = None) -> TrackingRun:
    if len(detections.frames) != sequence.length or len(detections.seconds) != sequence.length:
        raise ValueError("Detection cache length does not match the sequence")
    tracker = create_tracker(tracker_path, sequence.fps)
    stitcher = TrajectoryRecovery(recovery) if recovery else None
    output, tracking_seconds, input_seconds, suppressed = [], 0.0, 0.0, 0
    for frame, boxes in enumerate(detections.frames, 1):
        started = time.perf_counter()
        image = read_image(sequence, frame, condition)
        input_seconds += time.perf_counter()-started
        if gap.contains(frame):
            suppressed += len(boxes)
            boxes = np.empty((0, 6), dtype=np.float32)
        started = time.perf_counter()
        # Updating even on empty frames advances the Kalman filter and lost-track age.
        tracked = tracker.update(NumpyDetections(boxes), image)
        current = [Track(frame, int(row[4]), tuple(map(float, row[:4])), float(row[5])) for row in tracked]
        if stitcher:
            current = stitcher.update(frame, current)
        tracking_seconds += time.perf_counter()-started
        output.extend(current)
    detector_seconds = float(np.sum(detections.seconds))
    return TrackingRun(output, {
        "frames": sequence.length, "detector_seconds": detector_seconds,
        "tracker_seconds": tracking_seconds, "input_seconds": input_seconds,
        "tracker_fps": sequence.length/max(tracking_seconds, 1e-9),
        "compute_fps": sequence.length/max(detector_seconds+tracking_seconds, 1e-9),
        "suppressed_detections": suppressed, "stitches": stitcher.stitches if stitcher else 0,
    })
