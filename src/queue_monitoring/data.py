"""MOT17 input/output. Internal boxes are zero-based, continuous XYXY."""
from __future__ import annotations

import configparser
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Sequence:
    path: Path
    name: str
    fps: int
    length: int
    width: int
    height: int
    image_dir: str
    extension: str

    @classmethod
    def load(cls, path: str | Path, max_frames: int | None = None) -> Sequence:
        path = Path(path).resolve()
        config = configparser.ConfigParser()
        if not config.read(path / "seqinfo.ini"):
            raise FileNotFoundError(path / "seqinfo.ini")
        info = config["Sequence"]
        length = info.getint("seqLength")
        if max_frames is not None:
            if max_frames < 1:
                raise ValueError("max_frames must be positive or None")
            length = min(length, max_frames)
        sequence = cls(path, path.name, info.getint("frameRate"), length,
                       info.getint("imWidth"), info.getint("imHeight"),
                       info.get("imDir", "img1"), info.get("imExt", ".jpg"))
        if min(sequence.fps, sequence.length, sequence.width, sequence.height) < 1:
            raise ValueError("Invalid sequence dimensions, length, or frame rate")
        return sequence

    def image_path(self, frame: int) -> Path:
        return self.path / self.image_dir / f"{frame:06d}{self.extension}"


@dataclass(frozen=True)
class Track:
    frame: int
    identity: int
    box: tuple[float, float, float, float]
    score: float = 1.0


@dataclass(frozen=True)
class GroundTruth:
    frame: int
    identity: int
    box: tuple[float, float, float, float]
    visibility: float


def load_ground_truth(sequence: Sequence) -> list[GroundTruth]:
    """Valid pedestrians for diagnostics; official evaluation keeps ignore classes."""
    records = []
    with (sequence.path / "gt" / "gt.txt").open(newline="") as handle:
        for row in csv.reader(handle):
            frame, identity = int(row[0]), int(row[1])
            if not 1 <= frame <= sequence.length or int(row[6]) != 1 or int(row[7]) != 1:
                continue
            x, y, width, height = map(float, row[2:6])
            records.append(GroundTruth(frame, identity, (x-1, y-1, x-1+width, y-1+height), float(row[8])))
    return records


def box_iou(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) -
                              np.maximum(a[:, None, :2], b[None, :, :2])).prod(axis=2)
    union = (np.maximum(0, a[:, 2:]-a[:, :2]).prod(axis=1)[:, None] +
             np.maximum(0, b[:, 2:]-b[:, :2]).prod(axis=1)[None, :] - intersection)
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def match_boxes(a, b, threshold: float = 0.5) -> list[tuple[int, int]]:
    """Maximum-cardinality one-to-one IoU matching, then maximum overlap."""
    overlaps = box_iou(a, b)
    if not overlaps.size:
        return []
    rows, cols = linear_sum_assignment(np.where(overlaps >= threshold, 1-overlaps, 1e6))
    return [(int(i), int(j)) for i, j in zip(rows, cols) if overlaps[i, j] >= threshold]


def write_mot(path: Path, tracks: list[Track]) -> None:
    """Write the ten-column MOTChallenge format, restoring one-based origins."""
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        for track in sorted(tracks, key=lambda t: (t.frame, t.identity)):
            x1, y1, x2, y2 = track.box
            if (track.frame, track.identity) in seen:
                raise ValueError("Duplicate identity in a frame")
            if track.frame < 1 or track.identity < 1 or x2 <= x1 or y2 <= y1:
                raise ValueError("Invalid track")
            if not np.isfinite([*track.box, track.score]).all():
                raise ValueError("Non-finite track")
            seen.add((track.frame, track.identity))
            writer.writerow([track.frame, track.identity, x1+1, y1+1, x2-x1, y2-y1,
                             track.score, -1, -1, -1])
