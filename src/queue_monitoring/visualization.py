"""Trajectory tables, plots, and annotated video exports."""
from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from .data import Sequence, Track
from .evaluation import write_csv
from .tracking import ImageCondition, read_image


def color(identity: int) -> tuple[int, int, int]:
    return tuple(int(x) for x in np.random.default_rng(identity).integers(50, 256, 3))


def export_trajectories(path: Path, tracks: list[Track], fps: int) -> None:
    rows = [{"frame": t.frame, "time_seconds": (t.frame-1)/fps, "track_id": t.identity,
             "foot_x": (t.box[0]+t.box[2])/2, "foot_y": t.box[3],
             "x1": t.box[0], "y1": t.box[1], "x2": t.box[2], "y2": t.box[3],
             "confidence": t.score} for t in tracks]
    write_csv(path, rows, ["frame", "time_seconds", "track_id", "foot_x", "foot_y",
                          "x1", "y1", "x2", "y2", "confidence"])


def plot_trajectories(path: Path, sequence: Sequence, tracks: list[Track]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    by_identity = defaultdict(list)
    for track in tracks:
        by_identity[track.identity].append(((track.box[0]+track.box[2])/2, track.box[3]))
    figure = Figure(figsize=(12, 7))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.imshow(cv2.cvtColor(read_image(sequence, 1, ImageCondition()), cv2.COLOR_BGR2RGB))
    for identity, points in by_identity.items():
        points = np.array(points)
        axis.plot(points[:, 0], points[:, 1], color=np.array(color(identity)[::-1])/255, linewidth=1, alpha=0.8)
    axis.set_title(f"{sequence.name}: observed pedestrian footpoint trajectories")
    axis.set_xlim(0, sequence.width)
    axis.set_ylim(sequence.height, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    figure.clear()


def render_video(path: Path, sequence: Sequence, tracks: list[Track],
                 condition: ImageCondition = ImageCondition(), trail_length: int = 30) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), sequence.fps,
                             (sequence.width, sequence.height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer: {path}")
    by_frame, trails = defaultdict(list), defaultdict(lambda: deque(maxlen=trail_length))
    for track in tracks:
        by_frame[track.frame].append(track)
    try:
        for frame in range(1, sequence.length+1):
            image = read_image(sequence, frame, condition)
            for track in by_frame[frame]:
                x1, y1, x2, y2 = map(int, track.box)
                trails[track.identity].append(((x1+x2)//2, y2))
                ink = color(track.identity)
                cv2.rectangle(image, (x1, y1), (x2, y2), ink, 2)
                cv2.putText(image, f"ID {track.identity}", (x1, max(20, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, 2)
                points = np.array(trails[track.identity], dtype=np.int32)
                if len(points) > 1:
                    cv2.polylines(image, [points], False, ink, 2)
            cv2.putText(image, f"{sequence.name} | frame {frame}/{sequence.length}",
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(image)
    finally:
        writer.release()


def plot_comparison(path: Path, rows: list[dict]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    rows = [r for r in rows if r["sequence"] == "COMBINED"]
    if not rows:
        return
    labels = [r["tracker"] for r in rows]
    figure = Figure(figsize=(14, 5))
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    x = np.arange(len(rows))
    for offset, metric in enumerate(["HOTA", "IDF1", "MOTA"]):
        axes[0].bar(x+(offset-1)*0.25, [r[metric] for r in rows], 0.25, label=metric)
    axes[0].legend()
    axes[0].set_title("Tracking quality (fraction)")
    axes[1].bar(x, [r["IDSW"] for r in rows])
    axes[1].set_title("Identity switches")
    axes[2].bar(x, [r["compute_fps"] for r in rows])
    axes[2].set_title("Detector + tracker compute FPS")
    for axis in axes:
        axis.set_xticks(x, labels, rotation=30, ha="right")
        axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    figure.clear()


def plot_robustness(output: Path, metrics: list[dict], recovery: list[dict]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    combined = [r for r in metrics if r["sequence"] == "COMBINED"]
    scenarios = list(dict.fromkeys(r["scenario"] for r in combined))
    trackers = list(dict.fromkeys(r["tracker"] for r in combined))
    figure = Figure(figsize=(18, 5))
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    for axis, metric in zip(axes, ("HOTA", "IDF1", "MOTA")):
        for tracker in trackers:
            values = {r["scenario"]: r[metric] for r in combined if r["tracker"] == tracker}
            axis.plot(range(len(scenarios)), [values[s] for s in scenarios], marker="o", label=tracker)
        axis.set_xticks(range(len(scenarios)), scenarios, rotation=30, ha="right")
        axis.set_title(metric)
        axis.set_ylabel("Score (fraction)")
        axis.grid(alpha=0.2)
    axes[-1].legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(output/"robustness_comparison.png", dpi=150)
    figure.clear()

    figure = Figure(figsize=(10, 5))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for tracker in trackers:
        rows = sorted([r for r in recovery if r["tracker"] == tracker and r["sequence"] == "COMBINED"
                       and r["event_type"] == "artificial" and r["scenario"].startswith("gap_")],
                      key=lambda r: int(r["scenario"].split("_")[-1]))
        axis.plot([int(r["scenario"].split("_")[-1]) for r in rows],
                  [r["identity_recovery_rate"] if r["identity_recovery_rate"] is not None else np.nan for r in rows],
                  marker="o", label=tracker)
    axis.set(xlabel="Detection gap (consecutive frames)", ylabel="Same-identity recovery / eligible events", ylim=(-0.05, 1.05))
    axis.grid(alpha=0.2)
    axis.legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(output/"gap_recovery.png", dpi=150)
    figure.clear()
