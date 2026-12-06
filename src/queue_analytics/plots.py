"""Matplotlib helpers shared by the CLI and the dashboard."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as MplPolygon

from .zones import Zones

OUTCOME_COLORS = {"served": "#2a9d8f", "abandoned": "#e63946", "passerby": "#8d99ae",
                  "in_queue": "#f4a261", "lost": "#9b5de5", "unresolved": "#adb5bd"}


def plot_queue_timeline(timeline: pd.DataFrame, gt: pd.DataFrame | None = None,
                        fps: float = 25.0, title: str = "Queue length over time") -> Figure:
    fig = Figure(figsize=(9, 3.2))
    ax = fig.subplots()
    ax.step(timeline["time_s"], timeline["queue_length"], where="post", label="estimated",
            color="#264653")
    if gt is not None:
        f0 = timeline["frame"].iloc[0]
        ax.step((gt["frame"] - f0) / fps, gt["queue_length"], where="post", ls="--",
                label="ground truth", color="#e76f51")
    ax.set_xlim(left=0)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("customers waiting")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_trajectories(features: pd.DataFrame, records: pd.DataFrame, zones: Zones,
                      frame_size: tuple[int, int] = (1280, 720)) -> Figure:
    fig = Figure(figsize=(9, 5.2))
    ax = fig.subplots()
    ax.add_patch(MplPolygon(zones.queue, closed=True, alpha=0.18, color="#457b9d", label="queue zone"))
    ax.add_patch(MplPolygon(zones.service, closed=True, alpha=0.18, color="#e9c46a", label="service zone"))
    best = {}
    if len(records):
        order = ["served", "abandoned", "in_queue", "lost", "unresolved", "passerby"]
        for tid, grp in records.groupby("track_id"):
            best[tid] = sorted(grp["outcome"], key=order.index)[0]
    for tid, g in features.groupby("track_id"):
        outcome = best.get(tid)
        ax.plot(g["sx"], g["sy"], lw=1.0, alpha=0.8,
                color=OUTCOME_COLORS.get(outcome, "#ced4da"))
    for o, c in OUTCOME_COLORS.items():
        if o in set(best.values()):
            ax.plot([], [], color=c, label=o)
    ax.set_xlim(0, frame_size[0])
    ax.set_ylim(frame_size[1], 0)       # image coordinates
    ax.set_aspect("equal")
    ax.set_title("Foot-point trajectories by outcome")
    ax.legend(loc="lower left", fontsize=8, ncol=3)
    fig.tight_layout()
    return fig
