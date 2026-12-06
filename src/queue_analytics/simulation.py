"""Controlled simulated trajectories with known ground truth (Phase 8 validation).

The README is explicit that no real waiting-time labels exist, so queue logic is validated on
synthetic scenes where the true outcome and waiting time of every person are known.

Actors (all produce MOT-format boxes, foot point = bottom centre):
  served      joins the FIFO queue, waits, is served, leaves
  abandoner   joins the queue, runs out of patience, walks away
  through     walks straight across the queue zone (passerby)
  stopper     walks into the zone, stands briefly (< min_wait) and moves on (passerby)
  outside     walks along the bottom of the frame, never enters a zone
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class ScenarioConfig:
    duration_s: float = 150.0
    fps: float = 25.0
    seed: int = 0
    n_customers: int = 14
    abandon_prob: float = 0.25
    n_through: int = 6
    n_stoppers: int = 2
    n_outside: int = 4
    service_time_range: tuple = (4.0, 8.0)
    patience_range: tuple = (6.0, 12.0)
    stopper_pause_range: tuple = (1.2, 2.2)
    walk_speed_bh_s: float = 0.8
    body_h: float = 200.0
    body_w: float = 80.0
    slot_spacing: float = 80.0
    queue_head_x: float = 860.0
    lane_y: float = 480.0
    service_spot: tuple = (1000.0, 480.0)
    max_queue: int = 7
    jitter_px: float = 1.5
    last_arrival_margin_s: float = 40.0


@dataclass
class SimulationResult:
    tracks: pd.DataFrame
    ground_truth: pd.DataFrame      # one row per actor
    queue_length_gt: pd.DataFrame   # frame, queue_length
    config: ScenarioConfig = field(default_factory=ScenarioConfig)


class _Actor:
    def __init__(self, aid, kind, spawn_f, x, y, **kw):
        self.id, self.kind, self.spawn_f = aid, kind, spawn_f
        self.x, self.y = x, y
        self.state = "queue" if kind in ("served", "abandoner") else "script"
        self.dy = kw.get("dy", 0.0)
        self.patience_f = kw.get("patience_f")
        self.service_f = kw.get("service_f")
        self.waypoints = kw.get("waypoints", [])   # [(x, y, pause_frames)]
        self.pause_left = 0
        self.arrive_f: Optional[int] = None
        self.wait_end_f: Optional[int] = None
        self.service_arrive_f: Optional[int] = None
        self.service_done_f: Optional[int] = None
        self.target = None
        self.final: Optional[str] = None
        self.active = True


def _step_towards(a: _Actor, tx: float, ty: float, step: float) -> bool:
    """Move a toward (tx, ty); return True if it is (now) at the target."""
    d = float(np.hypot(tx - a.x, ty - a.y))
    if d <= step:
        a.x, a.y = tx, ty
        return True
    a.x += (tx - a.x) / d * step
    a.y += (ty - a.y) / d * step
    return False


def simulate(cfg: ScenarioConfig) -> SimulationResult:
    rng = np.random.default_rng(cfg.seed)
    fps = cfg.fps
    n_frames = int(cfg.duration_s * fps)
    speed = cfg.walk_speed_bh_s * cfg.body_h / fps          # px per frame
    spawn_hi = max(1, int((cfg.duration_s - cfg.last_arrival_margin_s) * fps))

    actors: list[_Actor] = []
    aid = 0
    for _ in range(cfg.n_customers):
        kind = "abandoner" if rng.random() < cfg.abandon_prob else "served"
        actors.append(_Actor(
            aid, kind, int(rng.integers(1, spawn_hi)), -60.0, cfg.lane_y,
            dy=float(rng.uniform(-8, 8)),
            patience_f=int(rng.uniform(*cfg.patience_range) * fps),
            service_f=int(rng.uniform(*cfg.service_time_range) * fps)))
        aid += 1
    for _ in range(cfg.n_through):
        y = float(rng.uniform(400, 560))
        l2r = bool(rng.random() < 0.5)
        x0, x1 = (-60.0, 1340.0) if l2r else (1340.0, -60.0)
        actors.append(_Actor(aid, "through", int(rng.integers(1, n_frames - 300)), x0, y,
                             waypoints=[(x1, y, 0)]))
        aid += 1
    for _ in range(cfg.n_stoppers):
        y, sx = float(rng.uniform(400, 560)), float(rng.uniform(350, 800))
        pause = int(rng.uniform(*cfg.stopper_pause_range) * fps)
        actors.append(_Actor(aid, "stopper", int(rng.integers(1, n_frames - 300)), -60.0, y,
                             waypoints=[(sx, y, pause), (1340.0, y, 0)]))
        aid += 1
    for _ in range(cfg.n_outside):
        y = float(rng.uniform(655, 700))
        actors.append(_Actor(aid, "outside", int(rng.integers(1, n_frames - 300)), -60.0, y,
                             waypoints=[(1340.0, y, 0)]))
        aid += 1

    queue: list[_Actor] = []
    server_busy: Optional[_Actor] = None
    rows = []
    for f in range(1, n_frames + 1):
        # spawn
        for a in actors:
            if a.spawn_f == f and a.kind in ("served", "abandoner"):
                if len(queue) >= cfg.max_queue:
                    a.active = False                        # balks: too long
                else:
                    queue.append(a)
        # queue actors walk to their slot
        for idx, a in enumerate(queue):
            if a.spawn_f > f:
                continue
            tx, ty = cfg.queue_head_x - cfg.slot_spacing * idx, cfg.lane_y + a.dy
            at = _step_towards(a, tx, ty, speed)
            if at and a.arrive_f is None:
                a.arrive_f = f
        # abandon
        for a in list(queue):
            if (a.kind == "abandoner" and a.arrive_f is not None
                    and f - a.arrive_f >= a.patience_f):
                queue.remove(a)
                a.state, a.wait_end_f, a.final = "leave_up", f, "abandoned"
                a.target = (a.x - 150.0, 60.0)
        # server takes head of queue
        if server_busy is None and queue:
            head = queue[0]
            if head.arrive_f is not None and (head.x, head.y) == (
                    cfg.queue_head_x, cfg.lane_y + head.dy):
                queue.pop(0)
                head.state, head.wait_end_f, head.final = "to_service", f, "served"
                server_busy = head
        # other states
        for a in actors:
            if not a.active or a.spawn_f > f:
                continue
            if a.state == "to_service":
                if _step_towards(a, cfg.service_spot[0], cfg.service_spot[1] + a.dy, speed):
                    a.state, a.service_arrive_f = "in_service", f
            elif a.state == "in_service":
                if f - a.service_arrive_f >= a.service_f:
                    a.state, a.service_done_f = "leave_right", f
                    server_busy = None
            elif a.state == "leave_right":
                if _step_towards(a, 1340.0, a.y, speed):
                    a.active = False                         # walked out of the scene
            elif a.state == "leave_up":
                if _step_towards(a, a.target[0], a.target[1], speed):
                    a.active = False
            elif a.state == "script":
                if a.pause_left > 0:
                    a.pause_left -= 1
                elif a.waypoints:
                    tx, ty, pause = a.waypoints[0]
                    if _step_towards(a, tx, ty, speed):
                        a.waypoints.pop(0)
                        a.pause_left = pause
                        if not a.waypoints and pause == 0:
                            a.active = False                 # finished its route
        # emit observations
        for a in actors:
            if not a.active or a.spawn_f > f:
                continue
            h = cfg.body_h + rng.normal(0, 2.0)
            w = cfg.body_w + rng.normal(0, 1.5)
            fx = a.x + rng.normal(0, cfg.jitter_px)
            fy = a.y + rng.normal(0, cfg.jitter_px)
            rows.append((f, a.id, fx - w / 2, fy - h, w, h, 0.9))

    tracks = pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "w", "h", "conf"])

    gt_rows, diff = [], np.zeros(n_frames + 2, dtype=int)
    for a in actors:
        if a.kind in ("served", "abandoner") and a.arrive_f is not None:
            end = a.wait_end_f if a.wait_end_f is not None else n_frames
            outcome = a.final or "in_queue"
            diff[a.arrive_f] += 1
            diff[end + 1] -= 1
            gt_rows.append((a.id, a.kind, outcome, a.arrive_f, end, (end - a.arrive_f) / fps))
        elif a.kind in ("served", "abandoner"):
            continue                                        # balked: never observed
        else:
            outcome = "none" if a.kind == "outside" else "passerby"
            gt_rows.append((a.id, a.kind, outcome, None, None, np.nan))
    gt = pd.DataFrame(gt_rows, columns=["track_id", "kind", "expected_outcome",
                                        "gt_wait_start_frame", "gt_wait_end_frame", "gt_wait_s"])
    q_gt = pd.DataFrame({"frame": np.arange(1, n_frames + 1),
                         "queue_length": np.cumsum(diff)[1:n_frames + 1]})
    return SimulationResult(tracks, gt, q_gt, cfg)


def apply_dropouts(tracks: pd.DataFrame, rate_per_s: float, len_range_s: tuple,
                   fps: float, seed: int = 0) -> pd.DataFrame:
    """Remove contiguous runs of detections (simulated missed detections / occlusions)."""
    if rate_per_s <= 0:
        return tracks.copy()
    rng = np.random.default_rng(seed + 10_000)
    drop = []
    for tid, g in tracks.groupby("track_id"):
        frames = g["frame"].to_numpy()
        n_events = rng.poisson(rate_per_s * len(frames) / fps)
        for _ in range(n_events):
            start = int(rng.choice(frames))
            length = int(rng.uniform(*len_range_s) * fps)
            drop.append(g[(g["frame"] >= start) & (g["frame"] < start + length)].index)
    if not drop:
        return tracks.copy()
    idx = np.unique(np.concatenate([np.asarray(d) for d in drop]))
    return tracks.drop(index=idx).reset_index(drop=True)
