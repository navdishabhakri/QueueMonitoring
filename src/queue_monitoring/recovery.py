"""Online, bounded-gap identity stitching using constant-velocity trajectories.

Only observed boxes are emitted. No GT, future frames, or invented boxes are used.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .data import Track, box_iou


@dataclass(frozen=True)
class RecoveryConfig:
    max_gap: int = 30
    history: int = 5
    min_history: int = 2
    min_iou: float = 0.1
    max_center_distance: float = 0.75
    max_size_ratio: float = 2.0

    def __post_init__(self):
        if self.max_gap < 1 or not 2 <= self.min_history <= self.history:
            raise ValueError("Recovery requires a positive gap and at least two history points")
        if not 0 <= self.min_iou <= 1 or self.max_center_distance <= 0 or self.max_size_ratio < 1:
            raise ValueError("Invalid recovery gates")


class TrajectoryRecovery:
    def __init__(self, config: RecoveryConfig):
        self.config = config
        self.aliases: dict[int, int] = {}
        self.histories: dict[int, deque[Track]] = {}
        self.next_identity = 1
        self.last_frame = 0
        self.stitches = 0

    @staticmethod
    def predict(history: deque[Track], frame: int) -> np.ndarray:
        times = np.array([t.frame for t in history], dtype=float)
        boxes = np.array([t.box for t in history])
        centers = (boxes[:, :2]+boxes[:, 2:])/2
        times -= times.mean()
        velocity = times @ centers / max(float(times @ times), 1e-9)
        return boxes[-1] + np.tile(velocity * (frame-history[-1].frame), 2)

    def update(self, frame: int, tracks: list[Track]) -> list[Track]:
        if frame <= self.last_frame or any(t.frame != frame for t in tracks):
            raise ValueError("Recovery frames must be strictly increasing")
        if len({t.identity for t in tracks}) != len(tracks):
            raise ValueError("Tracker returned duplicate identities")
        self.last_frame = frame
        self.histories = {i: h for i, h in self.histories.items()
                          if frame-h[-1].frame-1 <= self.config.max_gap}
        claimed = {self.aliases[t.identity] for t in tracks if t.identity in self.aliases}
        new = [t for t in tracks if t.identity not in self.aliases]
        candidates = [i for i, h in self.histories.items() if i not in claimed and
                      len(h) >= self.config.min_history]
        if new and candidates:
            predicted = np.array([self.predict(self.histories[i], frame) for i in candidates])
            boxes = np.array([t.box for t in new])
            overlaps = box_iou(predicted, boxes)
            sizes_a = np.maximum(predicted[:, 2:]-predicted[:, :2], 1e-6)
            sizes_b = np.maximum(boxes[:, 2:]-boxes[:, :2], 1e-6)
            distances = np.linalg.norm((predicted[:, None, :2]+predicted[:, None, 2:] -
                                        boxes[None, :, :2]-boxes[None, :, 2:])/2, axis=2)
            distances /= np.linalg.norm(sizes_a, axis=1)[:, None]
            ratios = np.maximum(sizes_a[:, None, :]/sizes_b[None, :, :],
                                sizes_b[None, :, :]/sizes_a[:, None, :]).max(axis=2)
            allowed = ((overlaps >= self.config.min_iou) &
                       (distances <= self.config.max_center_distance) &
                       (ratios <= self.config.max_size_ratio))
            rows, cols = linear_sum_assignment(np.where(allowed, 1-overlaps+distances, 1e6))
            for row, col in zip(rows, cols):
                if not allowed[row, col]:
                    continue
                identity = candidates[row]
                # Retire the previous raw alias so its later return cannot duplicate this ID.
                self.aliases = {raw: i for raw, i in self.aliases.items() if i != identity}
                self.aliases[new[col].identity] = identity
                self.stitches += 1
        output = []
        for track in tracks:
            if track.identity not in self.aliases:
                self.aliases[track.identity] = self.next_identity
                self.next_identity += 1
            identity = self.aliases[track.identity]
            canonical = Track(frame, identity, track.box, track.score)
            self.histories.setdefault(identity, deque(maxlen=self.config.history)).append(canonical)
            output.append(canonical)
        return output
