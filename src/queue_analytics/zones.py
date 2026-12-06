"""Polygon queue regions (Phase 8: polygon-based queue regions)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ZonesConfig


def points_in_polygon(points, polygon) -> np.ndarray:
    """Vectorised ray-casting point-in-polygon test. Returns a bool array (N,)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    poly = np.asarray(polygon, dtype=float)
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        crosses = (yi > y) != (yj > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_int = (xj - xi) * (y - yi) / (yj - yi) + xi
        inside ^= crosses & (x < x_int)
        j = i
    return inside


def polygon_area(polygon) -> float:
    p = np.asarray(polygon, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygon_centroid(polygon) -> tuple[float, float]:
    p = np.asarray(polygon, dtype=float)
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area6 = 3.0 * cross.sum()
    if abs(area6) < 1e-9:
        return float(x.mean()), float(y.mean())
    return float(((x + x1) * cross).sum() / area6), float(((y + y1) * cross).sum() / area6)


@dataclass
class Zones:
    queue: np.ndarray
    service: np.ndarray

    @classmethod
    def from_config(cls, cfg: ZonesConfig) -> "Zones":
        return cls(np.asarray(cfg.queue_polygon, float), np.asarray(cfg.service_polygon, float))

    @property
    def service_point(self) -> tuple[float, float]:
        """Where customers head to; used for direction-of-motion features."""
        return polygon_centroid(self.service)

    def membership(self, points) -> tuple[np.ndarray, np.ndarray]:
        return points_in_polygon(points, self.queue), points_in_polygon(points, self.service)
