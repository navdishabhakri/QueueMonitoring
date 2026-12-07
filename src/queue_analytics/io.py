"""Read/write MOT-format track files (ByteTrack / BoT-SORT output)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MOT_COLUMNS = ["frame", "track_id", "x", "y", "w", "h", "conf"]


def load_tracks(source) -> pd.DataFrame:
    """Load tracks from a path or file-like object.

    Accepts MOT text files (no header; first 7 columns = frame,id,x,y,w,h,conf; extra
    columns such as the MOT17 class/visibility fields are ignored) or a CSV with a header
    containing the MOT_COLUMNS names.
    """
    df = pd.read_csv(source, header=None, comment="#")
    first = df.iloc[0].astype(str).str.lower().tolist()
    if "track_id" in first or "frame" in first:  # header row present
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source)
        df.columns = [str(c).strip().lower() for c in df.columns]
        df = df.rename(columns={"id": "track_id"})
    else:
        if df.shape[1] < 6:
            raise ValueError("Track file needs at least 6 columns: frame,id,x,y,w,h")
        df = df.iloc[:, :7].copy()
        df.columns = MOT_COLUMNS[: df.shape[1]]
    if "conf" not in df.columns:
        df["conf"] = 1.0
    return validate_tracks(df[MOT_COLUMNS])


def validate_tracks(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in MOT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df.empty:
        raise ValueError("Track data must contain at least one observation")
    out = df.copy()
    for c in MOT_COLUMNS:
        out[c] = pd.to_numeric(out[c], errors="raise")
        if not np.isfinite(out[c].to_numpy(dtype=float)).all():
            raise ValueError(f"{c} must contain only finite numbers")
    for c in ("frame", "track_id"):
        if (out[c] % 1 != 0).any():
            raise ValueError(f"{c} must contain integers")
        out[c] = out[c].astype(int)
    if (out["frame"] < 1).any() or (out["track_id"] < 0).any():
        raise ValueError("Frames must start at 1 and track IDs must be nonnegative")
    for c in ("x", "y", "w", "h", "conf"):
        out[c] = out[c].astype(float)
    if (out["w"] <= 0).any() or (out["h"] <= 0).any():
        raise ValueError("Bounding boxes must have positive width and height")
    if out.duplicated(["frame", "track_id"]).any():
        raise ValueError("Duplicate (frame, track_id) rows found")
    return out.sort_values(["track_id", "frame"]).reset_index(drop=True)


def save_tracks(df: pd.DataFrame, path: str | Path) -> None:
    """Write in MOT text format (no header)."""
    df[MOT_COLUMNS].to_csv(path, header=False, index=False, float_format="%.3f")
