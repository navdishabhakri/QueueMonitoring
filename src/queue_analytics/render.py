"""Annotated output video: every tracked ID, its queue state, wait timer, roster and event log.

Works on (a) a plain synthetic canvas, (b) a real video file, or (c) a folder of frames such as
MOT17's ``img1/``. Needs OpenCV (``opencv-python``); H.264 encoding uses ``imageio-ffmpeg`` when
available (plays in browsers / VS Code), otherwise OpenCV's mp4v writer.

States are derived from the *offline* analysis (records), so a wait timer starts from the moment
the person actually stopped, not from the moment the 3 s rule confirmed it.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .analytics import AnalysisResult

PANEL_W = 340
# BGR colours
COLORS = {
    "TRACKED": (190, 190, 190), "IN ZONE": (0, 220, 255), "WAITING": (0, 150, 255),
    "TO COUNTER": (230, 200, 0), "SERVED": (90, 200, 90), "LEAVING": (90, 90, 240),
    "ABANDONED": (60, 60, 230), "PASSERBY": (160, 160, 160), "LOST": (200, 90, 200),
}


# ----------------------------------------------------------------------------- state logic
def frame_status(visits: list[dict], f: int, fps: float) -> tuple[str, Optional[float]]:
    """Label shown for one track at frame ``f`` -> (state name, wait seconds or None)."""
    if not visits or f < visits[0]["entry_frame"]:
        return "TRACKED", None
    v = [r for r in visits if r["entry_frame"] <= f][-1]
    ws, we, ss, out = (v["wait_start_frame"], v["wait_end_frame"],
                       v["service_start_frame"], v["outcome"])
    ended = f > v["exit_frame"]
    waiting = ws is not None and we is not None and we > ws and ws <= f <= we
    timer = (f - ws) / fps if ws is not None else None
    if out == "served":
        if ss is not None and f >= ss:
            return "SERVED", None
        if waiting:
            return "WAITING", timer
        return ("TO COUNTER", None) if (we is not None and f > we and we > ws) else ("IN ZONE", None)
    if out == "abandoned":
        if waiting:
            return "WAITING", timer
        if ws is not None and f > we:
            return ("ABANDONED", None) if ended else ("LEAVING", None)
        return "IN ZONE", None
    if out == "passerby":
        return ("PASSERBY", None) if ended else ("IN ZONE", None)
    if out == "lost":
        if ws is not None and ws <= f <= we:
            return "WAITING", timer
        return ("LOST", None) if ended else ("IN ZONE", None)
    if out == "in_queue":
        return ("WAITING", timer) if (ws is not None and f >= ws) else ("IN ZONE", None)
    return "IN ZONE", None


def build_events(records: pd.DataFrame, fps: float) -> list[tuple[int, str, str]]:
    """(frame, text, state-for-colour) for the on-screen event log, sorted by frame."""
    ev = []
    for r in records.to_dict("records"):
        tid = int(r["track_id"])
        ev.append((int(r["entry_frame"]), f"ID {tid} entered zone", "IN ZONE"))
        ws, out = r["wait_start_frame"], r["outcome"]
        if ws is not None and not pd.isna(ws) and out in ("served", "abandoned", "in_queue", "lost") \
                and (pd.isna(r["wait_end_frame"]) or r["wait_end_frame"] > ws):
            ev.append((int(ws), f"ID {tid} joined queue", "WAITING"))
        if out == "served":
            w = r["wait_time_s"]
            txt = f"ID {tid} served (waited {w:.1f}s)" if w and w > 0 else f"ID {tid} served (no wait)"
            ev.append((int(r["service_start_frame"]), txt, "SERVED"))
        elif out == "abandoned":
            ev.append((int(r["exit_frame"]), f"ID {tid} abandoned after {r['wait_time_s']:.1f}s", "ABANDONED"))
        elif out == "passerby":
            ev.append((int(r["exit_frame"]), f"ID {tid} passed through", "PASSERBY"))
        elif out == "lost":
            ev.append((int(r["exit_frame"]), f"ID {tid} track lost in zone", "LOST"))
    return sorted(ev, key=lambda e: e[0])


# ----------------------------------------------------------------------------- frame source
class _Source:
    def __init__(self, source, size, cv2):
        self.cv2, self.kind, self.cap, self.files, self._next = cv2, "blank", None, [], 0
        if source is None:
            self.size = size
            return
        p = Path(source)
        if p.is_dir():
            self.kind = "dir"
            self.files = sorted(q for q in p.iterdir() if q.suffix.lower() in (".jpg", ".jpeg", ".png"))
            if not self.files:
                raise FileNotFoundError(f"No images in {p}")
            h, w = cv2.imread(str(self.files[0])).shape[:2]
            self.size = (w, h)
        else:
            self.kind = "video"
            self.cap = cv2.VideoCapture(str(p))
            if not self.cap.isOpened():
                raise FileNotFoundError(f"Cannot open video {p}")
            self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or None

    def get(self, f: int):
        """MOT frame numbers are 1-based."""
        cv2 = self.cv2
        if self.kind == "dir":
            return cv2.imread(str(self.files[f - 1])) if 0 < f <= len(self.files) else None
        if self.kind == "video":
            if f - 1 != self._next:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1)
            ok, img = self.cap.read()
            self._next = f
            return img if ok else None
        return None


class _Writer:
    def __init__(self, path, size, fps, cv2):
        self.size, self.cv2 = size, cv2
        try:
            import imageio_ffmpeg
            self.w = imageio_ffmpeg.write_frames(str(path), size, fps=fps, codec="libx264", pix_fmt_in="bgr24",
                                                 pix_fmt_out="yuv420p", quality=6, macro_block_size=2,
                                                 ffmpeg_log_level="error")
            self.w.send(None)
            self.kind = "h264"
        except Exception:  # noqa: BLE001 - fall back to OpenCV
            self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            self.kind = "mp4v"

    def write(self, img):
        if self.kind == "h264":
            self.w.send(np.ascontiguousarray(img).tobytes())
        else:
            self.w.write(img)

    def close(self):
        self.w.close() if self.kind == "h264" else self.w.release()


# ----------------------------------------------------------------------------- rendering
def render_video(result: AnalysisResult, out_path, source=None, frame_size=(1280, 720),
                 start_frame: Optional[int] = None, end_frame: Optional[int] = None,
                 trail: int = 45, scale: float = 1.0, progress: bool = False) -> dict:
    """Write the annotated video. Returns {'frames': n, 'codec': 'h264'|'mp4v', 'size': (w, h)}."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise ImportError("render needs OpenCV: pip install opencv-python") from exc

    cfg, feats, recs = result.config, result.features, result.records
    fps = cfg.fps
    src = _Source(source, frame_size, cv2)
    W, H = src.size
    PW = PANEL_W
    out_size = (W + PW, H)
    if scale != 1.0:
        out_size = (int((W + PW) * scale) // 2 * 2, int(H * scale) // 2 * 2)
    elif out_size[0] % 2 or out_size[1] % 2:
        out_size = (out_size[0] // 2 * 2, out_size[1] // 2 * 2)

    visits: dict[int, list[dict]] = {}
    for r in recs.sort_values("entry_frame").to_dict("records"):
        visits.setdefault(int(r["track_id"]), []).append(r)
    events = build_events(recs, fps)
    ev_frames = [e[0] for e in events]
    served = recs[recs["outcome"] == "served"]
    served_t = sorted(served["service_start_frame"].astype(int))
    aband_t = sorted(recs.loc[recs["outcome"] == "abandoned", "exit_frame"].astype(int))
    passer_t = sorted(recs.loc[recs["outcome"] == "passerby", "exit_frame"].astype(int))
    queue_poly = np.asarray(cfg.zones.queue_polygon, np.int32)
    serv_poly = np.asarray(cfg.zones.service_polygon, np.int32)

    by_frame = {f: g for f, g in feats.groupby("frame")}
    f0 = start_frame if start_frame is not None else int(feats["frame"].min())
    f1 = end_frame if end_frame is not None else int(feats["frame"].max())
    ts = max(0.5, H / 720.0)  # text scale
    font = cv2.FONT_HERSHEY_SIMPLEX
    trails: dict[int, deque] = {}
    last_seen: dict[int, int] = {}
    writer = _Writer(out_path, out_size, fps, cv2)

    def label(img, text, org, color, placed, scale_=0.5):
        """Draw an ID label; if it would overlap one already drawn this frame, stack it higher."""
        (tw, th), bl = cv2.getTextSize(text, font, scale_ * ts, 1)
        x, y = max(int(org[0]), 0), int(org[1])
        step = th + bl + 6
        for _ in range(8):
            rect = (x, y - th - bl - 2, x + tw + 6, y + 2)
            if not any(rect[0] < p[2] and p[0] < rect[2] and rect[1] < p[3] and p[1] < rect[3] for p in placed):
                break
            y -= step
        y = max(y, th + bl + 4)
        rect = (x, y - th - bl - 2, x + tw + 6, y + 2)
        placed.append(rect)
        cv2.rectangle(img, rect[:2], rect[2:], color, -1)
        cv2.putText(img, text, (x + 3, y - bl // 2), font, scale_ * ts, (20, 20, 20), 1, cv2.LINE_AA)

    n = 0
    try:
        for f in range(f0, f1 + 1):
            base = src.get(f)
            if base is None:
                base = np.full((H, W, 3), (34, 30, 28), np.uint8)
            scene = base.copy()
            ov = scene.copy()
            cv2.fillPoly(ov, [queue_poly], (200, 140, 60))
            cv2.fillPoly(ov, [serv_poly], (60, 170, 230))
            scene = cv2.addWeighted(ov, 0.22, scene, 0.78, 0)
            cv2.polylines(scene, [queue_poly], True, (230, 170, 90), 2, cv2.LINE_AA)
            cv2.polylines(scene, [serv_poly], True, (90, 190, 240), 2, cv2.LINE_AA)
            qx, qy = queue_poly[:, 0].min(), queue_poly[:, 1].min()
            sx, sy = serv_poly[:, 0].min(), serv_poly[:, 1].min()
            cv2.putText(scene, "QUEUE ZONE", (int(qx) + 8, int(qy) + int(22 * ts)), font, 0.6 * ts, (230, 170, 90), 2, cv2.LINE_AA)
            cv2.putText(scene, "SERVICE ZONE", (int(sx) + 8, int(sy) + int(22 * ts)), font, 0.6 * ts, (90, 190, 240), 2, cv2.LINE_AA)

            roster, placed = [], []
            g = by_frame.get(f)
            if g is not None:
                for row in g.sort_values('sx').itertuples():
                    tid = int(row.track_id)
                    st, timer = frame_status(visits.get(tid, []), f, fps)
                    col = COLORS[st]
                    trails.setdefault(tid, deque(maxlen=trail)).append((int(row.sx), int(row.sy)))
                    last_seen[tid] = f
                    if len(trails[tid]) > 1:
                        cv2.polylines(scene, [np.array(trails[tid], np.int32)], False, col, 2, cv2.LINE_AA)
                    x, y, w, h = int(row.x), int(row.y), int(row.w), int(row.h)
                    cv2.rectangle(scene, (x, y), (x + w, y + h), col, 2)
                    cv2.circle(scene, (int(row.sx), int(row.sy)), 4, col, -1)
                    txt = f"ID {tid} {st}" + (f" {timer:.1f}s" if timer is not None else "")
                    label(scene, txt, (x, max(y, 18 * ts)), col, placed)
                    if st == "WAITING":
                        v = [r for r in visits[tid] if r["entry_frame"] <= f][-1]
                        roster.append((v["wait_start_frame"], tid, timer))
            for tid in [t for t, ls in last_seen.items() if f - ls > 30]:
                trails.pop(tid, None); last_seen.pop(tid)

            # ---- side panel
            panel = np.full((H, PW, 3), (40, 36, 34), np.uint8)
            y = int(30 * ts)
            cv2.putText(panel, "QUEUE MONITOR", (14, y), font, 0.75 * ts, (255, 255, 255), 2, cv2.LINE_AA)
            y += int(26 * ts)
            cv2.putText(panel, f"frame {f}   t = {(f - int(feats['frame'].min())) / fps:6.1f} s", (14, y), font, 0.5 * ts, (200, 200, 200), 1, cv2.LINE_AA)
            n_srv, n_ab, n_pa = bisect_right(served_t, f), bisect_right(aband_t, f), bisect_right(passer_t, f)
            done = served[served["service_start_frame"] <= f]
            avg = f"{done['wait_time_s'].mean():.1f} s" if len(done) else "-"
            for k, (a, b, c) in enumerate([("In queue now", str(len(roster)), COLORS["WAITING"]),
                                           ("Served", str(n_srv), COLORS["SERVED"]),
                                           ("Abandoned", str(n_ab), COLORS["ABANDONED"]),
                                           ("Passersby", str(n_pa), COLORS["PASSERBY"]),
                                           ("Avg wait (served)", avg, (230, 230, 230))]):
                y += int(26 * ts)
                cv2.putText(panel, a, (14, y), font, 0.55 * ts, (210, 210, 210), 1, cv2.LINE_AA)
                cv2.putText(panel, b, (int(PW - 14 - 12 * len(b) * ts), y), font, 0.65 * ts, c, 2, cv2.LINE_AA)
            y += int(34 * ts)
            cv2.putText(panel, "QUEUE ORDER (join order)", (14, y), font, 0.55 * ts, (230, 170, 90), 1, cv2.LINE_AA)
            for k, (_, tid, timer) in enumerate(sorted(roster)[:8], 1):
                y += int(22 * ts)
                cv2.putText(panel, f"{k}. ID {tid}", (22, y), font, 0.55 * ts, COLORS["WAITING"], 1, cv2.LINE_AA)
                cv2.putText(panel, f"{timer:5.1f} s", (int(PW - 100), y), font, 0.55 * ts, (230, 230, 230), 1, cv2.LINE_AA)
            if not roster:
                y += int(22 * ts)
                cv2.putText(panel, "(empty)", (22, y), font, 0.5 * ts, (150, 150, 150), 1, cv2.LINE_AA)
            y = max(y + int(34 * ts), int(H * 0.52))
            cv2.putText(panel, "EVENTS", (14, y), font, 0.55 * ts, (230, 170, 90), 1, cv2.LINE_AA)
            for e_f, e_txt, e_st in events[max(0, bisect_right(ev_frames, f) - 9):bisect_right(ev_frames, f)][::-1]:
                y += int(21 * ts)
                cv2.putText(panel, f"{(e_f - int(feats['frame'].min())) / fps:5.1f}s {e_txt}", (14, y), font, 0.42 * ts, COLORS[e_st], 1, cv2.LINE_AA)

            frame_out = np.hstack([scene, panel])
            if frame_out.shape[1] != out_size[0] or frame_out.shape[0] != out_size[1]:
                frame_out = cv2.resize(frame_out, out_size, interpolation=cv2.INTER_AREA)
            writer.write(frame_out)
            n += 1
            if progress and n % 250 == 0:
                print(f"  rendered {n}/{f1 - f0 + 1} frames")
    finally:
        writer.close()
    return {"frames": n, "codec": writer.kind, "size": out_size}
