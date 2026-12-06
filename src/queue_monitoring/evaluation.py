"""Official TrackEval metrics and separate GT-assisted failure diagnostics."""
from __future__ import annotations

import configparser
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import GroundTruth, Sequence, Track, match_boxes


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fields is None:
        raise ValueError("Empty CSV requires explicit column names")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_mot(sequences: list[Sequence], tracker_root: Path, trackers: list[str],
                 output_dir: Path) -> list[dict]:
    """Evaluate full or prefix runs with official MOT17 distractor preprocessing.

    Preserve all GT classes/validity flags in staging: pre-filtering to pedestrians
    would incorrectly count detections overlapping distractors as false positives.
    """
    import trackeval

    gt_root = output_dir / "evaluation_gt"
    for sequence in sequences:
        destination = gt_root / sequence.name
        (destination / "gt").mkdir(parents=True, exist_ok=True)
        with (sequence.path / "gt" / "gt.txt").open(newline="") as source:
            rows = [r for r in csv.reader(source) if 1 <= int(r[0]) <= sequence.length]
        with (destination / "gt" / "gt.txt").open("w", newline="") as handle:
            csv.writer(handle).writerows(rows)
        config = configparser.ConfigParser()
        config.read(sequence.path / "seqinfo.ini")
        config["Sequence"]["seqLength"] = str(sequence.length)
        with (destination / "seqinfo.ini").open("w") as handle:
            config.write(handle)
    dataset = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(gt_root), "TRACKERS_FOLDER": str(tracker_root),
        "TRACKERS_TO_EVAL": trackers, "BENCHMARK": "MOT17", "SPLIT_TO_EVAL": "train",
        "SKIP_SPLIT_FOL": True, "SEQ_INFO": {s.name: s.length for s in sequences},
        "DO_PREPROC": True, "PRINT_CONFIG": False,
    })
    metrics = [trackeval.metrics.HOTA({"PRINT_CONFIG": False}),
               trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
               trackeval.metrics.Identity({"PRINT_CONFIG": False})]
    rows = []
    for tracker in trackers:
        per_metric = {m.get_name(): {} for m in metrics}
        for sequence in sequences:
            raw = dataset.get_raw_seq_data(tracker, sequence.name)
            data = dataset.get_preprocessed_seq_data(raw, "pedestrian")
            for metric in metrics:
                per_metric[metric.get_name()][sequence.name] = metric.eval_sequence(data)
        combined = {m.get_name(): m.combine_sequences(per_metric[m.get_name()]) for m in metrics}
        for name in [s.name for s in sequences] + ["COMBINED"]:
            result = combined if name == "COMBINED" else {m.get_name(): per_metric[m.get_name()][name] for m in metrics}
            hota, clear, identity = result["HOTA"], result["CLEAR"], result["Identity"]
            rows.append({"tracker": tracker, "sequence": name,
                         "HOTA": float(np.mean(hota["HOTA"])), "DetA": float(np.mean(hota["DetA"])),
                         "AssA": float(np.mean(hota["AssA"])), "IDF1": float(identity["IDF1"]),
                         "MOTA": float(clear["MOTA"]), "IDSW": int(clear["IDSW"]),
                         "FP": int(clear["CLR_FP"]), "FN": int(clear["CLR_FN"]),
                         "TP": int(clear["CLR_TP"]), "Frag": int(clear["Frag"])})
    write_csv(output_dir / "tracking_metrics.csv", rows)
    return rows


def match_ground_truth(ground_truth: list[GroundTruth], tracks: list[Track]) -> dict[tuple[int, int], int]:
    gt_frames, track_frames = defaultdict(list), defaultdict(list)
    for record in ground_truth:
        gt_frames[record.frame].append(record)
    for track in tracks:
        track_frames[track.frame].append(track)
    assignments = {}
    for frame, gt in gt_frames.items():
        predicted = track_frames[frame]
        for i, j in match_boxes([g.box for g in gt], [t.box for t in predicted]):
            assignments[(frame, gt[i].identity)] = predicted[j].identity
    return assignments


def visibility_diagnostics(ground_truth: list[GroundTruth], assignments: dict) -> list[dict]:
    """IoU=0.5 diagnostics, distinct from TrackEval's temporal CLEAR matching."""
    edges = [0, 0.25, 0.5, 0.75, 1.01]
    rows = [{"visibility_bin": f"{edges[i]:.2f}-{min(edges[i+1], 1):.2f}",
             "gt_count": 0, "matched": 0, "missed": 0, "diagnostic_id_changes": 0}
            for i in range(4)]
    previous = {}
    for gt in sorted(ground_truth, key=lambda g: (g.frame, g.identity)):
        index = min(int(np.searchsorted(edges, gt.visibility, side="right")-1), 3)
        row = rows[max(index, 0)]
        row["gt_count"] += 1
        identity = assignments.get((gt.frame, gt.identity))
        row["matched" if identity is not None else "missed"] += 1
        if identity is not None:
            if gt.identity in previous and previous[gt.identity] != identity:
                row["diagnostic_id_changes"] += 1
            previous[gt.identity] = identity
    for row in rows:
        row["recall"] = row["matched"]/row["gt_count"] if row["gt_count"] else None
    return rows


def natural_occlusions(ground_truth: list[GroundTruth], threshold: float = 0.3) -> list[dict]:
    """Contiguous low-visibility runs bracketed by annotated, visible frames."""
    by_identity = defaultdict(dict)
    for gt in ground_truth:
        by_identity[gt.identity][gt.frame] = gt
    events = []
    for identity, frames in by_identity.items():
        low = sorted(f for f, gt in frames.items() if gt.visibility < threshold)
        runs = []
        for frame in low:
            if runs and frame == runs[-1][-1]+1:
                runs[-1].append(frame)
            else:
                runs.append([frame])
        for run in runs:
            before, after = run[0]-1, run[-1]+1
            if before in frames and after in frames:
                events.append({"gt_identity": identity, "before": before, "after": after,
                               "gap_frames": len(run)})
    return events


def gap_events(ground_truth: list[GroundTruth], intervals: list[tuple[int, int]]) -> list[dict]:
    present = defaultdict(set)
    for gt in ground_truth:
        present[gt.frame].add(gt.identity)
    return [{"gt_identity": identity, "before": start-1, "after": end+1, "gap_frames": end-start+1}
            for start, end in intervals for identity in sorted(present[start-1] & present[end+1])]


EVENT_FIELDS = ["gt_identity", "before", "after", "gap_frames", "before_track", "after_track",
                "eligible", "reacquired", "same_identity", "recovery_delay_frames"]


def measure_recovery(events: list[dict], assignments: dict, length: int, window: int = 30) -> list[dict]:
    if window < 1:
        raise ValueError("Recovery measurement window must be positive")
    rows = []
    for event in events:
        identity, before, after = event["gt_identity"], event["before"], event["after"]
        previous = assignments.get((before, identity))
        found = next(((frame, assignments[(frame, identity)])
                      for frame in range(after, min(length, after+window-1)+1)
                      if (frame, identity) in assignments), None)
        rows.append({**event, "before_track": previous, "after_track": found[1] if found else None,
                     "eligible": previous is not None, "reacquired": previous is not None and found is not None,
                     "same_identity": previous is not None and found is not None and previous == found[1],
                     "recovery_delay_frames": found[0]-after if found and previous is not None else None})
    return rows


def summarize_recovery(rows: list[dict]) -> dict:
    eligible = sum(r["eligible"] for r in rows)
    reacquired = sum(r["reacquired"] for r in rows)
    preserved = sum(r["same_identity"] for r in rows)
    delays = [r["recovery_delay_frames"] for r in rows if r["reacquired"]]
    return {"events": len(rows), "eligible_events": eligible, "reacquired": reacquired,
            "same_identity": preserved, "identity_recovery_rate": preserved/eligible if eligible else None,
            "reacquisition_rate": reacquired/eligible if eligible else None,
            "mean_recovery_delay_frames": float(np.mean(delays)) if delays else None}
