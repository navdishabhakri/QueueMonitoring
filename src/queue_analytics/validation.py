"""Compare analytics output with simulated ground truth."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analytics import AnalysisResult
from .simulation import SimulationResult

_PRIORITY = ["served", "abandoned", "in_queue", "lost", "unresolved", "passerby"]


def _pick_record_per_track(records: pd.DataFrame) -> pd.DataFrame:
    if records.empty:
        return records
    rank = records["outcome"].map({o: i for i, o in enumerate(_PRIORITY)})
    return (records.assign(_rank=rank).sort_values(["track_id", "_rank", "visit"])
            .drop_duplicates("track_id").drop(columns="_rank").set_index("track_id"))


def evaluate_against_ground_truth(result: AnalysisResult, sim: SimulationResult,
                                  fps: float) -> dict:
    """Outcome accuracy, waiting-time error, queue-length error."""
    rec = _pick_record_per_track(result.records)
    gt = sim.ground_truth.set_index("track_id")
    pred = pd.Series({tid: (rec.loc[tid, "outcome"] if tid in rec.index else "none")
                      for tid in gt.index})
    expected = gt["expected_outcome"]
    correct = pred == expected
    confusion = pd.crosstab(expected.rename("expected"), pred.rename("predicted"))

    wait_err = []
    for tid in gt.index[gt["expected_outcome"].isin(["served", "abandoned"])]:
        if tid in rec.index and rec.loc[tid, "outcome"] == gt.loc[tid, "expected_outcome"]:
            wait_err.append(abs(rec.loc[tid, "wait_time_s"] - gt.loc[tid, "gt_wait_s"]))
    wait_err = np.array([e for e in wait_err if not np.isnan(e)])

    q_est = result.queue_timeline.set_index("frame")["queue_length"]
    q_gt = sim.queue_length_gt.set_index("frame")["queue_length"]
    common = q_est.index.intersection(q_gt.index)
    diff = (q_est.loc[common] - q_gt.loc[common]).abs()

    def rate(mask):
        return float(correct[mask].mean()) if mask.any() else float("nan")

    return {
        "n_actors": int(len(gt)),
        "outcome_accuracy": float(correct.mean()),
        "accuracy_served": rate(expected == "served"),
        "accuracy_abandoned": rate(expected == "abandoned"),
        "accuracy_passerby": rate(expected == "passerby"),
        "false_alarm_outside": float((pred[expected == "none"] != "none").mean())
        if (expected == "none").any() else 0.0,
        "wait_mae_s": float(wait_err.mean()) if len(wait_err) else float("nan"),
        "wait_max_err_s": float(wait_err.max()) if len(wait_err) else float("nan"),
        "queue_len_mae": float(diff.mean()),
        "queue_len_exact_frac": float((diff == 0).mean()),
        "queue_len_max_abs_err": float(diff.max()),
        "confusion": confusion,
    }
